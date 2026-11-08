"""Train + evaluate queue routing and P1 detection.

    python -m triage.train
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,  # noqa: E402
                             f1_score, precision_recall_curve)
from sklearn.model_selection import cross_val_predict, train_test_split  # noqa: E402

from . import simulate  # noqa: E402
from .models import KeywordRules, explainer, logreg, naive_bayes, svm_calibrated, top_terms  # noqa: E402

log = logging.getLogger("triage")
ROOT = Path(__file__).resolve().parent.parent
FIG, ART = ROOT / "reports" / "figures", ROOT / "artifacts"
TARGET_AUTO_PRECISION = 0.97     # auto-route only when we expect >= 97% to land in the right queue
P1_TARGET_RECALL = 0.95          # missing an urgent ticket is far worse than a false alarm
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5})


def abstain_threshold(conf: np.ndarray, correct: np.ndarray, target: float) -> tuple[float, float]:
    """Lowest confidence cut-off where accuracy on the auto-routed slice >= target.
    Returns (threshold, coverage)."""
    order = np.argsort(-conf)
    acc = np.cumsum(correct[order]) / np.arange(1, len(conf) + 1)
    ok = np.where(acc >= target)[0]
    if not len(ok):
        return 1.0, 0.0
    k = ok.max()
    return float(conf[order][k]), float((k + 1) / len(conf))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    FIG.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    df = simulate.load(ROOT / "data" / "tickets.csv")

    unseen = df[df.template.isin(simulate.HELD_OUT_TEMPLATES)]
    seen = df[~df.template.isin(simulate.HELD_OUT_TEMPLATES)]
    train, test = train_test_split(seen, test_size=0.2, random_state=0, stratify=seen.queue)
    # test labels: score against the *true* queue - the filed label has agent mistakes in it
    y_test = test.true_queue.to_numpy()

    results = {}
    candidates = {"keyword rules": KeywordRules(), "complement NB": naive_bayes(), "logistic (word+char)": logreg(),
                  "linear SVM, calibrated (word+char)": svm_calibrated()}
    for name, m in candidates.items():
        m.fit(train.text, train.queue)
        pred = m.predict(test.text)
        pu = m.predict(unseen.text)
        results[name] = {"accuracy": accuracy_score(y_test, pred), "macro_f1": f1_score(y_test, pred, average="macro"),
                         "unseen_phrasing_accuracy": accuracy_score(unseen.true_queue, pu)}
        log.info("%-36s acc %.3f  macro-F1 %.3f  | unseen phrasings acc %.3f", name, results[name]["accuracy"],
                 results[name]["macro_f1"], results[name]["unseen_phrasing_accuracy"])

    model = candidates["linear SVM, calibrated (word+char)"]
    proba = model.predict_proba(test.text)
    pred = model.classes_[proba.argmax(1)]
    conf = proba.max(1)
    correct = (pred == y_test).astype(float)
    thr, coverage = abstain_threshold(conf, correct, TARGET_AUTO_PRECISION)
    auto = conf >= thr
    log.info("abstain threshold %.3f -> auto-route %.1f%% of tickets at %.2f%% accuracy; %.1f%% go to a human",
             thr, coverage * 100, correct[auto].mean() * 100, (1 - coverage) * 100)
    # the same threshold on phrasings the model never saw
    pu = model.predict_proba(unseen.text)
    u_auto = pu.max(1) >= thr
    u_correct = model.classes_[pu.argmax(1)] == unseen.true_queue.to_numpy()
    unseen_abstain = {"auto_coverage": float(u_auto.mean()), "auto_accuracy": float(u_correct[u_auto].mean()),
                      "accuracy_if_no_abstain": float(u_correct.mean())}
    log.info("unseen phrasings: auto-route %.1f%% at %.1f%% accuracy (vs %.1f%% if routing everything)",
             u_auto.mean() * 100, u_correct[u_auto].mean() * 100, u_correct.mean() * 100)
    vague = test.template.str.startswith("vague").to_numpy()
    log.info("vague tickets sent to humans: %.0f%%", (~auto[vague]).mean() * 100)

    # ---- P1 detection (binary, recall-first) ---------------------------------------------
    p1 = logreg(C=4.0).fit(train.text, (train.priority == "P1").astype(int))
    s = p1.predict_proba(test.text)[:, 1]
    y1 = (test.priority == "P1").to_numpy().astype(int)
    prec, rec, th = precision_recall_curve(y1, s)
    i = np.where(rec[:-1] >= P1_TARGET_RECALL)[0].max()
    p1_thr = float(th[i])
    p1_flag = s >= p1_thr
    p1_metrics = {"threshold": p1_thr, "recall": float(p1_flag[y1 == 1].mean()),
                  "precision": float(y1[p1_flag].mean()), "flag_rate": float(p1_flag.mean())}
    log.info("P1: recall %.3f precision %.3f (flags %.1f%% of tickets)", p1_metrics["recall"],
             p1_metrics["precision"], p1_metrics["flag_rate"] * 100)

    # ---- label noise: find tickets whose filed queue disagrees with confident out-of-fold predictions
    oof = cross_val_predict(logreg(), train.text, train.queue, cv=5, method="predict_proba")
    classes = np.array(sorted(train.queue.unique()))
    given = train.queue.to_numpy()
    p_given = oof[np.arange(len(train)), np.searchsorted(classes, given)]
    suspects = (p_given < 0.1) & (oof.max(1) > 0.8)
    truly_wrong = (train.queue != train.true_queue).to_numpy()
    noise = {"flagged": int(suspects.sum()), "flagged_actually_mislabeled": float(truly_wrong[suspects].mean()),
             "share_of_mislabels_found": float(suspects[truly_wrong].mean()), "mislabel_rate": float(truly_wrong.mean())}
    log.info("label noise: flagged %d tickets, %.0f%% really mislabeled, catching %.0f%% of all mislabels",
             noise["flagged"], noise["flagged_actually_mislabeled"] * 100, noise["share_of_mislabels_found"] * 100)

    # ---- explainability: top terms per queue (logistic) -------------------------------------
    ex = explainer().fit(train.text, train.queue)
    terms = {q: top_terms(ex, q, 8) for q in ex.classes_}

    _plots(y_test, pred, conf, correct, auto, model.classes_, results)
    report = {
        "rows": {"train": len(train), "test": len(test)},
        "models": results,
        "abstain": {"target_precision": TARGET_AUTO_PRECISION, "threshold": thr, "auto_coverage": coverage,
                    "auto_accuracy": float(correct[auto].mean()), "human_accuracy_needed_on": float(1 - coverage),
                    "accuracy_if_no_abstain": float(correct.mean()),
                    "vague_tickets_to_human": float((~auto[vague]).mean())},
        "unseen_phrasing": unseen_abstain,
        "per_queue": classification_report(y_test, pred, output_dict=True, zero_division=0),
        "p1": p1_metrics,
        "label_noise": noise,
        "top_terms": terms,
    }
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(report, indent=2, default=float))
    joblib.dump({"router": model, "p1": p1, "abstain_threshold": thr, "p1_threshold": p1_thr,
                 "terms": terms}, ART / "triage.joblib")
    return report


def _plots(y, pred, conf, correct, auto, classes, results):
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(y, pred, labels=classes, normalize="true", values_format=".2f",
                                            cmap="Blues", ax=ax, colorbar=False, xticks_rotation=45)
    ax.set_title("Routing confusion matrix (rows = true queue, normalised)")
    fig.tight_layout(); fig.savefig(FIG / "confusion_matrix.png"); plt.close(fig)

    order = np.argsort(-conf)
    acc = np.cumsum(correct[order]) / np.arange(1, len(conf) + 1)
    cov = np.arange(1, len(conf) + 1) / len(conf)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(cov * 100, acc * 100, color="#4c72b0")
    ax.axhline(TARGET_AUTO_PRECISION * 100, color="#c44e52", ls="--", lw=0.8)
    ax.axvline(auto.mean() * 100, color="#555", ls=":", lw=0.8)
    ax.text(auto.mean() * 100 - 1, acc.min() * 100 + 0.3, f"auto-route {auto.mean():.0%}", ha="right", fontsize=8)
    ax.set(xlabel="% of tickets auto-routed (most confident first)", ylabel="accuracy on auto-routed (%)",
           title="Coverage vs accuracy: where to hand off to a human")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "coverage_accuracy.png"); plt.close(fig)

    names = list(results)
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.barh(names, [results[n]["macro_f1"] for n in names], color=["#bbb", "#9bb5d6", "#6a8fc2", "#4c72b0"])
    for i, n in enumerate(names):
        ax.text(results[n]["macro_f1"] + 0.005, i, f"{results[n]['macro_f1']:.3f}", va="center", fontsize=8)
    ax.set(xlim=(0, 1.05), xlabel="macro F1 (vs true queue)", title="Model comparison")
    fig.tight_layout(); fig.savefig(FIG / "model_comparison.png"); plt.close(fig)


if __name__ == "__main__":
    main()

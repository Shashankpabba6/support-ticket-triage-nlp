from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .text import normalize


def vectorizer() -> FeatureUnion:
    """Words + character n-grams. Char n-grams carry typos ("refnud"), Hinglish spellings
    and inflections that a word vocabulary would miss."""
    return FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                 sublinear_tf=True, max_features=60000)),
    ])


def svm_calibrated(C: float = 0.5) -> Pipeline:
    # LinearSVC is the strongest linear text classifier here, but has no probabilities;
    # sigmoid calibration (Platt, 3-fold) gives us confidences we can threshold on.
    return Pipeline([("vec", vectorizer()),
                     ("clf", CalibratedClassifierCV(LinearSVC(C=C, class_weight="balanced"), cv=3, method="sigmoid"))])


def logreg(C: float = 8.0) -> Pipeline:
    return Pipeline([("vec", vectorizer()), ("clf", LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))])


def naive_bayes() -> Pipeline:
    return Pipeline([("vec", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), min_df=2)),
                     ("clf", ComplementNB(alpha=0.3))])


KEYWORDS = {
    "fraud_report": ["hacked", "unauthorised", "did not do", "didnt make", "otp and now", "fraud"],
    "refund_status": ["refund"], "kyc_verification": ["kyc", "aadhaar"], "login_access": ["login", "otp", "pin", "sign in"],
    "account_closure": ["close my account", "delete my", "deactivate"], "billing_charges": ["fee", "charged", "gst"],
    "app_bug": ["crash", "update", "freez", "blank", "not opening"], "feature_request": ["please add", "would be great", "want to"],
    "payment_failed": ["failed", "debited", "deducted", "pending", "declined"],
}


class KeywordRules:
    """What the support team used before: first matching keyword list wins."""

    classes_ = np.array(sorted(list(KEYWORDS) + ["other"]))

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        out = []
        for t in X:
            t = normalize(t)
            out.append(next((q for q, kws in KEYWORDS.items() if any(k in t for k in kws)), "other"))
        return np.array(out)


def explainer() -> Pipeline:
    """Word-only, strongly regularised logistic model used just to *explain* queues: with all
    the char n-grams and a high C, the production model's word weights mostly memorise noise
    (sign-offs, names), which is useless to show a support lead."""
    return Pipeline([("vec", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), min_df=5, max_df=0.3,
                                             stop_words="english", sublinear_tf=True)),
                     ("clf", LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))])


def top_terms(model: Pipeline, label: str, k: int = 12) -> list[str]:
    vec, clf = model.named_steps["vec"], model.named_steps["clf"]
    names = vec.get_feature_names_out()
    coef = clf.coef_[list(clf.classes_).index(label)]
    return [names[i] for i in np.argsort(-coef)[:k]]

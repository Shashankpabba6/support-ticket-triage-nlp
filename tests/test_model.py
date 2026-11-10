import numpy as np
import pytest
from fastapi.testclient import TestClient

from triage import simulate
from triage.models import KeywordRules, logreg, naive_bayes, svm_calibrated
from triage.train import abstain_threshold


@pytest.fixture(scope="module")
def data():
    d = simulate.simulate(n=3000, seed=9)
    return d.iloc[:2400], d.iloc[2400:]


def test_simulator_noise_and_holdout():
    d = simulate.simulate(n=4000, seed=1)
    assert 0.03 < (d.queue != d.true_queue).mean() < 0.07
    assert d.template.isin(simulate.HELD_OUT_TEMPLATES).any()


def test_learned_models_beat_keyword_rules(data):
    train, test = data
    rules = (KeywordRules().predict(test.text) == test.true_queue).mean()
    for m in (naive_bayes(), logreg()):
        acc = (m.fit(train.text, train.queue).predict(test.text) == test.true_queue).mean()
        assert acc > rules + 0.05


def test_abstain_threshold():
    conf = np.array([0.99, 0.95, 0.9, 0.6, 0.5])
    correct = np.array([1, 1, 1, 0, 0], float)
    thr, cov = abstain_threshold(conf, correct, 0.99)
    assert thr == 0.9 and cov == pytest.approx(0.6)
    assert abstain_threshold(conf, np.zeros(5), 0.9) == (1.0, 0.0)


def test_calibrated_confidence_is_meaningful(data):
    train, test = data
    m = svm_calibrated().fit(train.text, train.queue)
    p = m.predict_proba(test.text)
    correct = m.classes_[p.argmax(1)] == test.true_queue.to_numpy()
    hi, lo = p.max(1) >= 0.8, p.max(1) < 0.5
    assert correct[hi].mean() > correct[lo].mean() + 0.2


def test_api(data, tmp_path, monkeypatch):
    import joblib

    from triage import api
    train, _ = data
    path = tmp_path / "m.joblib"
    joblib.dump({"router": svm_calibrated().fit(train.text, train.queue),
                 "p1": logreg().fit(train.text, (train.priority == "P1").astype(int)),
                 "abstain_threshold": 0.7, "p1_threshold": 0.3, "terms": {}}, path)
    monkeypatch.setattr(api, "MODEL_PATH", path)
    api.bundle.cache_clear()
    c = TestClient(api.app)
    r = c.post("/triage", json={"ticket_id": "x", "text": "someone did a transaction of 15000 from my account that i did not do, contact 9876543210"})
    assert r.status_code == 200
    body = r.json()
    assert body["queue"] == "fraud_report" and body["priority"] == "P1"
    assert "9876543210" not in body["redacted_text"]
    vague = c.post("/triage", json={"text": "not working"}).json()
    assert vague["route"] == "human_review"
    assert c.post("/triage", json={"text": ""}).status_code == 422
    api.bundle.cache_clear()

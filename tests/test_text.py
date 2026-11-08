from triage.text import normalize, redact


def test_redacts_pii():
    t = redact("call 9876543210 or +91 9123456789, mail me at a.b+x@gmail.com, txn 551399063290")
    assert "9876543210" not in t and "9123456789" not in t and "gmail" not in t and "551399063290" not in t
    assert t.count("<phone>") == 2 and "<email>" in t and "<txn_id>" in t


def test_normalize_strips_signature_and_amounts():
    t = normalize("Refund of Rs 2000 not credited!!!\nsent from my iphone 13")
    assert "iphone" not in t and "<amount>" in t and "!!!" not in t
    assert t == t.lower()

"""Cleaning + PII redaction. Runs before anything is stored, logged or modelled."""
from __future__ import annotations

import re

EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
PHONE = re.compile(r"(?:\+?91[\s-]?)?\b[6-9]\d{9}\b")
TXN = re.compile(r"\b\d{11,16}\b")          # upi refs / order ids / card-like numbers
AMOUNT = re.compile(r"\b(?:rs\.?|inr|₹)?\s?(\d{2,6})\b(?=\s*(?:rupees|rs|/-)?)")
SIGNOFF = re.compile(r"\n\s*sent from my .*$", re.I | re.S)


def redact(text: str) -> str:
    text = EMAIL.sub("<email>", text)
    text = PHONE.sub("<phone>", text)
    text = TXN.sub("<txn_id>", text)
    return text


def normalize(text: str) -> str:
    t = SIGNOFF.sub("", text)
    t = redact(t.lower())
    t = AMOUNT.sub(" <amount> ", t)
    t = re.sub(r"[!?.]{2,}", " ! ", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()

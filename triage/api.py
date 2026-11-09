"""POST /triage  ->  queue, confidence, human hand-off flag, P1 flag. PII is redacted before
anything is logged or returned."""
from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .text import normalize, redact

log = logging.getLogger("triage.api")
MODEL_PATH = Path(os.getenv("MODEL_PATH", Path(__file__).resolve().parent.parent / "artifacts" / "triage.joblib"))


class Ticket(BaseModel):
    ticket_id: str | None = None
    text: str = Field(min_length=3, max_length=5000)


class Triage(BaseModel):
    ticket_id: str | None
    queue: str
    confidence: float
    route: str                 # "auto" or "human_review"
    alternatives: list[dict]
    priority: str              # "P1" or "normal"
    p1_score: float
    redacted_text: str


@lru_cache(maxsize=1)
def bundle():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"no model at {MODEL_PATH}; run python -m triage.train")
    return joblib.load(MODEL_PATH)


app = FastAPI(title="Ticket triage", version="1.0.0")


@app.get("/health")
def health():
    try:
        bundle()
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    return {"status": "ok"}


def triage_one(t: Ticket) -> Triage:
    b = bundle()
    proba = b["router"].predict_proba([t.text])[0]
    classes = b["router"].classes_
    order = proba.argsort()[::-1]
    conf = float(proba[order[0]])
    p1 = float(b["p1"].predict_proba([t.text])[0, 1])
    res = Triage(
        ticket_id=t.ticket_id, queue=str(classes[order[0]]), confidence=round(conf, 4),
        route="auto" if conf >= b["abstain_threshold"] else "human_review",
        alternatives=[{"queue": str(classes[i]), "p": round(float(proba[i]), 4)} for i in order[1:3]],
        priority="P1" if p1 >= b["p1_threshold"] else "normal", p1_score=round(p1, 4),
        redacted_text=redact(t.text),
    )
    log.info("ticket=%s queue=%s conf=%.2f route=%s prio=%s text=%r", t.ticket_id, res.queue, conf, res.route,
             res.priority, normalize(t.text)[:120])   # never log raw text: it contains PII
    return res


@app.post("/triage", response_model=Triage)
def triage(t: Ticket):
    return triage_one(t)


@app.post("/triage/batch", response_model=list[Triage])
def triage_batch(ts: list[Ticket]):
    if len(ts) > 1000:
        raise HTTPException(413, "max 1000 tickets per batch")
    return [triage_one(t) for t in ts]

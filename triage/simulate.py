"""Synthetic support tickets for a UPI / wallet fintech app.

Built from templates + slot fillers + noise so the text has the properties that make real
ticket triage hard: shared vocabulary across queues ("payment", "account"), tickets that
mention two problems, typos, Hinglish, signatures, pasted PII, and ~5% of tickets that the
agent filed under the wrong queue.
"""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

QUEUES = {
    "payment_failed": 0.22, "refund_status": 0.14, "login_access": 0.13, "kyc_verification": 0.11,
    "billing_charges": 0.10, "app_bug": 0.10, "account_closure": 0.06, "fraud_report": 0.05,
    "feature_request": 0.05, "other": 0.04,
}

T = {
    "payment_failed": [
        "payment of rs {amt} to {merchant} failed but money got debited from my {bank} account",
        "upi transaction failed, amount {amt} deducted, txn id {txn}",
        "tried paying {merchant} {amt} rupees, it shows pending since {when}",
        "my payment is stuck. money cut from account but {merchant} says not received",
        "transaction declined at {merchant}, bank says it went through",
        "paisa kat gaya but payment failed dikha raha hai, txn {txn}",
    ],
    "refund_status": [
        "where is my refund for order {txn}? it has been {days} days",
        "{merchant} cancelled my order and said refund is processed, not received yet",
        "refund of {amt} not credited to my {bank} account",
        "failed payment was supposed to be reversed in 3 days, still waiting after {days} days",
        "refund kab aayega? {days} din ho gaye",
    ],
    "login_access": [
        "cant login, otp not coming on my number",
        "app says my account is locked after wrong pin attempts",
        "forgot my upi pin and reset option is not working",
        "changed phone and now cannot access my account",
        "login page keeps loading forever, cannot sign in to my account",
        "otp aa hi nahi raha, login nahi ho raha",
    ],
    "kyc_verification": [
        "my kyc is pending for {days} days, uploaded aadhaar and pan",
        "kyc rejected saying document unclear but photo is clear",
        "video kyc keeps disconnecting midway",
        "wallet limit is low because kyc not complete, please verify",
        "pan card name mismatch error during kyc",
    ],
    "billing_charges": [
        "why was i charged a convenience fee of rs {fee} on my payment",
        "subscription fee {fee} deducted without asking",
        "extra charges on my wallet top up, please explain",
        "you charged gst twice on my bill payment",
        "annual fee debited from account, i never opted in",
    ],
    "app_bug": [
        "app crashes when i open the scan and pay screen on {device}",
        "after the latest update the app is very slow and freezes",
        "transaction history page is blank",
        "notifications not working since update on {device}",
        "qr scanner not opening, camera permission given",
        "dark mode makes the amount text invisible",
    ],
    "account_closure": [
        "please close my account and delete my data",
        "i want to deactivate my wallet and withdraw the balance",
        "how do i permanently delete my account",
        "close my account, not using the app anymore",
    ],
    "fraud_report": [
        "someone did a transaction of {amt} from my account that i did not do",
        "i got a call asking for otp and now money is gone",
        "unauthorised upi payment to unknown person, please block",
        "received collect request from fraud number and approved by mistake, lost {amt}",
        "my account is hacked, payments i didnt make",
    ],
    "feature_request": [
        "please add option to split bills with friends",
        "would be great to have a monthly spending report",
        "can you add support for {bank} credit card on upi",
        "please add dark mode for the web version",
        "want to schedule recurring payments",
    ],
    "other": [
        "how do i change my email address",
        "is there a referral bonus going on",
        "what are your customer care timings",
        "thank you for the quick help last time",
    ],
}
SLOTS = {
    "amt": lambda r: str(r.choice([99, 249, 500, 1200, 2000, 4999, 15000, 75000])),
    "merchant": lambda r: r.choice(["swiggy", "zomato", "amazon", "flipkart", "irctc", "electricity board", "my landlord", "a petrol pump", "bigbasket"]),
    "bank": lambda r: r.choice(["sbi", "hdfc", "icici", "axis", "kotak", "pnb"]),
    "txn": lambda r: f"{r.randint(10**11, 10**12 - 1)}",
    "when": lambda r: r.choice(["yesterday", "morning", "2 hours", "last night", "3 days"]),
    "days": lambda r: str(r.randint(2, 21)),
    "fee": lambda r: str(r.choice([5, 10, 15, 49, 99, 199])),
    "device": lambda r: r.choice(["redmi note 12", "iphone 13", "samsung m31", "oneplus nord", "realme 9"]),
}
OPENERS = ["hi", "hello team", "dear support", "sir", "", "", "", "urgent!!", "pls help", "hey"]
CLOSERS = ["thanks", "regards {name}", "please resolve asap", "", "", "waiting for reply",
           "this is very frustrating", "{name}\nsent from my {device}"]
NAMES = ["rahul", "priya s", "amit kumar", "sneha", "vikram", "ananya", "md. irfan", "kavya r"]
PII = ["my number is 98{n8}", "contact me at {name_}@gmail.com", "registered mobile +91 9{n9}",
       "email: {name_}{n2}@yahoo.in"]
# vague tickets: the queue is decided by the agent from account context the text doesn't contain
VAGUE = ["not working", "issue with my money", "please help asap", "problem with transaction", "app issue pls check",
         "my account problem", "call me back", "still not resolved"]
VAGUE_QUEUES = {"payment_failed": 0.4, "login_access": 0.2, "app_bug": 0.2, "refund_status": 0.2}
SYNONYMS = {
    "deducted": ["debited", "cut", "taken"], "debited": ["deducted", "cut"], "failed": ["unsuccessful", "did not go through"],
    "refund": ["money back", "reversal"], "login": ["log in", "sign in"], "account": ["acct", "a/c"],
    "app": ["application", "aap"], "please": ["pls", "plz", "kindly"], "money": ["amount", "paisa"],
    "not received": ["not credited", "not reflected"], "close": ["shut", "terminate"], "charged": ["billed"],
}
# urgency cues that push priority up regardless of queue
URGENT = ["please its urgent", "need money for hospital", "salary account", "this is my rent money", "big amount"]


def _fill(r: random.Random, s: str) -> str:
    for k, f in SLOTS.items():
        while "{" + k + "}" in s:
            s = s.replace("{" + k + "}", f(r), 1)
    name = r.choice(NAMES)
    return (s.replace("{name}", name).replace("{name_}", name.split()[0].replace(".", ""))
             .replace("{n8}", str(r.randint(10**7, 10**8 - 1))).replace("{n9}", str(r.randint(10**8, 10**9 - 1)))
             .replace("{n2}", str(r.randint(10, 99))))


def _typos(r: random.Random, s: str, rate: float) -> str:
    out = []
    for w in s.split(" "):
        if len(w) > 3 and r.random() < rate:
            i = r.randrange(len(w) - 1)
            w = w[:i] + w[i + 1] + w[i] + w[i + 2:] if r.random() < 0.5 else w[:i] + w[i + 1:]
        out.append(w)
    return " ".join(out)


def _synonyms(r: random.Random, s: str, rate: float = 0.35) -> str:
    for k, alts in SYNONYMS.items():
        if k in s and r.random() < rate:
            s = s.replace(k, r.choice(alts), 1)
    return s


def priority_for(queue: str, text: str, r: random.Random) -> str:
    if queue == "fraud_report" or any(u in text for u in URGENT[:4]):
        return "P1"
    if queue in ("payment_failed", "login_access") and any(x in text for x in ("75000", "15000", "salary")):
        return "P1"
    if queue in ("payment_failed", "refund_status", "login_access", "kyc_verification"):
        return "P2" if r.random() < 0.85 else "P3"
    return "P3" if r.random() < 0.85 else "P2"


def simulate(n: int = 14000, seed: int = 3, noise: float = 0.05) -> pd.DataFrame:
    r = random.Random(seed)
    queues, weights = list(QUEUES), list(QUEUES.values())
    rows = []
    for i in range(n):
        q = r.choices(queues, weights)[0]
        if r.random() < 0.06:
            # vague ticket: the label is right, but the text alone can't tell you
            q = r.choices(list(VAGUE_QUEUES), list(VAGUE_QUEUES.values()))[0]
            tid = f"vague:{r.randrange(len(VAGUE))}"
            body = VAGUE[int(tid.split(":")[1])]
        else:
            k = r.randrange(len(T[q]))
            tid = f"{q}:{k}"
            body = _fill(r, T[q][k])
            if r.random() < 0.18:  # two problems in one ticket; agents don't agree which is primary
                other = r.choice([x for x in queues if x != q])
                body += ". also " + _fill(r, r.choice(T[other]))
                if r.random() < 0.3:
                    q = other
        body = _synonyms(r, body)
        if r.random() < 0.08:
            body += ", " + r.choice(URGENT)
        parts = [r.choice(OPENERS), body]
        if r.random() < 0.25:
            parts.append(_fill(r, r.choice(PII)))
        parts.append(_fill(r, r.choice(CLOSERS)))
        text = _typos(r, " ".join(p for p in parts if p), rate=0.04)
        if r.random() < 0.3:
            text = text.capitalize()
        prio = priority_for(q, text, r)
        filed = q if r.random() > noise else r.choice([x for x in queues if x != q])   # agent mistakes
        rows.append({"ticket_id": f"T{100000 + i}", "text": text, "queue": filed, "true_queue": q,
                     "priority": prio, "channel": r.choice(["app", "email", "web", "twitter"]), "template": tid})
    return pd.DataFrame(rows)


# one phrasing per queue is never shown to the model during training: tests generalisation
HELD_OUT_TEMPLATES = {f"{q}:{len(ts) - 1}" for q, ts in T.items()}


def load(path: Path = Path("data/tickets.csv")) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    df = simulate()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


if __name__ == "__main__":
    d = load()
    print(d.queue.value_counts(normalize=True).round(3).to_string())
    print(d.priority.value_counts().to_string())
    print((d.queue != d.true_queue).mean())
    for t in d.sample(6, random_state=1).text:
        print("-", t)

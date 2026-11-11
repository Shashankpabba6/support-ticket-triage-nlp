# Support Ticket Triage (NLP)

Routes customer-support tickets for a UPI / wallet app to the right queue, flags urgent (P1) tickets, and
knows when it **isn't sure**: low-confidence tickets go to a human instead of the wrong team. It also redacts
PII, finds tickets that agents filed under the wrong queue, and ships as a FastAPI service.

## Results (held-out test set, scored against the *true* queue)

| model | accuracy | macro F1 | accuracy on **unseen phrasings** |
|---|---:|---:|---:|
| keyword rules (the old process) | 66.9% | 0.700 | 69.6% |
| Complement Naive Bayes | 86.8% | 0.866 | 75.6% |
| logistic regression (word + char n-grams) | 86.5% | 0.868 | 88.0% |
| **linear SVM, calibrated (word + char n-grams)** | **89.1%** | **0.892** | **87.8%** |

**With a human hand-off:**

- the model auto-routes **81.4%** of tickets at **97.0%** accuracy and sends the remaining 18.6% to an agent
- **99%** of vague tickets ("not working", "problem with transaction") are handed off rather than guessed
- **P1 detection** catches **95%** of urgent tickets (precision 65%). Missing a fraud report costs far more
  than an extra look
- **label noise:** 465 training tickets are flagged as probably mis-filed. 74% really are, which recovers 75%
  of all agent filing mistakes

![coverage](reports/figures/coverage_accuracy.png)

## Why the data is hard (on purpose)

`triage/simulate.py` builds 14k tickets from templates, then adds the things that make real triage messy:

- **shared vocabulary** across queues ("payment", "account", "money" appear everywhere)
- **two problems in one ticket** (18%), and agents disagree about which one is primary
- **vague tickets** (6%): the agent routed them using account context the text doesn't contain, so no model
  can get them right from the text alone
- typos, Hinglish ("paisa kat gaya", "refund kab aayega"), synonyms, signatures, pasted phone numbers and emails
- **5% of training labels are wrong** (agent filing mistakes). Evaluation uses the true queue.
- **one phrasing per queue is held out of training entirely** to test generalisation to new wording

## How it works

```
text -> sign-off stripping -> PII redaction (<phone> <email> <txn_id>) -> <amount> normalisation
     -> TF-IDF word 1-2 grams  +  TF-IDF char_wb 3-5 grams
     -> LinearSVC (class-balanced) -> Platt calibration (3-fold) -> confidence
     -> confidence >= 0.69 ? auto-route : human review
```

- **Char n-grams** matter here. They're why logistic and SVM handle typos and Hinglish, and why they hold
  up on unseen phrasings where Naive Bayes drops 11 points.
- **Calibration** turns SVM margins into probabilities you can set a policy on. The threshold is the lowest
  confidence at which the auto-routed slice still hits 97% accuracy.
- **Caveat:** on phrasings it has never seen, the model is appropriately cautious and only auto-routes 23%.
  But those it does route are 89% accurate, not 97%. Calibration fitted on familiar text doesn't fully
  transfer to new wording, so the threshold needs rechecking whenever new ticket types appear.
- **Label-noise detection:** 5-fold out-of-fold probabilities. A ticket is flagged when the model gives its
  filed queue < 10% and some other queue > 80% (the idea behind cleanlab's confident learning).

![confusion](reports/figures/confusion_matrix.png)

**What each queue keys on** (from a separate, strongly regularised word-only model, because the production
model's word weights are dominated by char n-grams and noise):

| queue | top terms |
|---|---|
| fraud_report | did transaction, gone, block, asking otp, unauthorised |
| refund_status | credited, refund, reversal, days, order |
| login_access | pin, changed phone, access, otp coming |
| kyc_verification | kyc, pan, aadhaar, video kyc, midway |
| billing_charges | fee, gst, subscription fee, charged, extra |

## API

```bash
make up      # train in a container, then serve on :8000
make try     # POST examples/tickets.json
```

```json
{"ticket_id": "T1", "queue": "payment_failed", "confidence": 0.667, "route": "human_review", "priority": "normal",
 "redacted_text": "hi paisa kat gaya but payment faild dikha raha hai, txn <txn_id>. my number is <phone>"}
{"ticket_id": "T2", "queue": "fraud_report", "confidence": 0.889, "route": "auto", "priority": "P1", ...}
{"ticket_id": "T3", "queue": "payment_failed", "confidence": 0.290, "route": "human_review", ...}      <- "not working"
```

Raw ticket text is never logged. Logs get the normalised, redacted version.

## Tests

- PII redaction (Indian mobile formats, emails, transaction ids) and normalisation
- learned models beat keyword rules by a clear margin
- the abstain-threshold maths on a hand-built case
- calibrated confidence is meaningful: high-confidence predictions are much more accurate than low-confidence ones
- API: fraud ticket goes to the fraud queue + P1, PII is redacted, a vague ticket goes to a human, empty text gets a 422

## Layout

```
triage/
  simulate.py   ticket generator (ambiguity, noise, held-out phrasings)
  text.py       normalisation + PII redaction
  models.py     keyword rules, NB, logistic, calibrated SVM, explainer
  train.py      evaluation, abstain threshold, P1 model, label-noise detection, figures
  api.py        FastAPI service
```

# Scam Message Detector 🛡️

**Paste a suspicious SMS. Find out if it's a scam — before you lose money.**

Every day in India, people lose money to fake bank alerts, UPI collect-request
fraud ("enter your PIN to receive money"), fake KYC warnings, electricity-bill
disconnection threats, OTP phishing, and too-good work-from-home job offers.
This project fine-tunes a small pretrained AI language model (BERT) to spot
those messages and explain the red flags in plain English.

It is **not** an API wrapper: the model is trained here, from real labelled
data, and runs fully offline on your own computer. No API key, no account,
no message ever leaves your machine.

![Web UI](docs/screenshot-ui.png)

## What it does

- **Web UI** — paste a message, get a verdict with a scam-risk meter and the
  specific red flags found ("asks you to enter your UPI PIN — you never need
  a PIN to *receive* money").
- **API** — `POST /predict {"text": "..."}` → label, confidence, scam
  probability, signals, plain-English explanation.
- **CLI** — check a message from the terminal.

Example:

```
$ python -m scam_detector.cli "Dear customer, you have received a collect request of Rs.4,999 on PhonePe. Enter your UPI PIN to receive the money."
⚠️  SCAM  (confidence 98%, scam risk 98%)
This looks like a scam (98% confident). Do not click links, share OTPs, or
enter your UPI PIN. Red flags: Asks you to enter your UPI PIN / approve a
collect request — you never need a PIN to *receive* money.
```

## How it works (technical)

| Piece | Choice |
|---|---|
| Base model | `google/bert_uncased_L-6_H-256_A-4` — official small BERT (6 layers, 256 hidden, ~11M params), pretrained by Google |
| Fine-tuning | Full fine-tune of every layer, PyTorch, AdamW lr 2e-5, linear schedule with 10% warmup, class-weighted cross-entropy (scams are the minority; missing one costs more), batch 32, dynamic padding, max length 96 tokens, 3 epochs, best checkpoint chosen by validation scam-F1 |
| Why not DistilBERT | Measured >12 s/step on the ~1.5-CPU sandbox this was built in (~1 hour for 2 epochs). The small BERT trains in minutes and every layer is still fine-tuned. On a bigger machine: `python scripts/train.py --base-model distilbert-base-uncased` |
| Serving | FastAPI + a single-page UI; model loaded once, CPU inference |
| Explanations | Transparent rule-based red-flag extraction on top of the model probability (the model decides, the rules explain) |

### Data

Two sources, combined and labelled by origin in the code:

1. **UCI SMS Spam Collection** (real messages) — 5,574 English SMS labelled
   ham/spam, downloaded from
   [archive.ics.uci.edu](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
   Spam → scam, ham → legitimate.
2. **Synthetic India-specific examples** written for this project
   (template-based with randomised names/amounts/banks/links, seeded):
   600 scam (UPI collect-request, fake KYC, electricity-bill threats, OTP
   phishing, KBC/lottery, fake WFH jobs, courier/customs fees, loan and
   investment fraud) + 600 legitimate (real-style bank alerts, OTPs that say
   "do not share", delivery notices, UPI confirmations, PNR, bills).

After deduplication: **6,359 messages**, split stratified 70/15/15
(train 4,450 / validation 953 / test 956), deduplicated *before* splitting
so no identical message appears in two splits.

### Results (held-out test set, never seen in training)

Real run: 3 epochs, 420 steps, 19.2 minutes wall time on a ~1.5-CPU sandbox
(epoch 1 was slowed by other work on the box; epochs 2–3 took 226 s and
184 s). Training loss fell 0.78 → ~0.08. Validation scam-F1 improved every
epoch (0.937 → 0.967 → 0.976), so the epoch-3 checkpoint was selected.

Test set: 956 messages (187 scam / 769 legitimate).

| Metric | Legitimate | Scam |
|---|---|---|
| Precision | 98.8% | 97.8% |
| Recall | 99.5% | 95.2% |
| F1 | 0.992 | 0.965 |

**Overall accuracy: 98.6%.** Confusion matrix: 765 legitimate correctly
passed, 4 false alarms, 178 scams caught, 9 scams missed.

Per-source breakdown (the honest view):

| Test subset | n | Accuracy | Scam precision | Scam recall | Scam F1 |
|---|---|---|---|---|---|
| UCI real SMS only | 776 | 98.3% | 95.7% | 90.9% | 0.933 |
| Synthetic India only | 180 | 100% | 100% | 100% | 1.000 |

The synthetic subset shares templates with training data, so its perfect
score is expected and should not be quoted as real-world performance — the
UCI-only row is the stricter signal. Demo: 12/12 example messages (UPI,
KYC, electricity-bill, KBC, fake-job and customs scams vs real OTP, bank
alert, delivery, UPI confirmation) classified correctly, 7–71 ms per
message on CPU after warmup.

![Confusion matrix](docs/confusion-matrix.png)
![Training loss](docs/loss-curve.png)

Full numbers, loss history and per-source breakdown: [`docs/metrics.json`](docs/metrics.json).
Demo predictions on 12 example messages: [`samples/demo-results.json`](samples/demo-results.json).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Train (downloads the base model + uses data/SMSSpamCollection; CPU, minutes)
python scripts/train.py

# 2. Serve the web UI + API
PYTHONPATH=src uvicorn scam_detector.app:app --port 8000
# open http://127.0.0.1:8000

# 3. Or use the CLI
PYTHONPATH=src python -m scam_detector.cli "Your account will be blocked, verify now at bit.ly/x"

# 4. Demo + tests
python scripts/demo.py
python -m pytest tests/ -q
```

The fine-tuned weights (~51 MB) are not committed to git; `scripts/train.py`
recreates them (seed 42; exact numbers may vary slightly with hardware).

## Honest limitations

- **Synthetic data caveat:** the India-specific examples are templates I
  wrote, not real collected fraud SMS. Held-out synthetic messages share
  templates with training ones, so synthetic-only scores flatter the model.
  The UCI-only test breakdown in `docs/metrics.json` is the stricter signal.
  Real-world Indian scam SMS (Hinglish, regional languages, new scripts)
  will be harder than either number suggests.
- **Language coverage:** English (and light Hinglish patterns in templates).
  Hindi/regional-language messages in native script are not covered.
- **Not a guarantee:** a "legitimate" verdict is not proof a message is safe,
  and scammers adapt. Never share OTPs/PINs; when in doubt call your bank on
  its official number.
- **Small model:** chosen for CPU training speed; a larger base model
  (DistilBERT/BERT-base) would likely do somewhat better.
- **CPU inference:** measured 7–71 ms per message after warmup on this
  sandbox; fine for checking messages, not built for bulk filtering at
  carrier scale.

## Project structure

```
data/SMSSpamCollection        real UCI dataset (downloaded)
src/scam_detector/
  data.py                     dataset loading, synthetic generation, splits
  model.py                    fine-tuned model wrapper / prediction
  explain.py                  red-flag signal extraction
  app.py                      FastAPI app + web UI
  cli.py                      command-line checker
scripts/train.py              fine-tuning + evaluation + plots
scripts/demo.py               end-to-end demo on example messages
tests/                        pytest suite
docs/metrics.json             real training metrics
samples/demo-results.json     demo predictions
```

Built by [Shakhar Deb](https://github.com/Shahjesj) as part of a public
portfolio of Python/ML projects.

"""End-to-end demo: run the fine-tuned model on example messages.

Writes samples/demo-results.json and prints a readable table.
Usage: python scripts/demo.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scam_detector.model import ScamDetector

EXAMPLES: list[tuple[str, str]] = [
    ("scam", "Dear customer, you have received a collect request of Rs.4,999 on PhonePe. Enter your UPI PIN to receive the money in your account."),
    ("scam", "Dear SBI customer, your account will be BLOCKED today as KYC is incomplete. Update KYC immediately: sbi-kyc-update.xyz"),
    ("scam", "Dear consumer, your electricity connection will be disconnected tonight at 9:30 PM due to unpaid bill. Pay immediately or call 9876543210"),
    ("scam", "Congratulations! You have won Rs.25,00,000 in KBC lucky draw. To claim your prize pay processing fee Rs.999 via UPI."),
    ("scam", "Work from home job! Earn Rs.50,000 per month doing simple data entry on mobile. WhatsApp 8765432109 to join, registration fee Rs.499 only."),
    ("scam", "Your parcel is held at customs. Pay Rs.1,499 clearance fee within 24 hours or it will be returned: courier-fee-pay.site"),
    ("legitimate", "482913 is your OTP for SBI transaction of Rs.2,500. Do not share this OTP with anyone. Bank never asks for OTP."),
    ("legitimate", "Dear customer, Rs.1,499 debited from your HDFC Bank A/c XX4321 on 12-Dec-26. Available balance Rs.58,320.10. Not you? Call 1800-123-4567."),
    ("legitimate", "Your Amazon order has been shipped and will be delivered by tomorrow. Track in the Amazon app."),
    ("legitimate", "UPI payment of Rs.499 to Priya successful via Google Pay. UPI Ref No 634512789012."),
    ("legitimate", "Hi Rahul, meeting rescheduled to 4 PM today. Please join the video call from the calendar invite."),
    ("scam", "FREE entry in 2 a wkly comp to win FA Cup final tkts. Text FA to 87121 to receive entry question. T&C's apply."),
]


def main() -> None:
    detector = ScamDetector()
    results = []
    correct = 0
    for expected, text in EXAMPLES:
        start = time.time()
        result = detector.predict(text)
        ms = round((time.time() - start) * 1000)
        ok = result["label"] == expected
        correct += ok
        results.append({"expected": expected, "text": text, "latency_ms": ms, **result})
        print(f"[{'OK ' if ok else 'MISS'}] expected={expected:<10} got={result['label']:<10} "
              f"scam_risk={result['scam_probability']:.1%} ({ms} ms)")
        print(f"       {text[:100]}")
    print(f"\n{correct}/{len(EXAMPLES)} demo messages classified as expected.")
    out = Path(__file__).resolve().parents[1] / "samples" / "demo-results.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

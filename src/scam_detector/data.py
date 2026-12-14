"""Dataset building for the scam message detector.

Two data sources, combined honestly and labelled by origin:

1. UCI SMS Spam Collection (real messages, downloaded from
   https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
   5,574 English SMS labelled ham/spam. We map spam -> scam (1),
   ham -> legitimate (0).

2. Synthetic India-specific examples written for this project
   (``generate_synthetic_india``). Template-based with randomised slots
   (names, amounts, banks, links) so examples vary. These cover fraud
   patterns the UCI set predates: UPI collect-request fraud, fake KYC,
   electricity-bill disconnection threats, OTP phishing, fake
   work-from-home jobs, courier/customs fees, loan-app and investment
   scams -- plus matching legitimate messages (real-style bank alerts,
   OTPs that say "do not share", delivery notices, UPI confirmations)
   so the model learns the difference instead of flagging every bank SMS.

Synthetic data is a teaching aid, not real-world evidence; the README
says so. Splits are stratified and deduplicated before splitting so no
identical message appears in two splits (no leakage).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
UCI_PATH = DATA_DIR / "SMSSpamCollection"

SCAM = 1
LEGIT = 0
LABEL_NAMES = {LEGIT: "legitimate", SCAM: "scam"}


@dataclass(frozen=True)
class Example:
    text: str
    label: int  # 1 = scam, 0 = legitimate
    source: str  # "uci" or "synthetic-india"


def normalize(text: str) -> str:
    """Light cleanup only; the transformer tokenizer does the rest."""
    return re.sub(r"\s+", " ", text).strip()


def load_uci(path: Path = UCI_PATH) -> list[Example]:
    """Load the UCI SMS Spam Collection (tab-separated label/text)."""
    examples: list[Example] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if "\t" not in line:
                continue
            label, text = line.split("\t", 1)
            text = normalize(text)
            if not text:
                continue
            examples.append(
                Example(text=text, label=SCAM if label == "spam" else LEGIT, source="uci")
            )
    return examples


# ---------------------------------------------------------------------------
# Synthetic India-specific examples (written for this project, template based)
# ---------------------------------------------------------------------------

_BANKS = ["SBI", "HDFC Bank", "ICICI Bank", "Axis Bank", "PNB", "Bank of Baroda", "Kotak", "Canara Bank"]
_NAMES = ["Rahul", "Priya", "Amit", "Sneha", "Vikram", "Anjali", "Rohan", "Kavita", "Arjun", "Meera", "Suresh", "Divya"]
_CITIES = ["Delhi", "Mumbai", "Bangalore", "Chennai", "Hyderabad", "Pune", "Kolkata", "Jaipur", "Lucknow", "Guwahati"]
_AMOUNTS = ["499", "999", "1,499", "2,500", "4,999", "9,999", "15,000", "25,000", "49,999", "75,000", "1,00,000", "2,50,000"]
_SCAM_LINKS = [
    "bit.ly/kyc-verify-now", "sbi-kyc-update.xyz", "hdfc-secure-login.top",
    "tinyurl.com/upi-refund", "bank-verify.in.net", "kbc-prize-claim.click",
    "electricity-bill-pay.xyz", "job-offer-apply.online", "courier-fee-pay.site",
    "rbi-refund-claim.xyz", "loan-approve-fast.top", "telegram-profit-tips.click",
]
_PHONES = ["9876543210", "8765432109", "7654321098", "9988776655", "9123456780", "8012345678"]
_APPS = ["PhonePe", "Google Pay", "Paytm", "BHIM UPI"]
_COMPANIES = ["Amazon", "Flipkart", "Swiggy", "Zomato", "Myntra", "Meesho"]
_COURIERS = ["Delhivery", "BlueDart", "DTDC", "India Post", "Ekart"]


def _scam_templates(rng: random.Random) -> list[str]:
    bank, name, amt = rng.choice(_BANKS), rng.choice(_NAMES), rng.choice(_AMOUNTS)
    link, phone, app = rng.choice(_SCAM_LINKS), rng.choice(_PHONES), rng.choice(_APPS)
    city, company, courier = rng.choice(_CITIES), rng.choice(_COMPANIES), rng.choice(_COURIERS)
    acct = rng.randint(1000, 9999)
    return [
        # UPI collect-request fraud
        f"Dear customer, you have received a collect request of Rs.{amt} on {app}. Enter your UPI PIN to receive the money in your account.",
        f"Congratulations! Rs.{amt} cashback approved on your {app}. Approve the collect request and enter PIN to claim within 2 hours.",
        f"Your {app} refund of Rs.{amt} is pending. Accept the payment request and enter your UPI PIN to get refund instantly.",
        # Fake KYC / account freeze
        f"Dear {bank} customer, your account will be BLOCKED today as KYC is incomplete. Update KYC immediately: {link}",
        f"URGENT: Your {bank} net banking is suspended due to PAN not updated. Verify now at {link} or account will be frozen in 24 hrs.",
        f"Your {bank} debit card ending {acct} is blocked for security reasons. Reactivate by clicking {link} and entering card details.",
        # Electricity bill
        f"Dear consumer, your electricity connection will be disconnected tonight at 9:30 PM due to unpaid bill. Pay immediately: {link} or call {phone}",
        f"Electricity Dept: Last month bill not updated, power supply will be cut today. Contact officer on {phone} and pay Rs.{amt} now.",
        # OTP phishing
        f"Dear customer, share the OTP sent to your mobile to complete your {bank} verification. Our executive will call you shortly. Do not delay.",
        f"Your {bank} account shows suspicious login. To secure it, tell the OTP you received to our support team on {phone}.",
        # Lottery / prize
        f"Congratulations {name}! You have won Rs.{amt} in KBC lucky draw. To claim your prize pay processing fee Rs.999 via UPI to {phone}.",
        f"You are selected for {company} anniversary gift iPhone 15. Claim now, pay only delivery charge: {link}",
        # Fake job / work from home
        f"Work from home job! Earn Rs.{amt} per month doing simple data entry on mobile. No experience needed. WhatsApp {phone} to join, registration fee Rs.499 only.",
        f"Dear {name}, you are shortlisted for online part-time job, daily income Rs.3000-5000. Like videos and earn. Contact on WhatsApp {phone}.",
        f"Part time job offer: Earn Rs.800 per hour from home. Limited seats, apply now {link}. Small security deposit required.",
        # Refund / customs / courier fee
        f"Your {courier} parcel is held at customs. Pay Rs.{amt} clearance fee within 24 hours or parcel will be returned: {link}",
        f"Dear customer, your {company} order refund of Rs.{amt} failed. Update bank details here to receive refund: {link}",
        # Loan / investment
        f"Pre-approved personal loan Rs.{amt} at 0% interest, no documents needed. Amount will be credited in 10 minutes. Apply: {link}",
        f"Join our Telegram channel and double your money in 7 days with guaranteed stock tips. Invest Rs.5000 get Rs.15000. Contact {phone}.",
        # SIM / tax / misc
        f"Your SIM card will be deactivated in 24 hours. To upgrade to 5G eSIM, share OTP and Aadhaar details with our executive.",
        f"Income Tax Dept: You are eligible for refund of Rs.{amt}. Verify your bank account to receive refund: {link}",
        f"Dear {name}, your {bank} account has been credited with Rs.{amt} by mistake. Please return it to UPI id {phone}@upi immediately to avoid legal action.",
    ]


def _legit_templates(rng: random.Random) -> list[str]:
    bank, name, amt = rng.choice(_BANKS), rng.choice(_NAMES), rng.choice(_AMOUNTS)
    app, company, courier = rng.choice(_APPS), rng.choice(_COMPANIES), rng.choice(_COURIERS)
    acct = rng.randint(1000, 9999)
    otp = rng.randint(100000, 999999)
    bal = rng.choice(["12,450.75", "58,320.10", "3,210.00", "1,24,560.45", "8,975.30"])
    date = f"{rng.randint(1, 28):02d}-{rng.choice(['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'])}-26"
    return [
        # Bank alerts
        f"Dear customer, Rs.{amt} debited from your {bank} A/c XX{acct} on {date}. Available balance Rs.{bal}. Not you? Call 1800-123-4567.",
        f"{bank}: Rs.{amt} credited to your account XX{acct} on {date} via NEFT. Available balance Rs.{bal}.",
        f"Your {bank} credit card ending {acct} was used for Rs.{amt} at {company} on {date}. If not done by you, block card via mobile app.",
        f"Salary of Rs.{amt} credited to your {bank} account XX{acct}. Balance Rs.{bal}.",
        # Real OTP format
        f"{otp} is your OTP for {bank} transaction of Rs.{amt}. Do not share this OTP with anyone. Bank never asks for OTP.",
        f"Your OTP for {app} login is {otp}. Valid for 10 minutes. Never share it with anyone, including bank staff.",
        # UPI confirmations
        f"UPI payment of Rs.{amt} to {name} successful via {app}. UPI Ref No {rng.randint(100000000000, 999999999999)}.",
        f"You received Rs.{amt} from {name} via UPI. Your {bank} balance is Rs.{bal}.",
        # Delivery / orders
        f"Your {company} order has been shipped and will be delivered by tomorrow. Track in the {company} app.",
        f"{courier}: Your parcel is out for delivery today. Delivery executive will call you. Please keep your phone reachable.",
        f"Your {company} order of Rs.{amt} has been delivered. Thank you for shopping with us.",
        # Bills / recharge / travel
        f"Your electricity bill of Rs.{amt} for this month is generated. Due date {date}. Pay via your bank app or official website.",
        f"Recharge successful! Rs.{amt} plan activated with 1.5GB/day data for 28 days. Thank you.",
        f"PNR {rng.randint(1000000000, 9999999999)}: Train 12501 departs {rng.choice(_CITIES)} at 06:15 on {date}. Seat B4/32 confirmed. Happy journey!",
        f"Reminder: Your dentist appointment is tomorrow at 11 AM. Reply C to confirm or call the clinic to reschedule.",
        f"Hi {name}, your EMI of Rs.{amt} for {bank} home loan is due on {date}. Please maintain sufficient balance.",
        f"Your FD of Rs.{amt} with {bank} matures on {date}. Visit your home branch or use net banking to renew.",
        f"Dear {name}, meeting rescheduled to 4 PM today. Please join the video call from the calendar invite. - Team",
    ]


def generate_synthetic_india(n_per_class: int = 600, seed: int = 42) -> list[Example]:
    """Generate labelled synthetic India-specific examples (seeded, varied)."""
    rng = random.Random(seed)
    examples: list[Example] = []
    seen: set[str] = set()
    for label, make in ((SCAM, _scam_templates), (LEGIT, _legit_templates)):
        produced = 0
        attempts = 0
        while produced < n_per_class and attempts < n_per_class * 30:
            attempts += 1
            text = normalize(rng.choice(make(rng)))
            if text in seen:
                continue
            seen.add(text)
            examples.append(Example(text=text, label=label, source="synthetic-india"))
            produced += 1
    rng.shuffle(examples)
    return examples


def build_dataset(seed: int = 42) -> dict[str, list[Example]]:
    """Combine sources, dedupe, and split stratified 70/15/15 train/val/test."""
    all_examples = load_uci() + generate_synthetic_india(seed=seed)

    # Dedupe on normalized lowercase text BEFORE splitting (no leakage).
    unique: dict[str, Example] = {}
    for ex in all_examples:
        unique.setdefault(ex.text.lower(), ex)
    examples = list(unique.values())

    rng = random.Random(seed)
    splits: dict[str, list[Example]] = {"train": [], "val": [], "test": []}
    for label in (LEGIT, SCAM):
        bucket = [e for e in examples if e.label == label]
        rng.shuffle(bucket)
        n = len(bucket)
        n_train, n_val = int(n * 0.70), int(n * 0.15)
        splits["train"] += bucket[:n_train]
        splits["val"] += bucket[n_train:n_train + n_val]
        splits["test"] += bucket[n_train + n_val:]
    for split in splits.values():
        rng.shuffle(split)
    return splits


def dataset_summary(splits: dict[str, list[Example]]) -> dict:
    summary: dict = {}
    for name, split in splits.items():
        summary[name] = {
            "total": len(split),
            "scam": sum(1 for e in split if e.label == SCAM),
            "legitimate": sum(1 for e in split if e.label == LEGIT),
            "uci": sum(1 for e in split if e.source == "uci"),
            "synthetic_india": sum(1 for e in split if e.source == "synthetic-india"),
        }
    return summary

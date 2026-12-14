"""Plain-English signal extraction to explain a verdict.

The transformer gives the probability; these transparent rules name the
red flags a human would spot, so the user learns *why* a message looks
like a scam. Signals are explanations, not the decision itself.
"""

from __future__ import annotations

import re

_URL = re.compile(r"(https?://|www\.|bit\.ly|tinyurl|\b\w+\.(xyz|top|click|site|online|net|in)\b)", re.I)
_PHONE = re.compile(r"\b[6-9]\d{9}\b")

_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(collect request|enter (your )?(upi )?pin|approve the (collect|payment) request)\b", re.I),
     "Asks you to enter your UPI PIN / approve a collect request — you never need a PIN to *receive* money"),
    (re.compile(r"\b(share|tell|give).{0,20}\botp\b|\botp\b.{0,20}(share|tell|executive|support team)\b", re.I),
     "Asks you to share an OTP — banks never ask for OTPs"),
    (re.compile(r"\b(kyc|pan (not )?updated|account (will be )?(blocked|frozen|suspended)|deactivated|disconnected tonight|power supply will be cut)\b", re.I),
     "Threatens account/SIM/power cutoff to create panic"),
    (re.compile(r"\b(urgent|immediately|within \d+ (hours?|hrs|minutes)|last chance|act now|today only|limited seats)\b", re.I),
     "Uses urgency pressure so you act without thinking"),
    (re.compile(r"\b(won|winner|lottery|lucky draw|prize|gift|claim your|cashback approved)\b", re.I),
     "Promises a prize, gift or cashback you did not enter for"),
    (re.compile(r"\b(work from home|part.?time job|earn rs\.?\s?\d|daily income|registration fee|security deposit)\b", re.I),
     "Too-good job/income offer, often with an upfront fee"),
    (re.compile(r"\b(double your money|guaranteed (returns|profit|stock)|telegram|invest rs)\b", re.I),
     "Guaranteed-return investment pitch — a classic fraud pattern"),
    (re.compile(r"\b(processing fee|clearance fee|delivery charge|pay rs\.?\s?\d+ (via|to|now|immediately))\b", re.I),
     "Asks for a small upfront payment to release something bigger"),
    (re.compile(r"\b(update (kyc|bank details|pan)|verify (now|your)|reactivate|refund.{0,30}(failed|pending|update))\b", re.I),
     "Asks you to verify/update bank details through a message"),
    (re.compile(r"\b(credited.{0,40}by mistake|return it|legal action)\b", re.I),
     "Claims money was sent by mistake and pressures you to return it"),
]


def extract_signals(text: str) -> list[str]:
    """Return human-readable red-flag signals found in the message."""
    signals: list[str] = []
    # A genuine OTP warning ("do not share this OTP") is the opposite of phishing.
    otp_warning = re.search(r"\b(do not|never|don't)\s+share\b", text, re.I)
    for pattern, description in _RULES:
        if otp_warning and "share an OTP" in description:
            continue
        if pattern.search(text):
            signals.append(description)
    if _URL.search(text):
        signals.append("Contains a link — banks and government offices rarely send action links by SMS")
    if _PHONE.search(text):
        signals.append("Asks you to contact a personal mobile number instead of an official helpline")
    if text.isupper() and len(text) > 30:
        signals.append("Written in ALL CAPS to grab attention and create alarm")
    return signals


def verdict_text(label: str, confidence: float, signals: list[str]) -> str:
    pct = round(confidence * 100)
    if label == "scam":
        base = f"This looks like a scam ({pct}% confident). Do not click links, share OTPs, or enter your UPI PIN."
    else:
        base = f"This looks legitimate ({pct}% confident). Still, never share OTPs or PINs with anyone."
    if signals:
        base += " Red flags: " + "; ".join(signals) + "."
    return base

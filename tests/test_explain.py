from scam_detector.explain import extract_signals, verdict_text

UPI_SCAM = ("Dear customer, you have received a collect request of Rs.4,999 on PhonePe. "
            "Enter your UPI PIN to receive the money in your account.")
REAL_OTP = ("482913 is your OTP for SBI transaction of Rs.2,500. "
            "Do not share this OTP with anyone. Bank never asks for OTP.")


def test_upi_collect_request_flagged():
    signals = extract_signals(UPI_SCAM)
    assert any("UPI PIN" in s for s in signals)


def test_real_otp_not_flagged_as_otp_phishing():
    signals = extract_signals(REAL_OTP)
    assert not any("share an OTP" in s for s in signals)


def test_link_and_personal_number_signals():
    signals = extract_signals(
        "Your account will be blocked. Verify now at sbi-kyc-update.xyz or call 9876543210"
    )
    assert any("link" in s for s in signals)
    assert any("personal mobile number" in s for s in signals)
    assert any("panic" in s for s in signals)


def test_prize_and_job_signals():
    assert any("prize" in s for s in extract_signals(
        "Congratulations! You have won Rs.25,000 in KBC lucky draw."))
    assert any("job" in s for s in extract_signals(
        "Work from home job! Earn Rs.50000 per month. Registration fee Rs.499 only."))


def test_verdict_text_scam_and_legit():
    scam = verdict_text("scam", 0.97, ["Contains a link"])
    assert "scam" in scam and "97%" in scam and "Contains a link" in scam
    legit = verdict_text("legitimate", 0.88, [])
    assert "legitimate" in legit and "88%" in legit

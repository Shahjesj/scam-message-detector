"""Command-line interface: check a message from the terminal.

Usage:
    python -m scam_detector.cli "Dear customer, your account will be blocked..."
    echo "message text" | python -m scam_detector.cli -
"""

from __future__ import annotations

import argparse
import json
import sys

from .model import ScamDetector


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check if a message looks like a scam.")
    parser.add_argument("text", nargs="+", help="Message text, or - to read from stdin")
    parser.add_argument("--json", action="store_true", help="Print raw JSON result")
    args = parser.parse_args(argv)

    text = sys.stdin.read() if args.text == ["-"] else " ".join(args.text)
    try:
        result = ScamDetector().predict(text)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        icon = "⚠️  SCAM" if result["label"] == "scam" else "✅ LEGITIMATE"
        print(f"{icon}  (confidence {result['confidence']:.0%}, "
              f"scam risk {result['scam_probability']:.0%})")
        print(result["explanation"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

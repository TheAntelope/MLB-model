"""Command-line entry point for local previews.

  python -m mlb_model.cli                 # today's predictions
  python -m mlb_model.cli --date YYYY-MM-DD

Useful for sanity-checking the model output without deploying.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date

from .pipeline import run_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MLB score predictions.")
    parser.add_argument(
        "--date",
        type=lambda s: date.fromisoformat(s),
        default=None,
        help="Target date in YYYY-MM-DD (defaults to today in US Eastern).",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    payload = run_predictions(on_date=args.date)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

"""Inspect committed representative-run test predictions without model checkpoints.

Examples::

    uv run --frozen python scripts/inspect_predictions.py --query "weather" --limit 5
    uv run --frozen python scripts/inspect_predictions.py --intent oos --outcome any_error --limit 5
    uv run --frozen python scripts/inspect_predictions.py --outcome disagreed --limit 5
"""

from __future__ import annotations

import argparse
import sys

from src.enums import ModelID
from src.predict import (
    DEFAULT_INSPECTION_LIMIT,
    OutcomeFilter,
    PredictionFilter,
    filter_predictions,
    format_prediction_report,
    iter_representative_predictions,
)


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer >= 1, got {raw!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError(f"Expected integer >= 1, got {value}")
    return value


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter and compare committed representative-run test predictions across models.",
    )
    parser.add_argument(
        "--query",
        default=None,
        help="Case-insensitive substring to match against held-out test query text.",
    )
    parser.add_argument(
        "--intent",
        default=None,
        help="Exact ground-truth intent label name to filter (e.g., 'translate' or 'oos').",
    )
    parser.add_argument(
        "--predicted-intent",
        default=None,
        help="Match examples where at least one selected model predicted this intent label.",
    )
    parser.add_argument(
        "--outcome",
        type=OutcomeFilter,
        choices=list(OutcomeFilter),
        default=OutcomeFilter.ALL,
        help="Filter by cross-model correctness or disagreement (default: all).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        choices=["all", *ModelID],
        help="Models to compare (default: all).",
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        default=DEFAULT_INSPECTION_LIMIT,
        help=f"Maximum matching examples to print (default: {DEFAULT_INSPECTION_LIMIT}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    model_ids = list(ModelID) if "all" in args.models else [ModelID(m) for m in args.models]
    criteria = PredictionFilter(
        query_substring=args.query,
        true_intent=args.intent,
        predicted_intent=args.predicted_intent,
        outcome=args.outcome,
    )
    records = iter_representative_predictions(model_ids)
    shown, total_matches = filter_predictions(records, criteria, limit=args.limit)
    print(format_prediction_report(shown, total_matches=total_matches, criteria=criteria))


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

"""Offline inspection of ledger-verified representative-run benchmark predictions.

Because trained ``.pt`` checkpoints are intentionally excluded from version
control, fresh clones inspect model behavior through the committed test-split
prediction tables resolved via each model's authoritative ``run_ledger.json``
and ``representative_run.json``.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from src.constants import AGGREGATE_SUBDIR, PROJECT_ROOT, model_output_dir
from src.enums import ModelID
from src.run_ledger import load_current_generation, resolve_current_run

PREDICTIONS_FILENAME: str = "final_predictions.csv"
REPRESENTATIVE_FILENAME: str = "representative_run.json"
DEFAULT_INSPECTION_LIMIT: int = 5


class OutcomeFilter(StrEnum):
    """Cross-model prediction outcome filters across selected models."""

    ALL = "all"
    ANY_ERROR = "any_error"
    ALL_WRONG = "all_wrong"
    DISAGREED = "disagreed"
    ALL_CORRECT = "all_correct"


@dataclass(frozen=True)
class ModelPrediction:
    """Single model's representative-run prediction on one test example."""

    model_id: ModelID
    run_id: str
    predicted_label_id: int
    predicted_label_name: str
    max_confidence: float
    is_correct: bool


@dataclass(frozen=True)
class CrossModelPrediction:
    """Aligned predictions across selected models for one test example."""

    example_index: int
    text: str
    true_label_id: int
    true_label_name: str
    predictions: tuple[ModelPrediction, ...]

    @property
    def all_correct(self) -> bool:
        """True when every selected model predicted the ground-truth label."""
        return all(pred.is_correct for pred in self.predictions)

    @property
    def all_wrong(self) -> bool:
        """True when every selected model misclassified the example."""
        return all(not pred.is_correct for pred in self.predictions)

    @property
    def any_error(self) -> bool:
        """True when at least one selected model misclassified the example."""
        return any(not pred.is_correct for pred in self.predictions)

    @property
    def models_disagree(self) -> bool:
        """True when selected models predicted at least two distinct labels."""
        return len({pred.predicted_label_id for pred in self.predictions}) > 1


@dataclass(frozen=True)
class PredictionFilter:
    """Criteria for filtering aligned test-split predictions."""

    query_substring: str | None = None
    true_intent: str | None = None
    predicted_intent: str | None = None
    outcome: OutcomeFilter = OutcomeFilter.ALL

    def matches(self, record: CrossModelPrediction) -> bool:
        """Return True if *record* satisfies all configured filter predicates."""
        if self.query_substring is not None and self.query_substring.lower() not in record.text.lower():
            return False
        if self.true_intent is not None and record.true_label_name.lower() != self.true_intent.lower():
            return False
        if self.predicted_intent is not None:
            target = self.predicted_intent.lower()
            if not any(pred.predicted_label_name.lower() == target for pred in record.predictions):
                return False
        if self.outcome is OutcomeFilter.ANY_ERROR:
            return record.any_error
        if self.outcome is OutcomeFilter.ALL_WRONG:
            return record.all_wrong
        if self.outcome is OutcomeFilter.DISAGREED:
            return record.models_disagree
        if self.outcome is OutcomeFilter.ALL_CORRECT:
            return record.all_correct
        return True


def _resolve_representative_predictions_csv(
    model_id: ModelID,
    *,
    model_dir: Path,
    project_root: Path,
) -> tuple[str, Path]:
    """Resolve and validate the representative run's ``final_predictions.csv`` path."""
    rep_path = model_dir / AGGREGATE_SUBDIR / REPRESENTATIVE_FILENAME
    if not rep_path.is_file():
        raise FileNotFoundError(f"Representative metadata missing for {model_id}: {rep_path}")
    rep_data = json.loads(rep_path.read_text(encoding="utf-8"))
    run_id = str(rep_data["run_id"])
    artifact_path = str(rep_data["artifact_path"])
    run_dir = resolve_current_run(
        model_id,
        run_id,
        artifact_path=artifact_path,
        model_dir=model_dir,
        project_root=project_root,
    )
    csv_path = run_dir / PREDICTIONS_FILENAME
    if not csv_path.is_file():
        raise FileNotFoundError(f"Predictions CSV missing for {model_id} ({run_id}): {csv_path}")
    return run_id, csv_path


def iter_representative_predictions(
    model_ids: Sequence[ModelID] = tuple(ModelID),
    *,
    project_root: Path = PROJECT_ROOT,
) -> Iterator[CrossModelPrediction]:
    """Stream aligned representative-run predictions lazily across *model_ids*."""
    if not model_ids:
        raise ValueError("model_ids must contain at least one ModelID")

    model_dirs = {mid: (project_root / model_output_dir(mid).relative_to(PROJECT_ROOT)) for mid in model_ids}
    load_current_generation(model_ids, model_dirs=model_dirs, project_root=project_root)

    resolved: list[tuple[ModelID, str, Path]] = [
        (mid, *_resolve_representative_predictions_csv(mid, model_dir=model_dirs[mid], project_root=project_root))
        for mid in model_ids
    ]

    with ExitStack() as stack:
        readers: list[tuple[ModelID, str, csv.DictReader[str]]] = []
        for mid, expected_run_id, csv_path in resolved:
            handle = stack.enter_context(csv_path.open("r", encoding="utf-8", newline=""))
            readers.append((mid, expected_run_id, csv.DictReader(handle)))

        only_readers = [reader for _, _, reader in readers]
        for row_tuple in zip(*only_readers, strict=True):
            anchor = row_tuple[0]
            example_index = int(anchor["example_index"])
            text = anchor["text"]
            true_label_id = int(anchor["true_label_id"])
            true_label_name = anchor["true_label_name"]

            per_model: list[ModelPrediction] = []
            for (mid, expected_run_id, _), row in zip(readers, row_tuple, strict=True):
                if (
                    int(row["example_index"]) != example_index
                    or row["text"] != text
                    or int(row["true_label_id"]) != true_label_id
                    or row["true_label_name"] != true_label_name
                ):
                    raise ValueError(f"Aligned prediction mismatch at example_index={example_index} for model {mid}")
                row_run_id = row["run_id"]
                if row_run_id != expected_run_id:
                    raise ValueError(
                        f"Row run_id {row_run_id!r} does not match representative run {expected_run_id!r} for {mid}"
                    )
                pred_id = int(row["predicted_label_id"])
                per_model.append(
                    ModelPrediction(
                        model_id=mid,
                        run_id=row_run_id,
                        predicted_label_id=pred_id,
                        predicted_label_name=row["predicted_label_name"],
                        max_confidence=float(row["max_confidence"]),
                        is_correct=(pred_id == true_label_id),
                    )
                )

            yield CrossModelPrediction(
                example_index=example_index,
                text=text,
                true_label_id=true_label_id,
                true_label_name=true_label_name,
                predictions=tuple(per_model),
            )


def filter_predictions(
    records: Iterator[CrossModelPrediction],
    criteria: PredictionFilter,
    *,
    limit: int = DEFAULT_INSPECTION_LIMIT,
) -> tuple[list[CrossModelPrediction], int]:
    """Collect up to *limit* matching records while counting all matches."""
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    shown: list[CrossModelPrediction] = []
    total_matches = 0
    for record in records:
        if criteria.matches(record):
            total_matches += 1
            if len(shown) < limit:
                shown.append(record)
    return shown, total_matches


def format_prediction_report(
    shown: Sequence[CrossModelPrediction],
    *,
    total_matches: int,
    criteria: PredictionFilter,
) -> str:
    """Render a concise terminal summary of matching representative-run predictions."""
    active_filters: list[str] = [f"outcome={criteria.outcome}"]
    if criteria.query_substring is not None:
        active_filters.append(f"query={criteria.query_substring!r}")
    if criteria.true_intent is not None:
        active_filters.append(f"intent={criteria.true_intent}")
    if criteria.predicted_intent is not None:
        active_filters.append(f"predicted={criteria.predicted_intent}")

    lines: list[str] = [f"Matched {total_matches} test example(s) ({', '.join(active_filters)}); showing {len(shown)}."]
    if not shown:
        return "\n".join(lines)

    for record in shown:
        lines.append("")
        lines.append(f"[{record.example_index:04d}] true={record.true_label_name} | {record.text!r}")
        for pred in record.predictions:
            status = "OK " if pred.is_correct else "ERR"
            lines.append(
                f"  [{status}] {pred.model_id.display_name:<12} -> {pred.predicted_label_name:<24} "
                f"(conf={pred.max_confidence:.4f}, {pred.run_id})"
            )
    return "\n".join(lines)

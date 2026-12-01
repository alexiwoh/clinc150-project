"""Tests for offline saved-prediction streaming and CLI inspection."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from scripts import inspect_predictions
from src.enums import ModelID
from src.predict import (
    CrossModelPrediction,
    ModelPrediction,
    OutcomeFilter,
    PredictionFilter,
    filter_predictions,
    format_prediction_report,
    iter_representative_predictions,
)
from tests.provenance_fixtures import write_current_provenance


def _write_synthetic_prediction_tree(root: Path) -> Path:
    rows_by_model: dict[ModelID, list[tuple[int, str, int, str, int, str, float]]] = {
        ModelID.MLP: [
            (0, "how do i say hello in italian", 61, "translate", 61, "translate", 0.96),
            (1, "dim the screen brightness", 42, "oos", 42, "oos", 0.45),
            (2, "solve x plus two equals five", 42, "oos", 10, "calculator", 0.81),
        ],
        ModelID.TEXT_CNN: [
            (0, "how do i say hello in italian", 61, "translate", 61, "translate", 0.99),
            (1, "dim the screen brightness", 42, "oos", 12, "find_phone", 0.31),
            (2, "solve x plus two equals five", 42, "oos", 10, "calculator", 0.77),
        ],
        ModelID.BILSTM: [
            (0, "how do i say hello in italian", 61, "translate", 61, "translate", 0.98),
            (1, "dim the screen brightness", 42, "oos", 19, "order", 0.62),
            (2, "solve x plus two equals five", 42, "oos", 10, "calculator", 0.69),
        ],
    }

    run_id = "run_01_seed_42"
    for mid, rows in rows_by_model.items():
        model_dir = root / "outputs" / mid
        agg_dir = model_dir / "aggregate"
        run_dir = model_dir / "final_runs" / run_id
        agg_dir.mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(parents=True, exist_ok=True)

        (run_dir / "run_metadata.json").write_text(
            json.dumps(
                {
                    "model_id": mid,
                    "run_id": run_id,
                    "run_index": 1,
                    "seed": 42,
                    "status": "completed",
                }
            )
        )
        (agg_dir / "run_ledger.json").write_text(
            json.dumps(
                {
                    "model_id": mid,
                    "run_count_requested": 1,
                    "run_count_completed": 1,
                    "run_count_failed": 0,
                    "run_count_skipped": 0,
                    "requested_run_ids": [run_id],
                    "completed_run_ids": [run_id],
                    "failed_run_ids": [],
                    "skipped_run_ids": [],
                    "seed_list_requested": [42],
                    "seed_list_completed": [42],
                    "per_run_metadata_refs": {run_id: f"outputs/{mid}/final_runs/{run_id}/run_metadata.json"},
                }
            )
        )
        (agg_dir / "representative_run.json").write_text(
            json.dumps(
                {
                    "model_id": mid,
                    "run_id": run_id,
                    "artifact_path": f"outputs/{mid}/final_runs/{run_id}",
                }
            )
        )
        write_current_provenance(root, mid)

        with (run_dir / "final_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "example_index",
                    "text",
                    "true_label_id",
                    "true_label_name",
                    "predicted_label_id",
                    "predicted_label_name",
                    "run_id",
                    "max_confidence",
                ]
            )
            for idx, text, t_id, t_name, p_id, p_name, conf in rows:
                writer.writerow([idx, text, t_id, t_name, p_id, p_name, run_id, conf])

    return root


@pytest.fixture()
def synthetic_root(tmp_path: Path) -> Path:
    return _write_synthetic_prediction_tree(tmp_path)


class TestPredictionStreamingAndFiltering:
    def test_streams_all_aligned_records(self, synthetic_root: Path) -> None:
        records = list(iter_representative_predictions(project_root=synthetic_root))
        assert len(records) == 3
        assert records[0].all_correct is True
        assert records[0].models_disagree is False
        assert records[1].any_error is True
        assert records[1].all_wrong is False
        assert records[1].models_disagree is True
        assert records[2].all_wrong is True
        assert records[2].models_disagree is False

    @pytest.mark.parametrize(
        ("outcome", "expected_indices"),
        [
            (OutcomeFilter.ALL, [0, 1, 2]),
            (OutcomeFilter.ALL_CORRECT, [0]),
            (OutcomeFilter.ANY_ERROR, [1, 2]),
            (OutcomeFilter.ALL_WRONG, [2]),
            (OutcomeFilter.DISAGREED, [1]),
        ],
    )
    def test_outcome_filters(
        self,
        synthetic_root: Path,
        outcome: OutcomeFilter,
        expected_indices: list[int],
    ) -> None:
        shown, total = filter_predictions(
            iter_representative_predictions(project_root=synthetic_root),
            PredictionFilter(outcome=outcome),
            limit=10,
        )
        assert total == len(expected_indices)
        assert [r.example_index for r in shown] == expected_indices

    def test_query_and_intent_filters_case_insensitive(self, synthetic_root: Path) -> None:
        shown, total = filter_predictions(
            iter_representative_predictions(project_root=synthetic_root),
            PredictionFilter(
                query_substring="BRIGHTNESS",
                true_intent="OOS",
                predicted_intent="ORDER",
            ),
            limit=5,
        )
        assert total == 1
        assert shown[0].example_index == 1

    def test_limit_caps_shown_while_counting_all_matches(self, synthetic_root: Path) -> None:
        shown, total = filter_predictions(
            iter_representative_predictions(project_root=synthetic_root),
            PredictionFilter(outcome=OutcomeFilter.ANY_ERROR),
            limit=1,
        )
        assert total == 2
        assert len(shown) == 1

    def test_invalid_limit_raises(self, synthetic_root: Path) -> None:
        with pytest.raises(ValueError, match="limit must be >= 1"):
            filter_predictions(
                iter_representative_predictions(project_root=synthetic_root),
                PredictionFilter(),
                limit=0,
            )

    def test_empty_model_ids_raises(self, synthetic_root: Path) -> None:
        with pytest.raises(ValueError, match="at least one ModelID"):
            list(iter_representative_predictions((), project_root=synthetic_root))

    def test_detects_cross_model_row_alignment_mismatch(self, synthetic_root: Path) -> None:
        cnn_csv = synthetic_root / "outputs/text_cnn/final_runs/run_01_seed_42/final_predictions.csv"
        cnn_csv.write_text(cnn_csv.read_text().replace("dim the screen brightness", "tampered text"))
        with pytest.raises(ValueError, match="Aligned prediction mismatch"):
            list(iter_representative_predictions(project_root=synthetic_root))

    def test_format_empty_report(self) -> None:
        text = format_prediction_report([], total_matches=0, criteria=PredictionFilter(query_substring="nonexistent"))
        assert "Matched 0 test example(s)" in text
        assert "query='nonexistent'" in text

    def test_format_populated_report(self) -> None:
        rec = CrossModelPrediction(
            example_index=7,
            text="sample query",
            true_label_id=42,
            true_label_name="oos",
            predictions=(
                ModelPrediction(
                    model_id=ModelID.MLP,
                    run_id="run_01_seed_42",
                    predicted_label_id=42,
                    predicted_label_name="oos",
                    max_confidence=0.91,
                    is_correct=True,
                ),
            ),
        )
        rendered = format_prediction_report([rec], total_matches=1, criteria=PredictionFilter())
        assert "[0007] true=oos" in rendered
        assert "[OK ] TF-IDF + MLP -> oos" in rendered


class TestInspectPredictionsCLI:
    def test_real_committed_predictions_stream_and_format(self, capsys: pytest.CaptureFixture[str]) -> None:
        inspect_predictions.main(["--intent", "oos", "--outcome", "disagreed", "--limit", "2"])
        output = capsys.readouterr().out
        assert "Matched " in output
        assert "showing 2." in output
        assert "TF-IDF + MLP" in output
        assert "Text CNN" in output
        assert "BiLSTM" in output

    @pytest.mark.parametrize("bad_limit", ["0", "-3", "abc"])
    def test_cli_rejects_non_positive_limit(self, bad_limit: str) -> None:
        with pytest.raises(SystemExit) as exc_info:
            inspect_predictions._parse_args(["--limit", bad_limit])
        assert exc_info.value.code == 2

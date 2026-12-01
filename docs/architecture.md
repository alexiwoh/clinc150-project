# System Architecture

This repository implements an artifact-driven evaluation and error-analysis pipeline comparing three lightweight intent-classification architectures (**TF-IDF + MLP**, **Text CNN**, and **BiLSTM**) on the official 151-class CLINC150 `plus` benchmark.

## Pipeline Stages

All stages read and write explicit, schema-versioned artifacts on disk so downstream analysis, plotting, and report assembly can rerun deterministically without model checkpoints.

1. **Dataset summary (`scripts/explore_dataset.py`)**: Loads the pinned Hugging Face `clinc/clinc_oos` (`plus`) revision, verifies split sizes and class counts, detects exact normalized cross-split text overlaps, and writes `data/artifacts/dataset_summary.json`.
2. **Train-only preprocessing (`scripts/run_preprocessing.py`)**: Fits the whitespace token vocabulary (`vocab.json`, size 6,161) and the `(1, 2)`-gram TF-IDF vectorizer (`tfidf_vectorizer.pkl`, 10,000 features) strictly on the training split, encodes splits, and records OOV and truncation rates in `data/artifacts/preprocessing_summary.json`.
3. **Repeated seeded training and evaluation (`scripts/run_repeated_evaluation.py`)**: Loads each model's `outputs/<model>/frozen_final_config.json`, trains independent runs across seeds `42`, `1337`, and `2024` (`training_seed = seed`, `dataloader_seed = seed + 1`), selects the best checkpoint by validation macro F1 (tie-breaking on validation loss, then earliest epoch), evaluates on the held-out test split, and writes per-run metrics, predictions, softmax probabilities (`confidences.npz`), `run_metadata.json`, and `outputs/<model>/aggregate/run_ledger.json`.
4. **Experiment tracking and parity audit (`scripts/run_experiment_tracking.py`)**: Validates per-run schemas and cross-references, resolves the validation-selected representative run per model (`representative_run.json`), builds cross-model aggregate tables (`outputs/shared/model_comparison_aggregate.{json,csv}`, `oos_summary_table.{json,csv}`, `efficiency_summary_table.{json,csv}`), and runs parity checks.
5. **Metadata-driven figures (`scripts/run_report_figures.py`)**: Reads ledger-resolved artifacts to render aggregate cross-model charts and representative-run diagnostics, recording figure provenance and scope metadata in `outputs/shared/figure_manifest.json`.
6. **Post-hoc error and probability analysis (`scripts/run_error_analysis.py`)**: Consumes representative-run `confidences.npz` and `final_predictions.csv` to compute expected calibration error (ECE), OOS one-vs-rest ROC/PR curves, heuristic error taxonomy counts, length slices, cross-model error overlap, and curated failure examples under `outputs/shared/analysis/`.
7. **Report assembly and validation (`scripts/run_report_generation.py`)**: Generates structured section files and JSON claim metadata under `outputs/shared/report/`, composes `outputs/shared/report/report.md`, and runs `validate_report_outputs()` (`[R1]`–`[R16]`) to enforce upstream numeric parity, manifest completeness, and zero drift.

## Key Design Contracts

### Ledger-Governed Run Membership

Downstream stages never discover runs by globbing directories. `src/run_ledger.py` loads `outputs/<model>/aggregate/run_ledger.json`, verifies run counts, seed ordering, completion status, and repository-relative metadata paths, and exposes only validated `completed_run_dirs`. Unlisted or historical directories cannot silently enter aggregate tables or figures.

### Provenance Identity Without Coupling Offline Regeneration

When training executes, `src/provenance.py` records SHA-256 digests of the raw split texts and labels, fitted preprocessing artifacts, encoded model input tensors/CSR matrices, runtime source files, Git commit state, effective hyperparameters, and host hardware inside each run's `run_metadata.json`.

During tracking, figure generation, and analysis, `validate_generation_identity()` verifies that all runs in the active generation share identical dataset, source, and shared-preprocessing digests. Because validation checks internal consistency across the recorded run generation rather than re-hashing current `src/` files on disk, visualization, analysis, and report code can evolve and regenerate cleanly from committed evaluation outputs without retraining.

### Aggregate vs. Representative Scope Separation

Every table, figure, and structured report claim carries an explicit `data_scope`:

- **`aggregate`**: Mean and population standard deviation across all three seeded runs (`42`, `1337`, `2024`), used for headline test accuracy, macro F1, argmax OOS precision/recall/F1, training time, and batched inference throughput.
- **`representative`**: Single validation-selected run per model (highest `val_macro_f1` without consulting test metrics), used for confusion matrices, per-class breakdowns, calibration curves (ECE/MCE), probability-ranking OOS diagnostics (AUROC/AUPR), and qualitative error curation.

`src/report/validation.py` (`[R10]`) rejects any table whose declared `data_scope` disagrees with its upstream artifact source.

## Package Layout

- `src/config.py`, `src/constants.py`, `src/enums.py`, `src/training_contracts.py`: Typed configurations, paths, model identifiers, and hyperparameter validation contracts.
- `src/dataset.py`, `src/preprocessing.py`: Pinned Hugging Face dataset loading, text normalization, vocabulary construction, sequence encoding, and TF-IDF fitting.
- `src/models/`: PyTorch `MLPClassifier`, Kim-style `TextCNN`, and `BiLSTMClassifier`.
- `src/trainers/`, `src/train.py`, `src/evaluate.py`, `src/metrics/`: Training loop with early stopping and mean-reduced cross-entropy, batched evaluation, and macro/OOS classification metrics.
- `src/repeated_evaluation.py`, `src/run_ledger.py`, `src/provenance.py`, `src/experiment_tracking.py`: Multi-seed orchestration, ledger resolution, content hashing, and cross-model aggregation.
- `src/visualizers/`, `src/report_figure_generation.py`: Matplotlib plotting primitives and manifest-tracked figure orchestration.
- `src/analysis/`: Calibration, OOS threshold curves, heuristic error taxonomy, confidence/length slicing, cross-model error overlap, and deterministic example curation.
- `src/predict.py`, `scripts/inspect_predictions.py`: Ledger-verified streaming and side-by-side CLI inspection of committed representative-run test predictions.
- `src/report/`: Section generators, Markdown table formatters, report assembler, preflight checks, and `[R1]`–`[R16]` output validators.

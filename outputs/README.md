# Experiment artifacts

Current final results use `mlp/`, `text_cnn/`, and `bilstm/`: each model has frozen settings, current run ledgers, per-run predictions, aggregate metrics, and representative diagnostics. `shared/` contains the cross-model summaries, figure manifest, analysis, and [full report](shared/report/full_report_draft.md).

Per-run metadata identifies the current training log and checkpoint. Older unreferenced logs may remain in those run directories as preserved historical evidence.

`reports/` retains the original single-run hyperparameter tuning CSVs (`*_tuning_results.csv`) so explicit `--tuning-source legacy` frozen-config extraction remains reproducible without cluttering the repository with superseded single-run probability arrays, logs, and figures.

Model checkpoints are intentionally ignored and require training. Use the current ledgers (`<model>/aggregate/run_ledger.json`) to determine active run membership; directories alone do not establish it.

# Legacy hyperparameter tuning tables

This directory retains the original hyperparameter search tables (`mlp_tuning_results.csv`, `text_cnn_tuning_results.csv`, and `bilstm_tuning_results.csv`) as inputs for explicit `--tuning-source legacy` frozen-config extraction. Choosing that source preserves both these legacy tables and the canonical copies under `outputs/<model>/tuning/tuning_results.csv`.

Superseded single-run evaluation dumps and probability arrays were removed to keep the repository focused on the canonical three-seed evaluation. Quote final repeated-run comparisons from [the current shared summaries](../shared/model_comparison_aggregate.json) and [full report](../shared/report/full_report_draft.md).

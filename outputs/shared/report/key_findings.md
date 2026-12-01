## Key Findings

Means and population standard deviations describe the recorded runs. They are descriptive dispersion measures, not confidence intervals or significance tests.

Calibration, OOS-probability ranking and qualitative findings use one validation-selected representative run per model. Differences in preprocessing and search budgets prevent an architecture-only causal interpretation.

1. **Overall Classification**: TF-IDF + MLP achieved the highest aggregate test macro F1 at 0.8716 +/- 0.0029 across the seeded runs. (source: `outputs/shared/model_comparison_aggregate.json`)
Related figure: `outputs/shared/figures/model_comparison_test_macro_f1.png`

2. **Probability Calibration**: Lowest representative-run ECE was recorded by Text CNN (0.0390), compared with BiLSTM at the highest ECE (0.1232). (source: `outputs/shared/analysis/calibration_summary.json`)
Related figure: `outputs/shared/analysis/calibration_comparison.png`

3. **OOS Detection**: Text CNN achieved the highest representative-run OOS-probability AUROC (0.9491) and AUPR (0.8273). (source: `outputs/shared/analysis/oos_threshold_comparison.json`)
Related figures: `outputs/shared/analysis/oos_roc_comparison.png`, `outputs/shared/analysis/oos_pr_comparison.png`

4. **Dominant Error Pattern**: Representative-run dominant heuristic error category by model: TF-IDF + MLP (`oos_as_inscope`), Text CNN (`oos_as_inscope`), BiLSTM (`oos_as_inscope`). (source: `outputs/shared/analysis/error_taxonomy_summary.json`)
Related figures: `outputs/mlp/figures/representative_top_confused_pairs.png`, `outputs/text_cnn/figures/representative_top_confused_pairs.png`, `outputs/bilstm/figures/representative_top_confused_pairs.png`, `outputs/shared/analysis/error_taxonomy_comparison.png`

5. **Cross-Model Error Overlap**: All three models misclassified the same 600 test examples (0.1091), whereas 489 errors (0.0889) were unique to a single model (wrong-class agreement on shared errors: 0.3633). (source: `outputs/shared/analysis/cross_model_error_comparison.json`)
Related figure: `outputs/shared/analysis/cross_model_error_overlap.png`

6. **Query-Length Sensitivity**: Representative-run accuracy on short queries (at most 5 tokens): TF-IDF + MLP 0.8291, Text CNN 0.8641, BiLSTM 0.8019. (source: `outputs/shared/analysis/error_analysis_summary.json`)
Related figure: `outputs/shared/analysis/length_slice_comparison.png`

7. **Compute and Parameter Efficiency**: Parameter counts span TF-IDF + MLP (5,197,975), Text CNN (1,930,167), BiLSTM (4,284,311); mean batched evaluation throughput reached TF-IDF + MLP (18,069 ex/s), Text CNN (28,456 ex/s), BiLSTM (7,910 ex/s). (source: `outputs/shared/efficiency_summary_table.json`)
Related figure: `outputs/shared/figures/model_efficiency_comparison.png`

8. **Methodological Takeaway**: Inspect representative OOS false accepts and same-domain confusions as heuristic error groups. Preserve official benchmark labels and splits. Select any proposed calibration or rejection threshold on validation data before final test evaluation. (source: `outputs/shared/analysis/error_analysis_summary.json`)
Related figures: `outputs/mlp/figures/representative_top_confused_pairs.png`, `outputs/text_cnn/figures/representative_top_confused_pairs.png`, `outputs/bilstm/figures/representative_top_confused_pairs.png`, `outputs/shared/analysis/oos_error_comparison.png`

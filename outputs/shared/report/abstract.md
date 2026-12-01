## Abstract

This study compares three lightweight text-classification pipelines for intent classification and supervised out-of-scope (OOS) detection on the CLINC150 benchmark. It evaluates a sparse bag-of-ngrams baseline (TF-IDF + MLP), a sentence-level convolutional network (Text CNN), and a bidirectional recurrent network (BiLSTM). OOS is a supervised 151st class with labeled training examples. These results describe this explicit-class setting and do not establish general open-set detection.

Across 3 independently seeded runs with frozen validation-selected hyperparameters, TF-IDF + MLP achieved both the highest aggregate test macro F1 (0.8716 +/- 0.0029) and the highest aggregate argmax OOS F1 (0.6103 +/- 0.0352). Means and population standard deviations describe the recorded runs. They are descriptive dispersion measures, not confidence intervals or significance tests.

Post-hoc error and probability diagnostics isolate where the three pipelines diverge beyond argmax accuracy. Inspect representative OOS false accepts and same-domain confusions as heuristic error groups. Preserve official benchmark labels and splits. Select any proposed calibration or rejection threshold on validation data before final test evaluation.

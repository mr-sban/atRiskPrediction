## Day-28 at-risk prediction results

The project predicts end-of-presentation failure or withdrawal from information available on or before day 28. Students who had already unregistered by day 28 are excluded from the primary prediction cohort; later withdrawals and final fails are positive, while Pass and Distinction are negative. Features include demographics, day-28 VLE activity, a click-based forum proxy, and early assessment submissions and scores. Feature choices and their limitations are described in [`feature_tradeoffs.md`](feature_tradeoffs.md).

VLE activity and assessment submissions are truncated before feature construction. Imputation, scaling, categorical encoding, and SMOTE are fitted within each training fold; test folds retain their original class balance. The evaluation compares random forest, XGBoost, logistic regression, linear SVM, and Gaussian naive Bayes using stratified 10-fold cross-validation repeated for 25 shuffles. Each table entry below is the mean across 25 trial means, followed by the sample standard deviation across those trials. 

**Results provenance:** the committed metric files were generated before the daily click aggregation correction in `src/features.py`. The raw OULAD CSVs are not included in this repository, so these results could not be rerun against the corrected feature implementation here. Treat the tables below as the recorded baseline from the earlier implementation, not as verified performance for the current code. Re-run the experiment after restoring the data before final submission.

---

| Model | Precision (mean ± SD) | Recall (mean ± SD) | F1 (mean ± SD) | ROC-AUC (mean ± SD) |
|---|---:|---:|---:|---:|
| Logistic regression | 0.6241 ± 0.0007 | 0.6848 ± 0.0010 | 0.6530 ± 0.0007 | 0.7448 ± 0.0003 |
| Naive Bayes | 0.5073 ± 0.0004 | 0.8466 ± 0.0008 | 0.6344 ± 0.0004 | 0.6849 ± 0.0003 |
| Random forest | 0.6874 ± 0.0017 | 0.6254 ± 0.0013 | 0.6549 ± 0.0012 | 0.7723 ± 0.0006 |
| SVM | 0.6238 ± 0.0008 | 0.6851 ± 0.0008 | 0.6530 ± 0.0007 | 0.7444 ± 0.0002 |
| XGBoost | 0.6889 ± 0.0012 | 0.6321 ± 0.0013 | 0.6592 ± 0.0010 | 0.7783 ± 0.0004 |

### Results and interpretation

At the default decision threshold, XGBoost has the highest F1 and ROC-AUC, while random forest has the highest precision. Naive Bayes has the highest recall but substantially lower precision: it identifies more at-risk students at the cost of more false alarms. This is a plausible tradeoff for an imbalanced early-warning task after SMOTE, where identifying students who may need support is important but follow-up capacity is finite. Similar logistic-regression and linear-SVM scores suggest a comparable ranking signal for these linear decision boundaries on the engineered features. The small standard deviations indicate that the reported row-level metrics were stable across the 25 shuffles; they do not establish that the models will generalize to future cohorts.

---

The repeated-CV results were also used to choose candidates for a separate recall-focused threshold experiment. For each outer training fold, a threshold was selected from inner out-of-fold predictions to target at least 0.90 recall while maximizing precision, then measured on the held-out outer fold. Results below are averages across 15 outer folds (3 folds × 5 trials); the standard deviation is across those 5 trial means.

| Model | Threshold | Precision: default → targeted | Recall: default → targeted | F1: default → targeted | ROC-AUC: default → targeted |
|---|---:|---:|---:|---:|---:|
| Naive Bayes | 0.0018 ± 0.0003 | 0.5072 ± 0.0004 → 0.4849 ± 0.0002 | 0.8452 ± 0.0017 → 0.8998 ± 0.0017 | 0.6339 ± 0.0007 → 0.6302 ± 0.0005 | 0.6846 ± 0.0004 → 0.6846 ± 0.0004 |
| XGBoost | 0.2707 ± 0.0008 | 0.6883 ± 0.0015 → 0.5346 ± 0.0006 | 0.6319 ± 0.0020 → 0.9029 ± 0.0012 | 0.6589 ± 0.0013 → 0.6716 ± 0.0008 | 0.7776 ± 0.0005 → 0.7776 ± 0.0005 |

The targeted XGBoost threshold achieves approximately 0.90 recall and has higher precision and F1 than threshold-adjusted Naive Bayes, but lowers precision relative to its default threshold. ROC-AUC is unchanged because threshold selection changes the positive/negative decision boundary, not the ranking of scores. We therefore select threshold-adjusted XGBoost as the preferred candidate for a recall-oriented early-warning use, contingent on the ability to follow up on additional false-positive alerts.

### Limitations and possible improvements

The threshold experiment uses only five repeats of three-fold outer validation, so it is not directly comparable in precision to the baseline's 25 repeats of 10 folds. Results are not an independent future-cohort estimate. Both experiments split by student-module-presentation row rather than by unique student, so a student present in multiple courses may appear in both training and validation data. Grouped validation would better estimate performance for unseen students. SMOTE is applied after one-hot encoding, which can create fractional categorical indicators; a mixed-data sampler or class-weighted models are alternatives. Finally, demographics were included for predictive signal but subgroup performance and fairness were not evaluated. A future study should add grouped or temporal validation, fairness analysis, threshold validation on a held-out cohort, and a workload measure such as the number of students flagged.

Saved fold-level and per-trial results are in
[`../results/day28_primary/`](../results/day28_primary/); nested threshold
results are in
[`../results/recall_threshold_optimization/`](../results/recall_threshold_optimization/).

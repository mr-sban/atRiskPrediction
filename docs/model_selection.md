### Method and model selection

We used the Open University Learning Analytics Dataset (OULAD) to predict whether a student would fail or withdraw, using information available by day 28 of a course presentation. Students who had already unregistered by day 28 were excluded from the primary prediction cohort because their withdrawal would already be known at prediction time. Students who withdrew after day 28, or ultimately failed, were labeled at-risk; students who passed or received a distinction were labeled not at-risk.

Features represented information available by the cutoff, including early VLE engagement, forum-related clicks, assessment submission activity and scores, and student demographics. VLE activity and assessment submissions were truncated to the cutoff to reduce information leakage. Forum clicks were treated as a proxy for forum engagement, not evidence that a student posted. Preprocessing, including imputation, scaling, and categorical encoding, was fitted within each training fold. SMOTE was also applied only to training data; validation data retained its original class distribution.

We compared random forest, XGBoost, logistic regression, linear SVM, and Gaussian naive Bayes using stratified 10-fold cross-validation repeated across 25 random shuffles. The baseline results were summarized by averaging fold metrics within each trial, then calculating the mean and standard deviation across trials.

---

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic regression | 0.624 | 0.685 | 0.653 | 0.745 |
| Naive Bayes | 0.507 | 0.847 | 0.634 | 0.685 |
| Random forest | 0.687 | 0.625 | 0.655 | 0.772 |
| SVM | 0.624 | 0.685 | 0.653 | 0.744 |
| XGBoost | 0.689 | 0.632 | 0.659 | 0.778 |

At their default decision thresholds, XGBoost achieved the highest F1 and ROC-AUC, while random forest had the highest precision. Naive Bayes had the highest recall, but its lower precision indicates that more of its positive predictions were false alarms. Because this project is intended to identify students who may need support, we prioritized recall: failing to flag an at-risk student may be more consequential than flagging a student who ultimately succeeds.

---

### Recall-focused threshold evaluation and final choice

We then ran a separate nested cross-validation experiment on Naive Bayes and XGBoost. For each outer training set, we selected a decision threshold using out-of-fold predictions, aiming for at least 0.90 recall while maximizing precision among thresholds that met that target. We evaluated that threshold on the corresponding held-out outer fold. This changes the decision threshold, not the models’ learned parameters.

Naive Bayes reached mean recall of 0.900 at a mean threshold of 0.002, with precision of 0.485 and F1 of 0.630. XGBoost reached mean recall of 0.903 at a mean threshold of 0.271, with precision of 0.535 and F1 of 0.672. For both models, ROC-AUC was unchanged by threshold adjustment, as expected: changing the threshold affects which students are classified as at-risk, not the ranking of their risk scores.

**We selected XGBoost with the recall-targeted threshold as the preferred candidate for this early-warning objective.** In this experiment, it achieved approximately the target recall while retaining higher precision and F1 than threshold-adjusted Naive Bayes. This choice accepts more false-positive alerts than XGBoost’s default threshold in exchange for identifying more at-risk students. Whether that tradeoff is appropriate in practice depends on the available capacity to follow up with flagged students.

These results should be treated as an encouraging model-selection result, not a guarantee of performance on future students. The threshold experiment used five repeats of three-fold outer cross-validation, fewer than the baseline’s 25 repeats of 10-fold validation, so the two experiments are not directly matched. The threshold should be validated on a separate cohort before operational use. In addition, the cross-validation splits were stratified by student-course presentation rather than grouped by student, so a student enrolled in multiple presentations could appear in both training and validation folds. Finally, the reported precision and recall do not by themselves tell us how many students would be flagged; that workload depends on cohort size and at-risk prevalence.

---

| Model | Threshold | Precision: default -> targeted | Recall: default -> targeted | F1: default -> targeted | ROC-AUC: default -> targeted |
|---|---:|---:|---:|---:|---:|
| Naive Bayes | 0.002 ± 0.000 | 0.507 ± 0.000 -> 0.485 ± 0.000 | 0.845 ± 0.002 -> 0.900 ± 0.002 | 0.634 ± 0.001 -> 0.630 ± | 0.685 ± 0.000 -> 0.685 ± 0.000 |
| XGBoost | 0.271 ± 0.001 | 0.688 ± 0.002 -> 0.535 ± 0.001 | 0.632 ± 0.002 -> 0.903 ± 0.001 | 0.659 ± 0.001 -> 0.672 ± 0.001 | 0.778 ± 0.001 -> 0.778 ± 0.001 |

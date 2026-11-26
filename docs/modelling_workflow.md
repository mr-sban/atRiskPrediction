# Modeling and evaluation workflow
## Cohorts
The primary cohort contains students who were still registered after day 28.
Students with `date_unregistration <= 28` are excluded because their
withdrawal is already known at prediction time. Later withdrawals and final
fails are positive (`at_risk = 1`); Pass and Distinction are negative.
`--sensitivity` repeats the experiment on the unfiltered feature matrix so the
effect of including known early withdrawals can be compared.
## Preprocessing and models
The identifier columns and `final_result` are excluded from predictors.
Numeric features receive median imputation, missing-value indicators, and
standardization. Categorical features receive most-frequent imputation and
one-hot encoding. These transformations and SMOTE are in an
imbalanced-learn pipeline, so each fold fits them using its training portion
only. Validation folds are neither resampled nor used to fit preprocessing.
SMOTE runs after one-hot encoding, so interpolated synthetic examples can
have fractional values in one-hot columns. This is a practical baseline for
the course comparison, but should be discussed as a limitation; a
mixed-feature sampler such as SMOTENC is a possible follow-up.
The workflow compares random forest, XGBoost, logistic regression, linear
SVM, and Gaussian naive Bayes. The linear SVM uses decision scores for
ROC-AUC because it does not produce probabilities by default. Other
classifiers use their positive-class probability scores.
## Cross-validation and reported metrics
`RepeatedStratifiedKFold` uses the same 10 folds for every model in each of
25 shuffled trials. Precision, recall, F1, and ROC-AUC are calculated for
each validation fold. The 10 fold values are averaged within each trial;
the summary reports the mean and sample standard deviation across the 25
trial means. Fold-level and trial-level results are also saved for inspection.
The folds are stratified by student-module-presentation row, not grouped by
student. A student appearing in multiple presentations can therefore occur
in both training and validation data. Interpret the results as an estimate
for this row-level split; student-grouped validation would be a useful
sensitivity analysis if time permits.
## Running and outputs
Run `python -m src.modeling` from the repository root for the full experiment.
Use fewer folds, trials, and models first to verify the local data and pipeline.
The default output is written beneath `results/day28_primary/`; adding
`--sensitivity` also creates `results/all_students_sensitivity/`. Each
directory contains `fold_metrics.csv`, `trial_metrics.csv`, and
`summary_metrics.csv`.

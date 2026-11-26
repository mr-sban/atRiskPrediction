# atRiskPrediction
Project for COSC329 using the OULAD dataset to predict at risk students.

Binary classification of students as "at risk" (fail or withdraw) using only
information available up to day 28 of their module presentation.

## Project layout

- `data/raw/` - the 7 original OULAD CSVs (not committed; download from the OU data repository).
- `data/processed/` - engineered feature matrices.
- `src/` - reusable feature engineering and modelling pipeline.
- `notebooks/` - Jupyter notebooks containing analysis. 
- `docs/` - data dictionary, feature tradeoffs, and modelling workflow notes.

## Cutoff

`CUTOFF_DAY = 28`. See `docs/week9_feature_tradeoffs.md` for reasoning.

## Modeling workflow
Install dependencies and place the seven OULAD CSV files in `data/raw/`.
The default run performs 25 trials of stratified 10-fold cross-validation
for random forest, XGBoost, logistic regression, linear SVM, and Gaussian
naive Bayes:
```bash
python -m src.modeling
```
For a quick pipeline check, run fewer folds and trials with a subset of models:
```bash
python -m src.modeling --folds 3 --trials 1 --models logistic_regression,random_forest
```
Add `--sensitivity` to repeat the run on all students, including those who
withdrew by day 28; this second run can take as long as the primary run.
SMOTE is applied inside each training fold only. Students who withdrew on or
before day 28 are excluded from the prediction cohort; later withdrawals remain
at-risk cases. Results are written to `results/`: fold-level metrics,
per-trial mean metrics, and a summary of the 25 trial means and sample standard
deviations. Each cohort's files are in a separate subdirectory.
See `docs/modeling_workflow.md` for the evaluation and metric-aggregation details.

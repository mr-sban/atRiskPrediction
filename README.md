# atRiskPrediction
COSC329 final project: predict whether an OULAD student is at risk of failing or withdrawing, using only information available by day 28 of a module presentation.

## Project status

The feature pipeline, five required classifiers, repeated cross-validation, SMOTE training-fold resampling, tests, exploratory notebooks, saved model results, and interpretation are implemented. A correction to daily click aggregation was made after the committed results were generated. Because the raw OULAD data is not included, the current results have not been regenerated; rerun the experiment after downloading the data before treating the metrics as results for the current feature implementation.
	

**Bug/test status:** all three unit tests pass, including a smoke evaluation of
all five classifiers. The known results-provenance issue above remains open
until the full experiment is rerun with the corrected features.

Known limitations are documented in the modelling workflow and results
discussion: validation splits are by student-course row rather than by unique
student, SMOTE follows one-hot encoding, demographic subgroup performance has
not been evaluated, and the recall-threshold experiment uses fewer folds and
trials than the primary experiment. No independent future-cohort test set is
available.



## Repository structure
| Path | Purpose |
|---|---|
| `src/cutoff.py` | Day-28 truncation of VLE interactions and assessment submissions |
| `src/data_loader.py` | Load the seven original OULAD CSV tables |
| `src/features.py` | Construct labels, demographics, engagement, forum-proxy, and assessment features |
| `src/modeling.py` | Preprocessing, SMOTE, five classifiers, cross-validation, and result export |
| `tests/` | Unit tests for cohort filtering, daily feature aggregation, and model evaluation |
| `notebooks/` | Ordered exploratory analysis, cutoff checks, and feature engineering |
| `docs/` | Data dictionary, feature tradeoffs, evaluation workflow, and results discussion |
| `results/day28_primary/` | Saved fold, trial, and summary metrics for the primary cohort |
| `results/all_models_run/` | Original full-run snapshot; metrics match `day28_primary/` |
| `results/recall_threshold_optimization/` | Saved nested-CV results for the recall-targeted threshold experiment |
| `data/raw/` | Locally downloaded OULAD CSVs; not committed |
| `data/processed/` | Locally generated feature matrix; not committed |

## Setup and data
1. Download the Open University Learning Analytics Dataset from the
   [official OULAD page](https://analyse.kmi.open.ac.uk/open_dataset).
2. Extract these seven CSV files into `data/raw/`:
   `courses.csv`, `assessments.csv`, `vle.csv`, `studentInfo.csv`,
   `studentRegistration.csv`, `studentAssessment.csv`, and `studentVle.csv`.
3. Create an environment, install dependencies, and activate it:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```
The notebooks and modeling command resolve data from the repository's
`data/raw/` directory. The downloaded data is intentionally excluded from
version control.
## Run and test
Run the full primary experiment from the repository root. It performs
25 independent stratified 10-fold cross-validation trials for random forest,
XGBoost, logistic regression, linear SVM, and Gaussian naive Bayes:

```bash
python -m src.modeling
```
For a quick pipeline check, use fewer folds and trials and select two models:
```bash
python -m src.modeling --folds 3 --trials 1 --models logistic_regression,random_forest
```
Run the unit tests with synthetic test data:
```bash
python -m unittest discover -v
```
The main run writes fold-level metrics, per-trial fold means, and summary
means with sample standard deviations to `results/day28_primary/`. Add
`--sensitivity` to also evaluate all students, including withdrawals known
by day 28. SMOTE is fitted only on each training fold; validation folds are
not resampled. See [`docs/modelling_workflow.md`](docs/modelling_workflow.md)
for cohort and metric details, and
[`docs/model_selection.md`](docs/model_selection.md) for results and
interpretation.

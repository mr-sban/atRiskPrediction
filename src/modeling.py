"""Leakage-safe repeated cross-validation for OULAD at-risk prediction."""
from __future__ import annotations
import argparse
from pathlib import Path
from typing import Sequence
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from tqdm.auto import tqdm
from .data_loader import load_all
from .features import KEY, build_feature_matrix, exclude_withdrawn_by_cutoff
METRICS = ("precision", "recall", "f1", "roc_auc")
MODEL_NAMES = (
    "random_forest",
    "xgboost",
    "logistic_regression",
    "svm",
    "naive_bayes",
)
def _make_classifier(name: str, seed: int):
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        )
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError(
                "XGBoost is required for the xgboost model. "
                "Install project dependencies with `pip install -r requirements.txt`."
            ) from exc
        return XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
        )
    if name == "logistic_regression":
        return LogisticRegression(max_iter=2000, random_state=seed)
    if name == "svm":
        return LinearSVC(max_iter=5000, random_state=seed)
    if name == "naive_bayes":
        return GaussianNB()
    raise ValueError(f"Unknown model {name!r}. Choose from {MODEL_NAMES}.")
def _make_pipeline(
    X: pd.DataFrame,
    name: str,
    seed: int,
    minority_count: int,
) -> Pipeline:
    numeric_columns = [
        column
        for column in X.columns
        if pd.api.types.is_numeric_dtype(X[column].dtype)
        and not pd.api.types.is_bool_dtype(X[column].dtype)
    ]
    categorical_columns = [
        column
        for column in X.columns
        if column not in numeric_columns
    ]
    if not numeric_columns and not categorical_columns:
        raise ValueError("No usable model features remain after excluding identifiers.")
    numeric = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
    )
    categorical = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", numeric, numeric_columns),
            ("categorical", categorical, categorical_columns),
        ],
        remainder="drop",
    )
    sampler = SMOTE(
        random_state=seed,
        k_neighbors=min(5, minority_count - 1),
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("smote", sampler),
            ("classifier", _make_classifier(name, seed)),
        ]
    )
def _positive_class_scores(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    classifier = model.named_steps["classifier"]
    if hasattr(classifier, "predict_proba"):
        classes = list(classifier.classes_)
        return model.predict_proba(X)[:, classes.index(1)]
    return model.decision_function(X)
def evaluate_models(
    feature_matrix: pd.DataFrame,
    models: Sequence[str] = MODEL_NAMES,
    folds: int = 10,
    trials: int = 25,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return fold-level and trial-level metrics for the selected models."""
    if "at_risk" not in feature_matrix:
        raise ValueError("feature_matrix must contain the binary 'at_risk' target.")
    if folds < 2 or trials < 1:
        raise ValueError("folds must be at least 2 and trials must be at least 1.")
    unknown = sorted(set(models).difference(MODEL_NAMES))
    if unknown:
        raise ValueError(f"Unknown models {unknown}. Choose from {MODEL_NAMES}.")
    if not models:
        raise ValueError("Select at least one model.")
    excluded = set(KEY + ["at_risk", "final_result"])
    X = feature_matrix.drop(columns=[c for c in excluded if c in feature_matrix])
    y = feature_matrix["at_risk"].astype(int)
    if X.empty:
        raise ValueError("No predictor columns remain after excluding labels and IDs.")
    if not y.isin([0, 1]).all() or y.nunique() != 2:
        raise ValueError("'at_risk' must contain both binary classes 0 and 1.")
    if int(y.value_counts().min()) < folds:
        raise ValueError(
            f"Each class needs at least {folds} rows for {folds}-fold "
            "stratified cross-validation."
        )
    splitter = RepeatedStratifiedKFold(
        n_splits=folds,
        n_repeats=trials,
        random_state=seed,
    )
    fold_rows: list[dict[str, float | int | str]] = []
    model_runs = (
        (split_number, train_idx, test_idx, model_index, name)
        for split_number, (train_idx, test_idx) in enumerate(splitter.split(X, y))
        for model_index, name in enumerate(models)
    )
    for split_number, train_idx, test_idx, model_index, name in tqdm(
        model_runs,
        total=folds * trials * len(models),
        desc="Model runs",
        unit="model",
    ):
        trial = split_number // folds + 1
        fold = split_number % folds + 1
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        minority_count = int(y_train.value_counts().min())
        if minority_count < 2:
            raise ValueError("SMOTE requires at least two minority samples per training fold.")
        model_seed = seed + split_number * len(models) + model_index
        pipeline = _make_pipeline(X, name, model_seed, minority_count)
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        scores = _positive_class_scores(pipeline, X_test)
        fold_rows.append(
            {
                "trial": trial,
                "fold": fold,
                "model": name,
                "precision": precision_score(
                    y_test, predictions, zero_division=0
                ),
                "recall": recall_score(y_test, predictions, zero_division=0),
                "f1": f1_score(y_test, predictions, zero_division=0),
                "roc_auc": roc_auc_score(y_test, scores),
            }
        )
    fold_metrics = pd.DataFrame(fold_rows)
    trial_metrics = (
        fold_metrics.groupby(["trial", "model"], as_index=False)[list(METRICS)]
        .mean()
    )
    return fold_metrics, trial_metrics
def summarize_trials(trial_metrics: pd.DataFrame) -> pd.DataFrame:
    """Summarize the 25 trial means, reporting sample standard deviations."""
    summary = trial_metrics.groupby("model")[list(METRICS)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()
def build_day28_cohorts() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the primary day-28 cohort and the all-student sensitivity cohort."""
    tables = load_all()
    features = build_feature_matrix(
        student_info=tables["studentInfo"],
        student_vle=tables["studentVle"],
        vle=tables["vle"],
        student_assessment=tables["studentAssessment"],
        assessments=tables["assessments"],
    )
    primary = exclude_withdrawn_by_cutoff(features, tables["studentRegistration"])
    return primary, features
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run repeated, stratified OULAD at-risk model evaluation."
    )
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--trials", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--sensitivity",
        action="store_true",
        help="Also evaluate the all-student cohort, including early withdrawals.",
    )
    parser.add_argument(
        "--models",
        default=",".join(MODEL_NAMES),
        help=f"Comma-separated model names: {', '.join(MODEL_NAMES)}",
    )
    args = parser.parse_args()
    models = tuple(name.strip() for name in args.models.split(",") if name.strip())
    primary, all_students = build_day28_cohorts()
    cohorts = [("day28_primary", primary)]
    if args.sensitivity:
        cohorts.append(("all_students_sensitivity", all_students))
    for cohort_name, cohort in cohorts:
        print(
            f"{cohort_name}: {len(cohort):,} students; "
            f"{int(cohort['at_risk'].sum()):,} at risk; "
            f"{len(cohort) - int(cohort['at_risk'].sum()):,} not at risk."
        )
        fold_metrics, trial_metrics = evaluate_models(
            cohort,
            models=models,
            folds=args.folds,
            trials=args.trials,
            seed=args.seed,
        )
        summary = summarize_trials(trial_metrics)
        output_dir = args.output_dir / cohort_name
        output_dir.mkdir(parents=True, exist_ok=True)
        fold_metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
        trial_metrics.to_csv(output_dir / "trial_metrics.csv", index=False)
        summary.to_csv(output_dir / "summary_metrics.csv", index=False)
        print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
        print(f"Saved results to {output_dir.resolve()}")
if __name__ == "__main__":
    main()

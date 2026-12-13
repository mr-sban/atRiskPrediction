import unittest
import numpy as np
import pandas as pd
from src.features import engagement_features, exclude_withdrawn_by_cutoff
from src.modeling import MODEL_NAMES, evaluate_models, summarize_trials
class EngagementFeatureTests(unittest.TestCase):
    def test_daily_click_features_sum_activity_across_sites(self):
        student_vle = pd.DataFrame(
            {
                "id_student": [1, 1, 1, 1],
                "code_module": ["AAA"] * 4,
                "code_presentation": ["2014J"] * 4,
                "id_site": [10, 11, 10, 11],
                "date": [1, 1, 2, 2],
                "sum_click": [2, 3, 7, 1],
            }
        )
        vle = pd.DataFrame(
            {
                "id_site": [10, 11],
                "activity_type": ["resource", "forumng"],
            }
        )
        features = engagement_features(student_vle, vle)
        self.assertEqual(features.loc[0, "total_clicks"], 13)
        self.assertEqual(features.loc[0, "active_days"], 2)
        self.assertEqual(features.loc[0, "mean_clicks_per_active_day"], 6.5)
        self.assertEqual(features.loc[0, "max_clicks_single_day"], 8)

class CutoffCohortTests(unittest.TestCase):
    def test_excludes_withdrawals_by_cutoff_but_keeps_later_and_unknown(self):
        features = pd.DataFrame(
            {
                "id_student": [1, 2, 3],
                "code_module": ["AAA"] * 3,
                "code_presentation": ["2014J"] * 3,
                "at_risk": [1, 1, 0],
            }
        )
        registration = pd.DataFrame(
            {
                "id_student": [1, 2, 3],
                "code_module": ["AAA"] * 3,
                "code_presentation": ["2014J"] * 3,
                "date_unregistration": [28, 29, np.nan],
            }
        )
        cohort = exclude_withdrawn_by_cutoff(features, registration)
        self.assertEqual(cohort["id_student"].tolist(), [2, 3])
class ModelingTests(unittest.TestCase):
    def test_evaluation_returns_fold_trial_and_summary_metrics(self):
        rng = np.random.default_rng(42)
        target = np.tile([0, 1], 30)
        features = pd.DataFrame(
            {
                "at_risk": target,
                "final_result": np.where(target == 1, "Fail", "Pass"),
                "id_student": np.arange(len(target)),
                "score": rng.normal(target * 1.5, 1.0),
                "region": np.where(target == 1, "north", "south"),
            }
        )
        features.loc[0, "score"] = np.nan
        fold_metrics, trial_metrics = evaluate_models(
            features,
            models=MODEL_NAMES,
            folds=3,
            trials=2,
            seed=7,
        )
        summary = summarize_trials(trial_metrics)
        self.assertEqual(len(fold_metrics), 30)
        self.assertEqual(len(trial_metrics), 10)
        self.assertEqual(set(summary["model"]), set(MODEL_NAMES))
        self.assertTrue(
            {"precision_mean", "recall_mean", "f1_mean", "roc_auc_mean"}.issubset(
                summary.columns
            )
        )
if __name__ == "__main__":
    unittest.main()

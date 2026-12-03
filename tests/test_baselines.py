import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deepsurv_mlp"))


class BaselineTest(unittest.TestCase):
    def test_fixed_split_preserves_existing_assignments_for_a_subset(self):
        from preprocessing import fixed_patient_split

        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "splits.csv"
            manifest.write_text("RID,split\n007,test\n011,train\n012,validation\n014,train\n")
            cohort = pd.DataFrame({"RID": ["007", "012", "011"], "event_24m": [1, 0, 1]})
            train, val, test = fixed_patient_split(cohort, manifest, "RID")
            self.assertEqual(train["RID"].tolist(), ["011"])
            self.assertEqual(val["RID"].tolist(), ["012"])
            self.assertEqual(test["RID"].tolist(), ["007"])

    def test_fixed_split_rejects_unassigned_patients(self):
        from preprocessing import fixed_patient_split

        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "splits.csv"
            manifest.write_text("RID,split\n1,train\n2,validation\n3,test\n")
            with self.assertRaisesRegex(ValueError, "missing from the split"):
                fixed_patient_split(pd.DataFrame({"RID": ["1", "2", "3", "4"]}), manifest, "RID")

    def test_fixed_split_rejects_conflicting_assignments(self):
        from preprocessing import fixed_patient_split

        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "splits.csv"
            manifest.write_text("RID,split\n1,train\n1,test\n2,validation\n3,test\n")
            with self.assertRaisesRegex(ValueError, "unique patient IDs"):
                fixed_patient_split(pd.DataFrame({"RID": ["1", "2", "3"]}), manifest, "RID")

    def test_imputation_and_scaling_are_fitted_on_training_values(self):
        from preprocessing import make_preprocessor

        train = pd.DataFrame({"MMSE": [10.0, 20.0, np.nan]})
        held_out = pd.DataFrame({"MMSE": [np.nan, 30.0]})
        unscaled = make_preprocessor(scale=False).fit(train)
        scaled = make_preprocessor().fit(train)
        np.testing.assert_allclose(unscaled.transform(held_out), [[15.0, 1.0], [30.0, 0.0]])
        np.testing.assert_allclose(scaled.transform(held_out)[:, 0], [0.0, 15 / np.sqrt(50 / 3)])

    def test_validation_threshold_uses_a_finite_observed_probability(self):
        from run_baselines import validation_threshold

        threshold = validation_threshold([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
        self.assertEqual(threshold, 0.8)

    def test_selection_is_independent_of_test_labels(self):
        from run_baselines import evaluate_classifier
        from sklearn.linear_model import LogisticRegression

        X = pd.DataFrame({"AGE": [65, 67, 69, 70, 72, 74, 75, 78]})
        y = pd.Series([0, 0, 1, 0, 0, 1, 1, 1])
        val_x = pd.DataFrame({"AGE": [68, 71, 73, 80]})
        val_y = pd.Series([0, 0, 1, 1])
        test_x = pd.DataFrame({"AGE": [63, 76]})
        kwargs = dict(scale=True, grid={"C": [0.1, 1.0]})
        first = evaluate_classifier(LogisticRegression(), (X, y), (val_x, val_y),
                                    (test_x, pd.Series([0, 1])), **kwargs)
        second = evaluate_classifier(LogisticRegression(), (X, y), (val_x, val_y),
                                     (test_x, pd.Series([1, 0])), **kwargs)
        for field in ("parameters", "threshold", "validation_average_precision"):
            self.assertEqual(first[field], second[field])
        self.assertEqual(first["test_roc_auc"], 1.0)
        self.assertEqual(second["test_roc_auc"], 0.0)

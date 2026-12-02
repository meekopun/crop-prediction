import sys
import unittest
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_field_binary import field_features, predict_fields, select_thresholds


class FieldDecisionTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "pid": ["42000100100", "42000200100"], "NDVI_jul": [0.45, 0.6],
            "crop_label": ["barley", "wheat"], "aafc_code": [133, 146],
        }, index=[4, 2])

    def test_only_optical_or_radar_measurements_enter_model(self):
        X, cols = field_features(self.frame)
        self.assertEqual(cols, ["NDVI_jul"])
        self.assertEqual(X.columns.tolist(), cols)
        with self.assertRaisesRegex(ValueError, "unique"):
            field_features(pd.concat([self.frame, self.frame]))
        with self.assertRaisesRegex(ValueError, "Missing required"):
            field_features(self.frame, ["VH_jul"])

    def test_saved_threshold_decides_requested_crop_even_when_it_is_highest(self):
        X, cols = field_features(self.frame)
        joint = DummyClassifier().fit(X, self.frame.crop_label)
        binary = DummyClassifier().fit(X, self.frame.crop_label == "wheat")
        bundle = {
            "monthly_columns": cols, "ensemble": joint,
            "binary_models": {"wheat": binary, "barley": binary},
            "field_rules": {
                "wheat": {"method": "ensemble", "threshold": 0.6},
                "barley": {"method": "baseline", "threshold": 0.5},
            },
        }
        inputs = self.frame.drop(columns=["crop_label", "aafc_code"])
        all_crops = predict_fields(bundle, inputs)
        self.assertFalse(all_crops[["is_wheat", "is_barley"]].any().any())
        bundle["field_rules"]["wheat"]["threshold"] = 0.5
        wheat = predict_fields(bundle, inputs, "wheat")
        self.assertEqual(wheat.columns.tolist(), ["pid", "score_wheat", "is_wheat"])
        self.assertTrue(wheat.is_wheat.all())
        pd.testing.assert_series_equal(inputs.pid, wheat.pid)
        with self.assertRaisesRegex(ValueError, "Unsupported crop"):
            predict_fields(bundle, inputs, "oats")

    def test_rule_selection_uses_binary_accuracy(self):
        joint = pd.DataFrame({"wheat": [0.42, 0.75, 0.36, 0.34]})
        labels = pd.Series(["wheat", "wheat", "barley", "barley"])
        self.assertEqual(select_thresholds(joint, labels)["wheat"], 0.4)


if __name__ == "__main__":
    unittest.main()

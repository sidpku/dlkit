"""调度器与验证间隔配置、加权 AP 的边界测试。"""

import math
import unittest

import numpy as np

from dlkit.config import FrameworkConfig
from dlkit.metrics.classification import weighted_average_precision


class ConfigValidationTest(unittest.TestCase):
    def test_scheduler_mapping(self):
        self.assertEqual(FrameworkConfig.from_dict({}).optim.scheduler.name, "none")
        for value in ("cosine", None, False, [], {"naem": "step"}, {"name": "typo"}):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "optim.scheduler"):
                FrameworkConfig.from_dict({"optim": {"scheduler": value}})

    def test_scheduler_bounds(self):
        for key, invalid in {
            "min_lr_ratio": [-0.1, 1.1, True, float("nan")],
            "warmup_ratio": [-0.1, 1, "0.1"],
            "step_size": [False, 0, 1.5],
            "gamma": [-1, float("inf"), None],
        }.items():
            for value in invalid:
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    FrameworkConfig.from_dict({"optim": {"scheduler": {key: value}}})
        cfg = FrameworkConfig.from_dict({"optim": {"scheduler": {
            "name": "cosine", "min_lr_ratio": 1, "warmup_ratio": 0,
        }}})
        self.assertEqual(cfg.optim.scheduler.name, "cosine")

    def test_validation_intervals(self):
        for key in ("val_interval_steps", "val_interval_samples", "val_interval_epochs"):
            for value in (False, 0, -1, 1.5, "2"):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    FrameworkConfig.from_dict({"trainer": {key: value}})
            for value in (None, 1):
                cfg = FrameworkConfig.from_dict({"trainer": {key: value}})
                self.assertEqual(getattr(cfg.trainer, key), value)


class AveragePrecisionTest(unittest.TestCase):
    def test_tiny_weights_with_ties(self):
        self.assertEqual(weighted_average_precision([1], [0.9], [1e-13]), 1.0)
        for scale in (1, 1e-15, 1e-300):
            ap = weighted_average_precision(
                [0, 1, 0, 1], [0.9, 0.8, 0.8, 0.1], np.array([0, 1, 2, 1]) * scale
            )
            self.assertAlmostEqual(ap, 0.5 * (1 / 3 + 2 / 4))

    def test_no_positive_weight(self):
        self.assertTrue(math.isnan(weighted_average_precision([0, 1], [0.2, 0.5], [1, 0])))
        self.assertTrue(math.isnan(weighted_average_precision([1], [0.2], [0])))

"""双精度计算、指标及断点回读。"""

import tempfile
import unittest

import torch
from torch import nn

from dlkit.config import FrameworkConfig
from dlkit.core import BaseDataModule, Batch, BinaryClassificationModule, Trainer
from dlkit.metrics.base import EpochMetricEvaluator


class Classifier(BinaryClassificationModule):
    def __init__(self):
        super().__init__(pos_weight=1.000000001)
        self.head = nn.Linear(1, 1)

    def forward(self, inputs):
        return self.head(inputs["x"]).squeeze(-1)


class Data(BaseDataModule):
    def get_dataloader(self, train):
        return [Batch({"x": torch.tensor([[1.], [2.]]), "ids": torch.arange(2),
                       "mask": torch.tensor([True, False])},
                      torch.tensor([0., 1.]), torch.tensor([1., 1. + 1e-10], dtype=torch.float64))]


class PrecisionTest(unittest.TestCase):
    def exercise(self, device):
        with tempfile.TemporaryDirectory() as root:
            cfg = FrameworkConfig.from_dict({
                "experiment": {"output_dir": root},
                "trainer": {"device": device, "precision": "fp64", "max_epochs": 1,
                            "grad_clip_norm": None, "enable_tensorboard": False},
            })
            trainer = Trainer(cfg, verbose=False)
            model, data = Classifier(), Data()
            trainer.fit(model, data)
            self.assertEqual(trainer.global_step, 1)
            self.assertFalse(trainer.scaler.is_enabled())
            self.assertEqual(model.head.weight.dtype, torch.float64)
            batch = data.val_dataloader()[0].to(device, dtype=torch.float64)
            self.assertEqual(batch.inputs["ids"].dtype, torch.long)
            self.assertEqual(batch.inputs["mask"].dtype, torch.bool)
            self.assertEqual(batch.targets.dtype, torch.float64)
            out = model.validation_step(batch)
            self.assertEqual(out["weight_sum"].item(), 2. + 1e-10)
            self.assertEqual(out["loss"].dtype, torch.float64)
            path = next(trainer.run.root.rglob("last.pt"))
            metrics = trainer.validate(Classifier(), data, checkpoint_path=path)
            self.assertAlmostEqual(metrics["val/loss"], out["loss"].item(), places=12)
            preds = trainer.predict(Classifier(), data.val_dataloader(), checkpoint_path=path)["preds"]
            torch.testing.assert_close(preds, out["outputs"].sigmoid().cpu(), rtol=1e-12, atol=1e-14)
            self.assertEqual(trainer.predict(Classifier(), [])["preds"].dtype, torch.float64)

    def test_cpu(self):
        self.exercise("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA")
    def test_cuda(self):
        self.exercise("cuda")

    def test_close_scores_keep_order(self):
        evaluator = EpochMetricEvaluator(["auc"])
        evaluator.update(torch.tensor([0, 1]), torch.tensor([0.5, 0.5 + 1e-10], dtype=torch.float64))
        self.assertEqual(evaluator.compute()["val/auc"], 1.0)

    def test_explicit_mps(self):
        cfg = FrameworkConfig.from_dict({"trainer": {"precision": "fp64", "device": "mps"}})
        with self.assertRaisesRegex(ValueError, "MPS"):
            Trainer(cfg)

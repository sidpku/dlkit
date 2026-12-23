"""训练窗口跳过与非有限梯度保护的 CPU 回归测试。"""

import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from dlkit.callbacks import Callback
from dlkit.config import FrameworkConfig
from dlkit.core import BaseDataModule, Batch, BinaryClassificationModule, Trainer


class WeightedData(BaseDataModule):
    def __init__(self, weights):
        self.weights = weights

    def get_dataloader(self, train):
        if not train:
            return None
        batches = [
            Batch(inputs=torch.ones(1, 1), targets=torch.zeros(1), weights=torch.tensor([w]))
            for w in self.weights
        ]
        return DataLoader(batches, batch_size=None)


class Linear(BinaryClassificationModule):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, 1))

    def forward(self, inputs):
        return inputs @ self.weight


class SkipFirstScaler:
    """模拟首次 step 被 GradScaler 拦截，随后正常更新。"""

    def __init__(self):
        self.value = 2

    def is_enabled(self):
        return True

    def get_scale(self):
        return self.value

    def scale(self, loss):
        return loss * self.value

    def unscale_(self, optimizer):
        for group in optimizer.param_groups:
            for param in group["params"]:
                param.grad.div_(self.value)

    def step(self, optimizer):
        if self.value == 1:
            optimizer.step()

    def update(self):
        self.value = 1


class StepRecorder(Callback):
    def __init__(self, amp):
        self.amp = amp
        self.steps = []

    def on_fit_start(self, trainer, model):
        if self.amp:
            trainer.scaler = torch.amp.GradScaler("cpu", init_scale=8.0)
            model.weight.register_hook(lambda grad: torch.full_like(grad, float("inf")))

    def on_train_step_end(self, trainer, model, logs):
        self.steps.append(trainer.global_step)


class OptimizerUpdatesTest(unittest.TestCase):
    def trainer(self, scheduler="cosine", **options):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = FrameworkConfig.from_dict({
            "experiment": {"output_dir": tmp.name},
            "trainer": {"device": "cpu", "enable_tensorboard": False, "max_epochs": 1, **options},
            "optim": {"name": "adamw", "lr": 0.1, "weight_decay": 0.1,
                      "scheduler": {"name": scheduler, "step_size": 1}},
            "checkpoint": {"enabled": False},
            "early_stopping": {"enabled": False},
        })
        return Trainer(cfg, verbose=False)

    def test_zero_weight_windows_skip_decay_momentum_and_scheduler(self):
        for scheduler in ("cosine", "step"):
            trainer = self.trainer(scheduler)
            trainer.fit(Linear(), WeightedData([0, 0]))
            self.assertEqual(trainer.model.weight.item(), 1)
            self.assertEqual(trainer.global_step, 0)
            self.assertEqual(trainer.optimizer.param_groups[0]["lr"], 0.1)
            self.assertFalse(trainer.optimizer.state)

        baseline = self.trainer("none")
        baseline.fit(Linear(), WeightedData([1]))
        trainer = self.trainer("none", grad_accum_steps=2)
        trainer.fit(Linear(), WeightedData([0, 1, 0]))
        self.assertEqual(trainer.samples_seen, 3)
        self.assertEqual(trainer.global_step, 1)
        torch.testing.assert_close(trainer.model.weight, baseline.model.weight)

    def test_finite_loss_nonfinite_gradient_aborts_before_update(self):
        for limit in (None, 1.0):
            trainer = self.trainer(grad_clip_norm=limit)
            model = Linear()
            model.weight.register_hook(lambda g: torch.full_like(g, float("inf")))
            with self.assertRaisesRegex(FloatingPointError, "非有限梯度.*samples_seen=1"):
                trainer.fit(model, WeightedData([1]))
            self.assertEqual(model.weight.item(), 1)
            self.assertIsNone(model.weight.grad)
            self.assertEqual(trainer.global_step, 0)
            self.assertFalse(trainer.optimizer.state)

    def test_amp_skipped_step_does_not_consume_schedule(self):
        trainer = self.trainer()
        with patch.object(trainer, "_make_grad_scaler", return_value=SkipFirstScaler()):
            trainer.fit(Linear(), WeightedData([1, 1]))
        self.assertEqual(trainer.global_step, 1)
        self.assertEqual(trainer.samples_seen, 2)
        self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], 0.05)

    @unittest.skipUnless(hasattr(getattr(torch, "amp", None), "GradScaler"), "需要 CPU GradScaler")
    def test_amp_overflow_recovers_on_next_window(self):
        trainer = self.trainer()
        model = Linear()
        factors = iter([float("inf"), 1.0])
        model.weight.register_hook(lambda g: g * next(factors))
        scaler = torch.amp.GradScaler("cpu", init_scale=8.0)
        with patch.object(trainer, "_make_grad_scaler", return_value=scaler):
            trainer.fit(model, WeightedData([1, 1]))
        self.assertEqual(scaler.get_scale(), 4.0)
        self.assertEqual(trainer.global_step, 1)
        self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], 0.05)
        self.assertTrue(torch.isfinite(model.weight).all())
        self.assertLess(model.weight.item(), 1)

    def check_skipped_windows(self, amp):
        for scheduler in ("cosine", "step"):
            with self.subTest(scheduler=scheduler):
                trainer = self.trainer(scheduler, grad_accum_steps=2, log_every_n_steps=1)
                recorder = StepRecorder(amp)
                trainer.callbacks.append(recorder)
                trainer.fit(Linear(), WeightedData([1 if amp else 0] * 3))
                self.assertEqual(trainer.samples_seen, 3)
                self.assertEqual(trainer.skipped_steps, 2)
                self.assertEqual(trainer.global_step, 0)
                self.assertEqual(recorder.steps, [])
                self.assertEqual(trainer.optimizer.param_groups[0]["lr"], 0.1)
                self.assertEqual(trainer.model.weight.item(), 1)
                if amp:
                    self.assertEqual(trainer.scaler.get_scale(), 2.0)

    def test_zero_weight_full_and_tail_windows(self):
        self.check_skipped_windows(amp=False)

    @unittest.skipUnless(hasattr(getattr(torch, "amp", None), "GradScaler"), "需要 CPU GradScaler")
    def test_amp_overflow_full_and_tail_windows(self):
        self.check_skipped_windows(amp=True)

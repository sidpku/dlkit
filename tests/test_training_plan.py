"""在仓库根目录执行 python -m unittest discover -s tests。"""

import io
import json
import random
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from dlkit.callbacks import Callback
from dlkit.config import FrameworkConfig
from dlkit.core import BaseDataModule, Batch, BinaryClassificationModule, Trainer


class Stream(IterableDataset):
    def __iter__(self):
        worker = get_worker_info()
        yield from range(worker.id if worker else 0, 10, worker.num_workers if worker else 1)


def collate(items):
    x = torch.tensor(items, dtype=torch.float32)
    return Batch(inputs=x, targets=x % 2)


class Data(BaseDataModule):
    def __init__(self, dataset, workers=0, drop_last=False):
        self.loader = DataLoader(dataset, batch_size=4, collate_fn=collate,
                                 num_workers=workers, drop_last=drop_last)

    def get_dataloader(self, train):
        return self.loader if train else DataLoader(range(4), batch_size=4, collate_fn=collate)


class Model(BinaryClassificationModule):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.1))

    def forward(self, inputs):
        return inputs * self.scale


class StopAt(Callback):
    def __init__(self, step):
        self.step = step

    def on_validation_end(self, trainer, model, metrics):
        if trainer.global_step == self.step:
            trainer.should_stop = True


class FitTrace(Callback):
    def __init__(self):
        self.events = []
        self.lrs = []

    def on_fit_start(self, trainer, model):
        self.events.append("start")

    def on_train_epoch_start(self, trainer, model, epoch):
        self.events.append("epoch")

    def on_train_step_end(self, trainer, model, logs):
        self.events.append(("step", trainer.global_step, trainer.samples_seen))
        self.lrs.append(logs["train/lr"])

    def on_validation_end(self, trainer, model, metrics):
        self.events.append(("val", trainer.global_step))

    def on_train_epoch_end(self, trainer, model, epoch, metrics):
        self.events.append(("end", trainer.epoch_complete))

    def on_fit_end(self, trainer, model):
        self.events.append("done")


class TrainingPlanTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name

    def trainer(self, samples=10, scheduler="cosine", stop=None, **options):
        cfg = FrameworkConfig.from_dict({
            "experiment": {"output_dir": self.root},
            "data": {"train_samples": samples},
            "trainer": {"device": "cpu", "max_epochs": 2, "enable_tensorboard": False,
                        "val_interval_steps": 1, **options},
            "optim": {"scheduler": {"name": scheduler}},
            "early_stopping": {"enabled": False},
        })
        return Trainer(cfg, callbacks=[StopAt(stop)], verbose=False)

    def test_progress_and_periodic_log(self):
        from dlkit.core.progress import SampleProgress
        from dlkit.config import TrainerConfig
        self.assertTrue(TrainerConfig().enable_progress_bar)
        self.assertEqual(TrainerConfig().progress_refresh_seconds, 1.0)
        for value in (0, -1, True, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "progress_refresh_seconds"):
                TrainerConfig(progress_refresh_seconds=value)
        cfg = self.trainer(max_epochs=1, log_every_n_steps=1, grad_accum_steps=2).config
        cfg.experiment.run_id = "progress"
        cfg.data.val_samples = 4
        terminal = io.StringIO()
        terminal.isatty = lambda: True
        bars = []

        def capture(**kwargs):
            bar = SampleProgress(**kwargs)
            bars.append(bar)
            return bar

        with patch("sys.stderr", terminal), patch("sys.stdout", terminal), \
                patch("dlkit.core.trainer.SampleProgress", side_effect=capture):
            trainer = Trainer(cfg)
            trainer.fit(Model(), Data(Stream()))
        self.assertEqual([(b.total, b.n) for b in bars], [(10, 10), (4, 4), (4, 4)])
        self.assertTrue(all(b.disable for b in bars))  # 已关闭
        self.assertIn("Epoch 1/1", terminal.getvalue())
        self.assertIn("Validation", terminal.getvalue())
        log = trainer.run.log_path.read_text()
        for field in ("train/loss", "train/lr", "train/grad_norm", "[Val]"):
            self.assertIn(field, log)
        self.assertNotIn("Epoch 1/1", log)
        self.assertNotIn("\r", log)
        with patch("sys.stderr", io.StringIO()):
            with trainer._progress(Data(Stream()).train_dataloader(), "train") as bar:
                self.assertTrue(bar.disable)
        cfg.trainer.enable_progress_bar = False
        with patch("sys.stderr", terminal):
            with trainer._progress(Data(Stream()).train_dataloader(), "train") as bar:
                self.assertTrue(bar.disable)

    def test_progress_clock_excludes_validation(self):
        from dlkit.core.progress import SampleProgress, sample_total
        loader = Data(Stream()).train_dataloader()
        self.assertIsNone(sample_total(loader, None))
        loader.limit = 2
        self.assertEqual(sample_total(loader, 100), 8)
        with patch("dlkit.core.progress.time") as clock:
            clock.monotonic.return_value = 10
            with SampleProgress(total=100, file=io.StringIO()) as bar:
                clock.monotonic.return_value = 13
                bar.update(30)
                with bar.paused():
                    clock.monotonic.return_value = 113
                    self.assertEqual(bar.format_dict["elapsed"], 3)
                clock.monotonic.return_value = 115
                self.assertEqual(bar.format_dict["elapsed"], 5)

    def test_plans_match_actual_updates(self):
        stream = Data(Stream(), drop_last=True)
        stream.train_samples = 10
        for data, samples, accum, steps in [
            (Data(range(10)), 100, 1, 3),  # 优先使用加载器长度
            (stream, 100, 1, 2),  # 其次使用模块样本数
            (Data(Stream()), 10, 2, 2),  # 配置样本数，累积窗口有尾批
            (Data(Stream(), workers=2), 10, 1, 4),  # 每个 worker 分别产生 4+1
        ]:
            with self.subTest(samples=samples, steps=steps):
                trainer = self.trainer(samples, grad_accum_steps=accum, max_epochs=1)
                trainer.fit(Model(), data)
                self.assertEqual(trainer.steps_per_epoch, steps)
                self.assertEqual(trainer.total_steps, trainer.global_step)
                self.assertEqual(trainer.optimizer.param_groups[0]["lr"], 0)

    def test_missing_and_invalid_counts(self):
        for value in (0, -1, True, 2.5, "10"):
            with self.assertRaisesRegex(ValueError, "train_samples"):
                self.trainer(value)
        for scheduler in ("cosine", "linear_warmup_cosine"):
            with self.assertRaisesRegex(ValueError, "train_samples"):
                self.trainer(None, scheduler).fit(Model(), Data(Stream()))
        for scheduler in ("none", "step"):
            trainer = self.trainer(None, scheduler)
            trainer.fit(Model(), Data(Stream()))
            self.assertIsNone(trainer.total_steps)
            self.assertEqual(trainer.global_step, 6)

    def test_resume_only_from_completed_epoch(self):
        data = Data(range(10))
        first = self.trainer(stop=1)
        first.fit(Model(), data)
        self.assertFalse(first.checkpoint_cb.last_path.exists())
        best = str(first.checkpoint_cb.best_path)
        first.validate(Model(), data, checkpoint_path=best)
        with self.assertRaisesRegex(ValueError, "完整 Epoch"):
            self.trainer(resume_from=best).fit(Model(), data)

        interrupted = self.trainer(stop=4)
        interrupted.fit(Model(), data)
        self.assertEqual(interrupted.samples_seen, 14)
        resumed = self.trainer(resume_from=str(interrupted.checkpoint_cb.last_path))
        resumed.fit(Model(), data)
        baseline = self.trainer()
        baseline.fit(Model(), data)
        self.assertEqual(resumed.samples_seen, 20)
        self.assertEqual(resumed.total_steps, 6)
        self.assertEqual(resumed.global_step, 6)
        torch.testing.assert_close(resumed.model.scale, baseline.model.scale, rtol=0, atol=0)

    def test_tail_triggers_one_validation_and_resets_intervals(self):
        for steps, samples, epochs in ((2, None, None), (None, 10, None), (2, 10, 1)):
            with self.subTest(steps=steps, samples=samples, epochs=epochs):
                trainer = self.trainer(grad_accum_steps=2, val_interval_steps=steps,
                                       val_interval_samples=samples, val_interval_epochs=epochs)
                trainer.config.data.train_eval_samples = 5
                trainer.fit(Model(), Data(range(10)))
                rows = trainer.run.metrics_jsonl_path.read_text(encoding="utf-8").splitlines()
                validations = [r for r in map(json.loads, rows) if r["event"] == "val"]
                self.assertEqual([(r["step"], r["samples_seen"]) for r in validations],
                                 [(2, 10), (4, 20)])
                self.assertEqual([r["train_eval/samples"] for r in validations], [5, 5])
                self.assertEqual([r["val/samples"] for r in validations], [4, 4])
                self.assertTrue(trainer.checkpoint_cb.best_path.exists())

    def test_fixed_train_eval_preserves_training_and_validation(self):
        class TraceModel(Model):
            def __init__(self):
                super().__init__()
                self.evaluated = []

            def forward(self, inputs):
                if self.training:
                    inputs = torch.nn.functional.dropout(inputs, p=0.4)
                else:
                    assert not torch.is_grad_enabled()
                    self.evaluated.extend(inputs.tolist())
                return super().forward(inputs)

        enabled = self.trainer(val_interval_steps=2)
        disabled = self.trainer(val_interval_steps=2, train_eval_enabled=False)
        results = []
        for trainer in (enabled, disabled):
            torch.manual_seed(33)
            data = Data(range(12))
            data.loader = DataLoader(range(12), batch_size=4, shuffle=True, collate_fn=collate)
            trainer.config.data.train_eval_samples = 7
            with patch.object(data, "train_eval_dataloader", wraps=data.train_eval_dataloader) as build:
                metrics = trainer.fit(TraceModel(), data)
                self.assertEqual(build.call_count, int(trainer is enabled))
            self.assertTrue(all(k.startswith("val/") for k in metrics))
            self.assertEqual((trainer.global_step, trainer.samples_seen), (6, 24))
            results.append((trainer.model.scale.item(), metrics["val/loss"], torch.get_rng_state()))
        expected = random.Random(enabled.config.experiment.seed).sample(range(12), 7)
        self.assertEqual(enabled.model.evaluated, (expected + list(range(4))) * 4)
        self.assertEqual(disabled.model.evaluated, list(range(4)) * 4)
        self.assertEqual(results[0][:2], results[1][:2])
        self.assertTrue(torch.equal(results[0][2], results[1][2]))
        self.assertFalse(disabled.last_train_eval_metrics)
        self.assertEqual(enabled.checkpoint_cb.best_score, disabled.checkpoint_cb.best_score)

    def test_train_eval_never_falls_back_to_full_training_set(self):
        cfg = FrameworkConfig()
        self.assertTrue(cfg.trainer.train_eval_enabled)
        self.assertEqual(cfg.data.train_eval_samples, 50_000)
        for n in (8, 9, 10):
            trainer = self.trainer(max_epochs=1, val_interval_steps=None)
            trainer.config.data.train_eval_samples = 9
            trainer.fit(Model(), Data(range(n)))
            self.assertEqual(bool(trainer.last_train_eval_metrics), n > 9)
        for section, key, value in [("data", "train_eval_samples", 0), ("data", "train_eval_samples", True),
                                    ("trainer", "train_eval_enabled", 1)]:
            with self.assertRaisesRegex(ValueError, key):
                FrameworkConfig.from_dict({section: {key: value}})

    def test_invalid_custom_train_eval_size(self):
        for n in (4, 6):
            trainer = self.trainer(max_epochs=1)
            trainer.config.data.train_eval_samples = 5
            data = Data(range(12))
            data.train_eval_dataloader = lambda *args, **kwargs: Data(range(n)).train_dataloader()
            with self.assertRaisesRegex(ValueError, "train_eval"):
                trainer.fit(Model(), data)

    def test_train_eval_does_not_advance_early_stopping(self):
        cfg = self.trainer(max_epochs=5, val_interval_steps=None).config
        cfg.data.train_eval_samples = 7
        cfg.early_stopping.enabled = True
        cfg.early_stopping.patience = 1
        trainer = Trainer(cfg, verbose=False)
        trainer.fit(Model(), Data(range(12)))
        # 验证集排序保持不变，首次验证选模，第二次触发早停。
        self.assertEqual(trainer.current_epoch, 1)
        self.assertEqual(trainer.early_stopping_cb.bad_count, 1)
        self.assertEqual(trainer.checkpoint_cb.best_score, trainer.last_val_metrics["val/auc"])
        self.assertNotEqual(trainer.last_train_eval_metrics["train_eval/auc"], trainer.last_val_metrics["val/auc"])
        self.assertIsNone(trainer._train_eval_loader)

    def test_validation_interval_carries_across_resume(self):
        options = dict(grad_accum_steps=2, val_interval_steps=3, val_interval_epochs=None)
        first = self.trainer(max_epochs=1, **options)
        first.fit(Model(), Data(range(10)))
        resumed = self.trainer(resume_from=str(first.checkpoint_cb.last_path), **options)
        resumed.fit(Model(), Data(range(10)))
        rows = resumed.run.metrics_jsonl_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual([r["step"] for r in map(json.loads, rows) if r["event"] == "val"], [3])

    def test_prepared_epoch_matches_fit(self):
        options = dict(max_epochs=1, grad_accum_steps=2, val_interval_steps=3,
                       val_interval_epochs=1, log_every_n_steps=1)
        baseline = self.trainer(**options)
        trace = FitTrace()
        baseline.callbacks.append(trace)
        metrics = baseline.fit(Model(), Data(range(18)))
        self.assertEqual(trace.events, [
            "start", "epoch", ("step", 1, 8), ("step", 2, 16), ("step", 3, 18),
            ("val", 3), ("end", True), "done",
        ])
        for actual, expected in zip(trace.lrs, [0.000225, 0.000075, 0.0], strict=True):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(metrics["val/loss"], 0.672600865, places=6)
        self.assertAlmostEqual(baseline.model.scale.item(), 0.099440329, places=6)

        trainer = self.trainer(**options)
        train, val = trainer.prepare_data(Data(range(18)))
        trainer.prepare_model(Model())
        trainer.fit_epoch(0, train, val)
        self.assertEqual(trainer.global_step, 3)
        self.assertEqual(trainer.last_val_metrics["val/loss"], metrics["val/loss"])
        torch.testing.assert_close(trainer.model.scale, baseline.model.scale, rtol=0, atol=0)
        self.assertEqual(trainer.scheduler.state_dict(), baseline.scheduler.state_dict())

    def test_empty_epoch_and_short_final_batch_in_full_window(self):
        for size, events in [(0, []), (6, [("step", 1, 6), ("val", 1)])]:
            with self.subTest(size=size):
                trainer = self.trainer(scheduler="step", max_epochs=1, grad_accum_steps=2,
                                       log_every_n_steps=1, val_interval_epochs=None)
                trace = FitTrace()
                trainer.callbacks.append(trace)
                trainer.fit(Model(), Data(range(size)))
                self.assertEqual(trace.events, ["start", "epoch", *events, ("end", True), "done"])
                self.assertEqual(trainer.skipped_steps, 0)

    def test_resume_uses_next_dataset_epoch(self):
        class EpochData(Stream):
            def set_epoch(self, epoch):
                self.epoch = epoch

            def __iter__(self):
                yield from range(4 + self.epoch)

        first = self.trainer(max_epochs=1, scheduler="none")
        first.fit(Model(), Data(EpochData()))
        resumed = self.trainer(scheduler="none", resume_from=str(first.checkpoint_cb.last_path))
        resumed.fit(Model(), Data(EpochData()))
        self.assertEqual(resumed.samples_seen, 9)
        self.assertEqual(resumed.global_step, 3)

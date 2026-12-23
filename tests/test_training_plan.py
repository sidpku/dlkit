"""在 code 目录执行 python -m unittest discover -s dlkit/tests。"""

import json
import tempfile
import unittest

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
                trainer.fit(Model(), Data(range(10)))
                rows = trainer.run.metrics_jsonl_path.read_text(encoding="utf-8").splitlines()
                validations = [r for r in map(json.loads, rows) if r["event"] == "val"]
                self.assertEqual([(r["step"], r["samples_seen"]) for r in validations],
                                 [(2, 10), (4, 20)])
                self.assertTrue(trainer.checkpoint_cb.best_path.exists())

    def test_validation_interval_carries_across_resume(self):
        options = dict(grad_accum_steps=2, val_interval_steps=3, val_interval_epochs=None)
        first = self.trainer(max_epochs=1, **options)
        first.fit(Model(), Data(range(10)))
        resumed = self.trainer(resume_from=str(first.checkpoint_cb.last_path), **options)
        resumed.fit(Model(), Data(range(10)))
        rows = resumed.run.metrics_jsonl_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual([r["step"] for r in map(json.loads, rows) if r["event"] == "val"], [3])

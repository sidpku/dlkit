"""自定义 Batch 的 DataLoader 锁页协议。"""

import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from dlkit.core import Batch


class BatchPinMemoryTest(unittest.TestCase):
    def test_pin_fields_without_touching_metadata(self):
        x = torch.ones(2, 3)
        meta = [{"id": 1}, {"id": 2}]
        batch = Batch({"x": x, "mask": x.bool()}, torch.ones(2), torch.ones(2), meta)
        with patch.object(torch.Tensor, "pin_memory", lambda t: t.clone()):
            pinned = batch.pin_memory()
            predict = Batch(x).pin_memory()
        self.assertIs(pinned.meta, meta)
        for src, dst in [(x, predict.inputs), (x, pinned.inputs["x"]),
                         (batch.inputs["mask"], pinned.inputs["mask"]),
                         (batch.targets, pinned.targets), (batch.weights, pinned.weights)]:
            self.assertIsNot(src, dst)
            torch.testing.assert_close(src, dst)
        self.assertIsNone(predict.targets)
        self.assertIsNone(predict.weights)

    @unittest.skipUnless(torch.cuda.is_available(), "实际锁页需要 CUDA")
    def test_loader_pins_real_tensors(self):
        batch = Batch({"x": torch.zeros(2, 3)}, torch.zeros(2), torch.ones(2))
        pinned = next(iter(DataLoader([batch], batch_size=None, pin_memory=True)))
        for tensor in (pinned.inputs["x"], pinned.targets, pinned.weights):
            self.assertTrue(tensor.is_pinned())

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from dlkit.demo.sequence_binary.collate import collate_sequences
from dlkit.demo.sequence_binary.dataset import SequenceStream
from dlkit.demo.sequence_binary.model import MeanClassifier
from dlkit.demo.sequence_binary.train import main


class SequenceDemoTests(unittest.TestCase):
    def test_padding_and_empty_history(self):
        empty = dict(values=[], label=0, weight=0.5)
        batch = collate_sequences([empty, dict(values=[0, 1], label=1, weight=1.5)])
        self.assertEqual(batch.inputs["mask"].tolist(), [[False, False], [True, True]])
        self.assertEqual(batch.targets.tolist(), [0, 1])
        self.assertEqual(batch.weights.tolist(), [0.5, 1.5])
        model = MeanClassifier(hidden_dim=4)
        logits = model(batch.inputs)
        self.assertEqual(logits.shape, (2,))
        batch.inputs["values"][0] = 100
        torch.testing.assert_close(model(batch.inputs), logits)
        single = model(collate_sequences([empty]).inputs)
        torch.testing.assert_close(single, logits[:1])

    def test_bad_records(self):
        for changes in (dict(values=[float("nan")]), dict(label=2), dict(weight=-1)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                collate_sequences([dict(values=[], label=0, weight=1) | changes])

    def test_epoch_changes_order_only(self):
        stream = SequenceStream(16, seed=42, train=True)
        first = list(stream)
        stream.set_epoch(1)
        second = list(stream)
        self.assertNotEqual(first, second)
        self.assertCountEqual(first, second)
        self.assertEqual(second, list(stream))

    def test_train_from_yaml(self):
        config = Path(__file__).resolve().parents[1] / "demo/sequence_binary/configs/base.yaml"
        with TemporaryDirectory() as output:
            main(["--config", str(config), "--override", f"experiment.output_dir={output}"])
            checkpoints, = Path(output).glob("sequence_binary/*/checkpoints")
            for name in ("best.pt", "last.pt"):
                self.assertTrue((checkpoints / name).is_file())

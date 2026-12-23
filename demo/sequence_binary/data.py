"""组装训练和验证数据流。"""

from torch.utils.data import DataLoader

from dlkit.core import BaseDataModule

from .collate import collate_sequences
from .dataset import SequenceStream


class SequenceDataModule(BaseDataModule):
    def __init__(self, *, train_samples: int, val_samples: int, seed: int,
                 batch_size: int, num_workers: int, pin_memory: bool):
        self.train_samples = train_samples
        self.val_samples = val_samples
        self.seed = seed
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory

    def setup(self, stage: str | None = None) -> None:
        self.train_stream = SequenceStream(self.train_samples, self.seed, train=True)
        self.val_stream = SequenceStream(self.val_samples, self.seed, train=False)

    def get_dataloader(self, train: bool) -> DataLoader:
        return DataLoader(
            self.train_stream if train else self.val_stream,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=collate_sequences,
        )

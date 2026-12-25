"""按样本位置生成固定数据，轮次只影响训练顺序。"""

import random
from collections.abc import Iterator

from torch.utils.data import IterableDataset, get_worker_info

from .schema import Record


class SequenceStream(IterableDataset):
    def __init__(self, size: int, seed: int, train: bool):
        if type(size) is not int or size < 1:
            raise ValueError("样本数必须为正整数")
        self.size = size
        self.seed = seed
        self.train = train
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[Record]:
        worker = get_worker_info()
        start, step = (worker.id, worker.num_workers) if worker else (0, 1)
        indices = list(range(start, self.size, step))
        if self.train:
            random.Random(f"{self.seed}:{self.epoch}:{start}").shuffle(indices)

        for index in indices:
            rng = random.Random(f"{self.seed}:{self.train}:{index}")
            values = [rng.uniform(-1, 1) for _ in range(rng.randint(0, 12))]
            yield Record(values=values, label=int(sum(values) > 0), weight=rng.uniform(0.5, 1.5))

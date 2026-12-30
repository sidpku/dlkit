"""d2l 风格的 BaseDataModule 基类。"""

from __future__ import annotations

import random
from typing import Optional

from torch.utils.data import DataLoader, IterableDataset, RandomSampler, SequentialSampler, Subset

from dlkit.core.hparams import HyperParameters


class BaseDataModule(HyperParameters):
    """统一管理训练、验证、测试 DataLoader 的抽象基类。

    Batch.inputs 须遵守生产模型的输入契约。模型专属的固定数值变换
    由独立 FeatureProcessor 在 forward 中完成，详见仓库根目录 AGENTS.md。
    """

    train_samples: Optional[int] = None  # 无长度的流式数据可在 setup 中从元数据读取

    def setup(self, stage: Optional[str] = None) -> None:
        """可选的数据初始化钩子（stage 可为 'fit' / 'validate' / 'test' / None）。"""

    def get_dataloader(self, train: bool) -> DataLoader:
        raise NotImplementedError("子类需实现 get_dataloader(train) 或分别重写 train/val_dataloader")

    def train_dataloader(self) -> DataLoader:
        return self.get_dataloader(train=True)

    def val_dataloader(self) -> Optional[DataLoader]:
        return self.get_dataloader(train=False)

    def train_eval_dataloader(
        self, train_loader: DataLoader, *, sample_size: int, seed: int
    ) -> Optional[DataLoader]:
        """首次验证时调用一次。流式数据、自定义采样或随机增强应重写此方法。"""
        if not isinstance(train_loader, DataLoader) or train_loader.batch_size is None:
            return None
        dataset, sampler = train_loader.dataset, train_loader.sampler
        if isinstance(dataset, IterableDataset) or type(sampler) not in (SequentialSampler, RandomSampler):
            return None
        if isinstance(sampler, RandomSampler) and (sampler.replacement or len(sampler) != len(dataset)):
            return None
        if len(dataset) <= sample_size:
            return None  # 不退回全量评估
        indices = random.Random(seed).sample(range(len(dataset)), sample_size)
        return DataLoader(
            Subset(dataset, indices), batch_size=train_loader.batch_size,
            collate_fn=train_loader.collate_fn, pin_memory=train_loader.pin_memory,
            num_workers=train_loader.num_workers, worker_init_fn=train_loader.worker_init_fn,
        )

    def test_dataloader(self) -> Optional[DataLoader]:
        return None

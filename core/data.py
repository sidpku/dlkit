"""d2l 风格的 BaseDataModule 基类。"""

from __future__ import annotations

from typing import Optional

from torch.utils.data import DataLoader

from dlkit.core.hparams import HyperParameters


class BaseDataModule(HyperParameters):
    """统一管理训练、验证、测试 DataLoader 的抽象基类。

    Batch.inputs 须遵守生产模型的输入契约。模型专属的固定数值变换
    由独立 FeatureProcessor 在 forward 中完成，详见 dlkit/AGENTS.md。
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

    def test_dataloader(self) -> Optional[DataLoader]:
        return None

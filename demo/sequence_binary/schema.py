"""约定原始记录和预处理后的单条样本。"""

from dataclasses import dataclass
from typing import TypedDict

import torch


class Record(TypedDict):
    values: list[float]  # 从早到晚，可以为空
    label: int
    weight: float


@dataclass(frozen=True)
class Sample:
    values: torch.Tensor  # float32 [T]
    label: int
    weight: float

"""掩码均值基线。"""

import torch
from torch import nn

from dlkit.core import BinaryClassificationModule


class MeanClassifier(BinaryClassificationModule):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        mask = inputs["mask"]
        total = inputs["values"].masked_fill(~mask, 0).sum(dim=1)
        mean = total / mask.sum(dim=1).clamp_min(1)
        return self.head(mean[:, None]).squeeze(-1)

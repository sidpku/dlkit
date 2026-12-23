"""右侧补零，使用显式掩码区分真实零值和补位。"""

import torch
from dlkit.core import Batch

from .preprocessing import parse_sample
from .schema import Record


def collate_sequences(records: list[Record]) -> Batch:
    samples = [parse_sample(record) for record in records]
    lengths = torch.tensor([len(sample.values) for sample in samples])
    width = max(1, int(lengths.max()))
    values = torch.zeros(len(samples), width, dtype=torch.float32)
    for row, sample in enumerate(samples):
        values[row, :len(sample.values)] = sample.values
    mask = torch.arange(width) < lengths[:, None]
    return Batch(
        inputs={"values": values, "mask": mask},
        targets=torch.tensor([s.label for s in samples], dtype=torch.float32),
        weights=torch.tensor([s.weight for s in samples], dtype=torch.float32),
    )

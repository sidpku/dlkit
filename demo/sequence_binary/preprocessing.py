"""在 CPU 上校验并转换单条记录。"""

import torch

from .schema import Record, Sample


def parse_sample(record: Record) -> Sample:
    values = torch.as_tensor(record["values"], dtype=torch.float32)
    if values.ndim != 1 or not torch.isfinite(values).all():
        raise ValueError("values 必须是一维有限数值序列")
    if record["label"] not in (0, 1):
        raise ValueError("label 必须为 0 或 1")
    return Sample(values, record["label"], record["weight"])

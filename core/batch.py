"""统一批次契约 Batch：显式区分 inputs / targets / weights / meta。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import torch

InputsType = Union[torch.Tensor, Dict[str, torch.Tensor]]


def _move_inputs(inputs: InputsType, device: torch.device, non_blocking: bool) -> InputsType:
    if isinstance(inputs, torch.Tensor):
        return inputs.to(device, non_blocking=non_blocking)
    if isinstance(inputs, dict):
        return {
            k: (v.to(device, non_blocking=non_blocking) if isinstance(v, torch.Tensor) else v)
            for k, v in inputs.items()
        }
    raise TypeError(f"不支持的 Batch.inputs 类型: {type(inputs)}")


def _infer_batch_size(inputs: InputsType, targets: Optional[torch.Tensor]) -> int:
    if targets is not None:
        return int(targets.shape[0])
    if isinstance(inputs, torch.Tensor):
        return int(inputs.shape[0])
    if isinstance(inputs, dict) and inputs:
        first = next(iter(inputs.values()))
        if isinstance(first, torch.Tensor):
            return int(first.shape[0])
    raise ValueError("无法从 Batch 中推断 batch_size")


def validate_weights(weights: Optional[torch.Tensor], batch_size: int) -> Optional[torch.Tensor]:
    """校验样本权重为 1D 非负有限 float32 张量。"""
    if weights is None:
        return None
    w = weights.reshape(-1) if weights.ndim == 2 and weights.shape[1] == 1 else weights
    if w.ndim != 1 or int(w.shape[0]) != batch_size:
        raise ValueError(f"Batch.weights 形状必须为 [{batch_size}]，当前: {tuple(weights.shape)}")
    if not torch.isfinite(w).all() or (w < 0).any():
        raise ValueError("Batch.weights 必须为非负有限数值")
    return w.float()


@dataclass
class Batch:
    """框架标准批次对象，替代 d2l 隐式的 batch[:-1] 约定。"""

    inputs: InputsType
    targets: Optional[torch.Tensor] = None
    weights: Optional[torch.Tensor] = None
    meta: Optional[List[Dict[str, Any]]] = None

    def __post_init__(self) -> None:
        bs = self.batch_size
        if self.weights is not None:
            self.weights = validate_weights(self.weights, bs)
        if self.meta is not None and len(self.meta) != bs:
            raise ValueError(f"Batch.meta 长度({len(self.meta)})与 batch_size({bs})不一致")

    @property
    def batch_size(self) -> int:
        return _infer_batch_size(self.inputs, self.targets)

    def effective_weight_sum(self) -> float:
        if self.weights is None:
            return float(self.batch_size)
        return float(self.weights.sum().item())

    def pin_memory(self) -> "Batch":
        """供 DataLoader 锁页，旁路元数据保留在普通 CPU 内存中。"""
        if isinstance(self.inputs, torch.Tensor):
            inputs = self.inputs.pin_memory()
        else:
            inputs = {
                k: v.pin_memory() if isinstance(v, torch.Tensor) else v
                for k, v in self.inputs.items()
            }
        return Batch(
            inputs=inputs,
            targets=self.targets.pin_memory() if self.targets is not None else None,
            weights=self.weights.pin_memory() if self.weights is not None else None,
            meta=self.meta,
        )

    def to(self, device: torch.device, non_blocking: bool = False) -> "Batch":
        return Batch(
            inputs=_move_inputs(self.inputs, device, non_blocking=non_blocking),
            targets=(
                self.targets.to(device, non_blocking=non_blocking)
                if self.targets is not None
                else None
            ),
            weights=(
                self.weights.to(device, non_blocking=non_blocking)
                if self.weights is not None
                else None
            ),
            meta=self.meta,
        )

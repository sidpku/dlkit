"""d2l 风格的 BaseModule 与带样本权重的 BinaryClassificationModule 基类。

离线修改与扩展指引：
- 常见二分类任务：直接继承 BinaryClassificationModule，只需实现 __init__() 与 forward(inputs)，
  forward 返回 [B] 维 logits（不要做 sigmoid）。
- 回归 / 多分类 / 自定义损失任务：继承 BaseModule，重写 compute_per_sample_loss(outputs, batch)
  （返回 [B] 维逐样本损失，框架自动用 weighted_mean 按 Batch.weights 归约）与 extract_predictions()。
- 如需自定义优化器或分组学习率（例如 backbone 较小 lr、head 较大 lr），在子类中重写
  configure_optimizers(optim_cfg, total_steps) 即可。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

from dlkit.config.schema import OptimConfig
from dlkit.core.batch import Batch, InputsType
from dlkit.core.hparams import HyperParameters
from dlkit.optim.factory import build_optimizer, build_scheduler


def _loss_precision(tensor: torch.Tensor) -> torch.Tensor:
    """混合精度使用 FP32 累计，双精度保持 FP64。"""
    return tensor if tensor.dtype == torch.float64 else tensor.float()


def weighted_mean(
    per_sample_loss: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """按样本权重归约逐样本损失，返回 (weighted_loss, weight_sum)。"""
    loss_1d = _loss_precision(per_sample_loss).reshape(-1)
    if weights is None:
        w = torch.ones_like(loss_1d)
    else:
        w = weights.to(loss_1d.dtype).reshape(-1)
    weight_sum = w.sum()
    denom = weight_sum.clamp_min(eps)
    return (loss_1d * w).sum() / denom, weight_sum


class BaseModule(nn.Module, HyperParameters):
    """复刻 d2l.Module：子类只需关注 forward / compute_loss 即可接入 Trainer。"""

    def forward(self, inputs: InputsType) -> Any:
        raise NotImplementedError

    def compute_per_sample_loss(self, outputs: Any, batch: Batch) -> torch.Tensor:
        raise NotImplementedError("子类需实现 compute_per_sample_loss 或重写 compute_loss")

    def compute_loss(self, outputs: Any, batch: Batch) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回 (标量加权平均损失, 当前批有效权重和)。"""
        per_sample = self.compute_per_sample_loss(outputs, batch)
        return weighted_mean(per_sample, batch.weights)

    def extract_predictions(self, outputs: Any, batch: Batch) -> torch.Tensor:
        """提取用于评估指标（如 AUC/KS/LogLoss）的一维预测分数。"""
        return outputs.reshape(-1)

    def training_step(self, batch: Batch) -> Dict[str, Any]:
        outputs = self(batch.inputs)
        loss, weight_sum = self.compute_loss(outputs, batch)
        return {"loss": loss, "weight_sum": weight_sum, "outputs": outputs}

    def validation_step(self, batch: Batch) -> Dict[str, Any]:
        outputs = self(batch.inputs)
        loss, weight_sum = self.compute_loss(outputs, batch)
        preds = self.extract_predictions(outputs, batch)
        return {
            "loss": loss,
            "weight_sum": weight_sum,
            "preds": preds,
            "outputs": outputs,
        }

    def predict_step(self, batch: Batch) -> Dict[str, Any]:
        outputs = self(batch.inputs)
        preds = self.extract_predictions(outputs, batch)
        return {"preds": preds, "outputs": outputs, "meta": batch.meta}

    def configure_optimizers(
        self,
        optim_cfg: OptimConfig,
        total_steps: Optional[int],
    ) -> Tuple[Optimizer, Optional[_LRScheduler], str]:
        optimizer = build_optimizer(self, optim_cfg)
        scheduler, interval = build_scheduler(optimizer, optim_cfg, total_steps=total_steps)
        return optimizer, scheduler, interval


class BinaryClassificationModule(BaseModule):
    """二分类任务基类：logits 输出 + FP32/FP64 加权 BCEWithLogitsLoss + sigmoid 概率预测。"""

    def __init__(self, pos_weight: Optional[float] = None) -> None:
        super().__init__()
        self._pos_weight_value = pos_weight

    def compute_per_sample_loss(self, outputs: torch.Tensor, batch: Batch) -> torch.Tensor:
        if batch.targets is None:
            raise ValueError("训练/验证阶段 Batch.targets 不能为空")
        logits = _loss_precision(outputs).reshape(-1)
        targets = batch.targets.to(logits.dtype).reshape(-1)
        pos_weight = None
        if self._pos_weight_value is not None:
            pos_weight = torch.tensor(
                float(self._pos_weight_value), dtype=logits.dtype, device=logits.device
            )
        return F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=pos_weight, reduction="none"
        )

    def extract_predictions(self, outputs: torch.Tensor, batch: Batch) -> torch.Tensor:
        return torch.sigmoid(_loss_precision(outputs).reshape(-1))

"""优化器与学习率调度器工厂（支持 bias / LayerNorm 免 weight_decay 分组）。

离线扩展指引：
- 如需增加新优化器（如 RAdam / Lion）或新调度器，在 build_optimizer / build_scheduler 中
  增加一个分支，并在 dlkit/config/schema.py 的 SchedulerConfig 校验列表中放行对应名称即可。
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, StepLR, _LRScheduler

from dlkit.config.schema import OptimConfig


def build_param_groups(
    model: nn.Module,
    weight_decay: float,
    no_decay_keywords: Sequence[str] = ("bias", "LayerNorm", "layer_norm", "norm"),
) -> List[Dict]:
    """将可训练参数分为 decay / no_decay 两组（1D 参数及命中关键词的参数不施加 weight_decay）。"""
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    keywords = tuple(k.lower() for k in no_decay_keywords)

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        is_no_decay = param.ndim <= 1 or any(kw in lname for kw in keywords)
        if is_no_decay:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups: List[Dict] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": weight_decay})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return groups


def build_optimizer(model: nn.Module, cfg: OptimConfig) -> Optimizer:
    """根据 OptimConfig 创建 PyTorch 优化器。"""
    param_groups = build_param_groups(model, cfg.weight_decay, cfg.no_decay_keywords)
    name = cfg.name.lower()
    if name == "adamw":
        return torch.optim.AdamW(
            param_groups, lr=cfg.lr, betas=tuple(cfg.betas), eps=cfg.eps
        )
    if name == "adam":
        return torch.optim.Adam(
            param_groups, lr=cfg.lr, betas=tuple(cfg.betas), eps=cfg.eps
        )
    if name == "sgd":
        return torch.optim.SGD(
            param_groups, lr=cfg.lr, momentum=cfg.momentum
        )
    raise ValueError(f"不支持的优化器: {cfg.name}")


def build_scheduler(
    optimizer: Optimizer,
    cfg: OptimConfig,
    total_steps: Optional[int],
) -> Tuple[Optional[_LRScheduler], str]:
    """创建学习率调度器，返回 (scheduler, interval)，interval 为 'step' 或 'epoch'。"""
    scfg = cfg.scheduler
    name = scfg.name.lower()
    if name == "none":
        return None, "step"

    if name == "step":
        return StepLR(optimizer, step_size=scfg.step_size, gamma=scfg.gamma), "epoch"

    if total_steps is None or total_steps < 1:
        raise ValueError(
            f"{name} 需要正的总更新步数，请检查 data.train_samples、batch_size 和 drop_last，"
            "或提供可计算长度的 train_loader"
        )
    total = total_steps
    warmup = int(total * scfg.warmup_ratio) if name == "linear_warmup_cosine" else 0
    min_ratio = float(scfg.min_lr_ratio)

    def lr_lambda(current_step: int) -> float:
        if warmup > 0 and current_step < warmup:
            return float(current_step + 1) / float(max(1, warmup))
        progress = float(current_step - warmup) / float(max(1, total - warmup))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=lr_lambda), "step"

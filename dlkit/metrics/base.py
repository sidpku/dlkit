"""评估指标收集器：按 epoch/验证阶段汇总全量预测与样本权重，支持分组计算。"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from dlkit.metrics.classification import (
    weighted_average_precision,
    weighted_ks,
    weighted_logloss,
    weighted_roc_auc,
)

MetricFn = Callable[[np.ndarray, np.ndarray, Optional[np.ndarray]], float]

BUILTIN_METRICS: Dict[str, MetricFn] = {
    "auc": weighted_roc_auc,
    "ks": weighted_ks,
    "ap": weighted_average_precision,
    "logloss": weighted_logloss,
}


class EpochMetricEvaluator:
    """在验证/测试阶段缓存所有批次的 (y_true, y_score, sample_weight, meta)，统一计算指标。"""

    def __init__(
        self,
        metric_names: Sequence[str] = ("auc", "ks", "logloss", "ap"),
        report_unweighted: bool = True,
        group_by: Sequence[str] = (),
        custom_metrics: Optional[Dict[str, MetricFn]] = None,
    ) -> None:
        self.registry: Dict[str, MetricFn] = dict(BUILTIN_METRICS)
        if custom_metrics:
            self.registry.update(custom_metrics)
        for name in metric_names:
            if name not in self.registry:
                raise KeyError(f"未知评估指标 '{name}'，可用指标: {sorted(self.registry.keys())}")
        self.metric_names = list(metric_names)
        self.report_unweighted = bool(report_unweighted)
        self.group_by = list(group_by)
        self.reset()

    def reset(self) -> None:
        self._targets: List[np.ndarray] = []
        self._scores: List[np.ndarray] = []
        self._weights: List[np.ndarray] = []
        self._has_custom_weights = False
        self._meta: List[Dict[str, Any]] = []

    def update(
        self,
        targets: torch.Tensor,
        scores: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
        meta: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        dtype = torch.float64 if scores.dtype == torch.float64 else torch.float32
        yt = targets.detach().to(device="cpu", dtype=dtype).numpy().reshape(-1)
        ys = scores.detach().to(device="cpu", dtype=dtype).numpy().reshape(-1)
        if weights is None:
            w = np.ones_like(yt)
        else:
            w = weights.detach().to(device="cpu", dtype=dtype).numpy().reshape(-1)
            self._has_custom_weights = True
        self._targets.append(yt)
        self._scores.append(ys)
        self._weights.append(w)
        if self.group_by:
            if meta is None or len(meta) != yt.shape[0]:
                raise ValueError("启用 group_by 时，每个批次必须提供与样本数一致的 meta 列表")
            self._meta.extend(meta)

    def _compute_slice(
        self,
        yt: np.ndarray,
        ys: np.ndarray,
        w: Optional[np.ndarray],
        prefix: str,
        suffix: str = "",
    ) -> Dict[str, float]:
        results: Dict[str, float] = {}
        for name in self.metric_names:
            fn = self.registry[name]
            results[f"{prefix}/{name}{suffix}"] = float(fn(yt, ys, w))
        return results

    def compute(self, prefix: str = "val") -> Dict[str, float]:
        if not self._targets:
            return {}
        yt = np.concatenate(self._targets, axis=0)
        ys = np.concatenate(self._scores, axis=0)
        w = np.concatenate(self._weights, axis=0)

        results = self._compute_slice(yt, ys, w, prefix=prefix)
        if self.report_unweighted and self._has_custom_weights:
            results.update(self._compute_slice(yt, ys, None, prefix=prefix, suffix="_unweighted"))

        if self.group_by and self._meta:
            for key in self.group_by:
                groups: Dict[str, List[int]] = {}
                for idx, item in enumerate(self._meta):
                    val = str(item.get(key, "__MISSING__"))
                    groups.setdefault(val, []).append(idx)
                for gval, indices in sorted(groups.items()):
                    idx_arr = np.asarray(indices, dtype=np.int64)
                    g_prefix = f"{prefix}/group/{key}={gval}"
                    results.update(self._compute_slice(yt[idx_arr], ys[idx_arr], w[idx_arr], prefix=g_prefix))
        return results

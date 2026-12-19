"""纯 NumPy 实现的带样本权重二分类评估指标（AUC / KS / AP / LogLoss）。

离线使用与扩展指引：
- 所有函数均不依赖 scikit-learn，离线环境可直接运行。
- 口径约定：y_true 严格为 0/1，y_score 越大代表正类倾向越高。
- KS 定义为 max(TPR - FPR)，刻意不自动翻转分数方向（如果模型分数反向会直接暴露为 0 或异常值）。
- 新增自定义指标：实现签名 `fn(y_true, y_score, sample_weight) -> float`，
  在初始化 Trainer(cfg, custom_metrics={"my_metric": fn}) 时注入，并在 YAML 的 eval.metrics 中启用。
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def _prepare_binary_inputs(
    y_true: np.ndarray,
    y_score: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    ys = np.asarray(y_score, dtype=np.float64).reshape(-1)
    if yt.shape[0] != ys.shape[0]:
        raise ValueError(f"y_true 与 y_score 长度不一致: {yt.shape[0]} vs {ys.shape[0]}")
    if yt.size == 0:
        raise ValueError("评估输入不能为空")
    if not np.isfinite(yt).all() or not np.isfinite(ys).all():
        raise ValueError("y_true 或 y_score 包含 NaN/Inf")
    if not np.isin(yt, (0.0, 1.0)).all():
        raise ValueError("二分类指标要求 y_true 仅包含 0/1")

    if sample_weight is None:
        w = np.ones_like(yt, dtype=np.float64)
    else:
        w = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
        if w.shape[0] != yt.shape[0]:
            raise ValueError(f"sample_weight 与 y_true 长度不一致: {w.shape[0]} vs {yt.shape[0]}")
        if not np.isfinite(w).all() or (w < 0).any():
            raise ValueError("sample_weight 必须为非负有限数值")

    keep = w > 0
    return yt[keep], ys[keep], w[keep]


def _weighted_roc_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    weights: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """按分数降序聚合相同阈值，返回 (fpr, tpr, total_pos_w, total_neg_w)。"""
    order = np.argsort(-y_score, kind="mergesort")
    ys_sorted = y_score[order]
    yt_sorted = y_true[order]
    w_sorted = weights[order]

    # 找到每个不同分数块的最后一个索引，避免并列分数顺序影响结果
    distinct = np.nonzero(np.diff(ys_sorted))[0]
    threshold_idxs = np.r_[distinct, yt_sorted.size - 1]

    tps = np.cumsum(w_sorted * yt_sorted)[threshold_idxs]
    fps = np.cumsum(w_sorted * (1.0 - yt_sorted))[threshold_idxs]
    total_pos = float(tps[-1]) if tps.size > 0 else 0.0
    total_neg = float(fps[-1]) if fps.size > 0 else 0.0

    tps = np.r_[0.0, tps]
    fps = np.r_[0.0, fps]
    tpr = tps / total_pos if total_pos > 0 else np.zeros_like(tps)
    fpr = fps / total_neg if total_neg > 0 else np.zeros_like(fps)
    return fpr, tpr, total_pos, total_neg


def weighted_roc_auc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
) -> float:
    """计算加权 ROC-AUC；仅有单一类别或有效权重为 0 时返回 NaN。"""
    yt, ys, w = _prepare_binary_inputs(y_true, y_score, sample_weight)
    if yt.size == 0:
        return float("nan")
    fpr, tpr, total_pos, total_neg = _weighted_roc_curve(yt, ys, w)
    if total_pos <= 0.0 or total_neg <= 0.0:
        return float("nan")
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(trapz_fn(tpr, fpr))


def weighted_ks(
    y_true: np.ndarray,
    y_score: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
) -> float:
    """计算加权 KS = max(TPR - FPR)；不自动翻转分数方向。"""
    yt, ys, w = _prepare_binary_inputs(y_true, y_score, sample_weight)
    if yt.size == 0:
        return float("nan")
    fpr, tpr, total_pos, total_neg = _weighted_roc_curve(yt, ys, w)
    if total_pos <= 0.0 or total_neg <= 0.0:
        return float("nan")
    return float(np.max(tpr - fpr))


def weighted_average_precision(
    y_true: np.ndarray,
    y_score: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
) -> float:
    """计算加权 Average Precision（与 sklearn.metrics.average_precision_score 一致）。"""
    yt, ys, w = _prepare_binary_inputs(y_true, y_score, sample_weight)
    if yt.size == 0:
        return float("nan")
    order = np.argsort(-ys, kind="mergesort")
    ys_sorted = ys[order]
    yt_sorted = yt[order]
    w_sorted = w[order]

    distinct = np.nonzero(np.diff(ys_sorted))[0]
    threshold_idxs = np.r_[distinct, yt_sorted.size - 1]

    tps = np.cumsum(w_sorted * yt_sorted)[threshold_idxs]
    fps = np.cumsum(w_sorted * (1.0 - yt_sorted))[threshold_idxs]
    total_pos = float(tps[-1]) if tps.size > 0 else 0.0
    if total_pos <= 0.0:
        return float("nan")

    precision = tps / np.maximum(tps + fps, 1e-12)
    recall = tps / total_pos
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def weighted_logloss(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
    eps: float = 1e-7,
) -> float:
    """计算加权二元交叉熵；y_prob 为预测概率，自动裁剪到 [eps, 1-eps]。"""
    yt, yp, w = _prepare_binary_inputs(y_true, y_prob, sample_weight)
    if yt.size == 0:
        return float("nan")
    p = np.clip(yp, eps, 1.0 - eps)
    losses = -(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p))
    return float(np.sum(w * losses) / np.sum(w))

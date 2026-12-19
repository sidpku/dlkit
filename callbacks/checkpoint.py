"""ModelCheckpoint 回调：支持主指标 + tie_breaker 以及断点续训状态保存。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from dlkit.callbacks.base import Callback


def _is_better(current: float, best: Optional[float], mode: str, eps: float = 1e-12) -> int:
    """比较指标优劣：返回 1(更好)、0(平手)、-1(更差)。"""
    if best is None:
        return 1
    diff = current - best if mode == "max" else best - current
    if diff > eps:
        return 1
    if diff < -eps:
        return -1
    return 0


class ModelCheckpoint(Callback):
    """按监控指标保存 best.pt，并按需保存 last.pt 供断点续训。"""

    def __init__(
        self,
        dirpath: Path,
        monitor: str = "val/auc",
        mode: str = "max",
        tie_breaker: Optional[str] = "val/loss",
        tie_breaker_mode: str = "min",
        save_last: bool = True,
    ) -> None:
        self.dirpath = Path(dirpath)
        self.dirpath.mkdir(parents=True, exist_ok=True)
        self.monitor = monitor
        self.mode = mode
        self.tie_breaker = tie_breaker
        self.tie_breaker_mode = tie_breaker_mode
        self.save_last = save_last

        self.best_score: Optional[float] = None
        self.best_tie_score: Optional[float] = None
        self.best_path = self.dirpath / "best.pt"
        self.last_path = self.dirpath / "last.pt"

    def _is_new_best(self, metrics: Dict[str, float]) -> bool:
        if self.monitor not in metrics:
            return False
        current = float(metrics[self.monitor])
        if math.isnan(current):
            return False
        cmp_main = _is_better(current, self.best_score, self.mode)
        if cmp_main > 0:
            return True
        if cmp_main == 0 and self.tie_breaker and self.tie_breaker in metrics:
            tie_val = float(metrics[self.tie_breaker])
            if not math.isnan(tie_val):
                return _is_better(tie_val, self.best_tie_score, self.tie_breaker_mode) > 0
        return False

    def _save_atomic(self, state: Dict[str, Any], path: Path) -> None:
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        torch.save(state, tmp_path)
        tmp_path.replace(path)

    def on_validation_end(self, trainer: Any, model: Any, metrics: Dict[str, float]) -> None:
        if self._is_new_best(metrics):
            self.best_score = float(metrics[self.monitor])
            if self.tie_breaker and self.tie_breaker in metrics:
                tie_val = float(metrics[self.tie_breaker])
                self.best_tie_score = None if math.isnan(tie_val) else tie_val
            self._save_atomic(trainer.build_checkpoint(metrics=metrics), self.best_path)
            trainer.log_message(
                f"[Checkpoint] 更新 best.pt | {self.monitor}={self.best_score:.6f}"
                + (
                    f" | {self.tie_breaker}={self.best_tie_score:.6f}"
                    if self.tie_breaker and self.best_tie_score is not None
                    else ""
                )
            )
        if self.save_last:
            self._save_atomic(trainer.build_checkpoint(metrics=metrics), self.last_path)

    def on_train_epoch_end(self, trainer: Any, model: Any, epoch: int, metrics: Dict[str, float]) -> None:
        if self.save_last:
            self._save_atomic(trainer.build_checkpoint(metrics=metrics), self.last_path)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "best_score": self.best_score,
            "best_tie_score": self.best_tie_score,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.best_score = state.get("best_score")
        self.best_tie_score = state.get("best_tie_score")

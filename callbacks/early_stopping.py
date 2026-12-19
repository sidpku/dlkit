"""EarlyStopping 回调：监控验证指标，连续 patience 次无足够提升时停止训练。"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

from dlkit.callbacks.base import Callback


class EarlyStopping(Callback):
    """支持 max/min 模式与 min_delta 阈值的早停回调。"""

    def __init__(
        self,
        monitor: str = "val/auc",
        mode: str = "max",
        patience: int = 4,
        min_delta: float = 1e-4,
    ) -> None:
        self.monitor = monitor
        self.mode = mode
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_score: Optional[float] = None
        self.bad_count: int = 0
        self.stopped: bool = False

    def _improved(self, current: float) -> bool:
        if self.best_score is None:
            return True
        if self.mode == "max":
            return current > self.best_score + self.min_delta
        return current < self.best_score - self.min_delta

    def on_validation_end(self, trainer: Any, model: Any, metrics: Dict[str, float]) -> None:
        if self.monitor not in metrics:
            return
        current = float(metrics[self.monitor])
        if math.isnan(current):
            self.bad_count += 1
        elif self._improved(current):
            self.best_score = current
            self.bad_count = 0
        else:
            self.bad_count += 1

        if self.bad_count >= self.patience:
            self.stopped = True
            trainer.should_stop = True
            trainer.log_message(
                f"[EarlyStopping] {self.monitor} 连续 {self.bad_count} 次无 >= {self.min_delta} 改善，"
                f"最佳值={self.best_score:.6f}，提前结束训练。"
            )

    def state_dict(self) -> Dict[str, Any]:
        return {
            "best_score": self.best_score,
            "bad_count": self.bad_count,
            "stopped": self.stopped,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.best_score = state.get("best_score")
        self.bad_count = int(state.get("bad_count", 0))
        self.stopped = bool(state.get("stopped", False))

"""Callback 生命周期基类，用于解耦 Trainer 与日志、Checkpoint、早停等横切逻辑。"""

from __future__ import annotations

from typing import Any, Dict


class Callback:
    """训练生命周期钩子基类；子类按需覆盖关心的方法。"""

    def on_fit_start(self, trainer: Any, model: Any) -> None:
        pass

    def on_train_epoch_start(self, trainer: Any, model: Any, epoch: int) -> None:
        pass

    def on_train_step_end(self, trainer: Any, model: Any, logs: Dict[str, float]) -> None:
        pass

    def on_validation_end(self, trainer: Any, model: Any, metrics: Dict[str, float]) -> None:
        pass

    def on_train_epoch_end(self, trainer: Any, model: Any, epoch: int, metrics: Dict[str, float]) -> None:
        pass

    def on_fit_end(self, trainer: Any, model: Any) -> None:
        pass

    def state_dict(self) -> Dict[str, Any]:
        return {}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        pass

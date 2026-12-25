"""d2l 风格的 HyperParameters 基类：自动将 __init__ 参数绑定为实例属性并支持导出。"""

from __future__ import annotations

import inspect
from typing import Any, Dict, Sequence


class HyperParameters:
    """复刻 d2l.HyperParameters，去除 IPython/d2l 依赖。"""

    def save_hyperparameters(self, ignore: Sequence[str] = ()) -> None:
        frame = inspect.currentframe()
        if frame is None or frame.f_back is None:
            return
        caller = frame.f_back
        _, _, _, local_vars = inspect.getargvalues(caller)
        ignore_set = set(ignore) | {"self", "__class__"}
        saved: Dict[str, Any] = {}
        for name, value in local_vars.items():
            if name in ignore_set or name.startswith("_"):
                continue
            setattr(self, name, value)
            saved[name] = value
        self._hparams = saved

    def hparams_dict(self) -> Dict[str, Any]:
        return dict(getattr(self, "_hparams", {}))

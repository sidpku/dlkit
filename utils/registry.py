"""轻量组件注册表，支持按 YAML 配置名称实例化模型、指标等对象。"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, Optional


class Registry:
    """按名称管理可注册类或工厂函数。"""

    def __init__(self, name: str) -> None:
        self.name = name
        self._items: Dict[str, Callable[..., Any]] = {}

    def register(self, name: Optional[str] = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(obj: Callable[..., Any]) -> Callable[..., Any]:
            key = name or obj.__name__
            if key in self._items:
                raise KeyError(f"Registry[{self.name}] 中已存在同名项: {key}")
            self._items[key] = obj
            return obj

        return decorator

    def get(self, name: str) -> Callable[..., Any]:
        if name not in self._items:
            available = ", ".join(sorted(self._items.keys()))
            raise KeyError(f"Registry[{self.name}] 未找到 '{name}'，可用项: [{available}]")
        return self._items[name]

    def build(self, name: str, **kwargs: Any) -> Any:
        return self.get(name)(**kwargs)

    def keys(self) -> Iterable[str]:
        return self._items.keys()

    def __contains__(self, name: str) -> bool:
        return name in self._items

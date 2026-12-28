"""按实际样本数显示阶段进度，独立于优化器步数和训练指标计时。"""

from contextlib import contextmanager
import time

from tqdm import tqdm


def sample_total(loader, estimate):
    """优先使用采样器长度。流式读取可提供估计值，绝不遍历数据来计数。"""
    size = getattr(loader, "batch_size", None)
    try:
        total = len(loader.sampler)
    except (AttributeError, TypeError):
        total = estimate
    if total is not None and size and getattr(loader, "drop_last", False):
        total -= total % size
    limit = getattr(loader, "limit", None)
    if limit is not None and size and total is not None:
        total = min(total, limit * size)
    return total


class SampleProgress(tqdm):
    """使用阶段平均速率估算 ETA，轮中验证时冻结训练时钟。"""

    def __init__(self, **kwargs):
        self._started = time.monotonic()
        self._paused_at = None
        super().__init__(unit="samples", smoothing=0, miniters=1, dynamic_ncols=True,
                         leave=False, **kwargs)

    @property
    def format_dict(self):
        fields = super().format_dict
        now = self._paused_at if self._paused_at is not None else time.monotonic()
        fields["elapsed"] = now - self._started
        return fields

    @contextmanager
    def paused(self):
        self._paused_at = time.monotonic()
        try:
            if not self.disable:
                self.refresh()
            yield
        finally:
            self._started += time.monotonic() - self._paused_at
            self._paused_at = None

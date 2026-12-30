"""结构化日志回调：终端 + 文件日志、JSONL/CSV 指标落盘、可选 TensorBoard。"""

from __future__ import annotations

import csv
import json
import math
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm import tqdm

from dlkit.callbacks.base import Callback


def _format_value(v: Any) -> str:
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        return f"{v:.6f}" if abs(v) < 1e-2 else f"{v:.4f}"
    return str(v)


class ConsoleAndFileLogger(Callback):
    """将训练步与验证结果格式化输出到终端与 train.log。"""

    def __init__(self, log_path: Optional[Path] = None, verbose: bool = True) -> None:
        self.log_path = Path(log_path) if log_path is not None else None
        self.verbose = verbose

    def emit(self, message: str) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {message}"
        if self.verbose:
            tqdm.write(line)
            sys.stdout.flush()
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def on_train_step_end(self, trainer: Any, model: Any, logs: Dict[str, float]) -> None:
        summary = " | ".join(f"{k}={_format_value(v)}" for k, v in logs.items())
        self.emit(f"[Train] epoch={trainer.current_epoch} step={trainer.global_step} | {summary}")

    def on_validation_end(self, trainer: Any, model: Any, metrics: Dict[str, float]) -> None:
        # 仅在终端打印核心指标，分组指标完整保存在 jsonl/csv
        core = {k: v for k, v in metrics.items() if "/group/" not in k}
        for name, prefix in (("Train Eval", "train_eval/"), ("Val", "val/")):
            summary = " | ".join(f"{k}={_format_value(v)}" for k, v in core.items() if k.startswith(prefix))
            if summary:
                self.emit(f"[{name}] epoch={trainer.current_epoch} step={trainer.global_step} | {summary}")


class JsonlCsvLogger(Callback):
    """将每次验证与 epoch 汇总落盘到 metrics.jsonl 与 metrics.csv，便于实验对比。"""

    def __init__(self, jsonl_path: Path, csv_path: Path) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.csv_path = Path(csv_path)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._records: List[Dict[str, Any]] = []
        self._fieldnames: List[str] = []

    def _record(self, event: str, trainer: Any, metrics: Dict[str, Any]) -> None:
        row: Dict[str, Any] = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "event": event,
            "epoch": trainer.current_epoch,
            "step": trainer.global_step,
            "samples_seen": trainer.samples_seen,
        }
        for k, v in metrics.items():
            row[k] = None if (isinstance(v, float) and math.isnan(v)) else v

        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

        self._records.append(row)
        new_keys = [k for k in row.keys() if k not in self._fieldnames]
        if new_keys:
            self._fieldnames.extend(new_keys)
            with self.csv_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self._fieldnames)
                writer.writeheader()
                writer.writerows(self._records)
        else:
            with self.csv_path.open("a", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self._fieldnames)
                writer.writerow(row)

    def on_validation_end(self, trainer: Any, model: Any, metrics: Dict[str, float]) -> None:
        self._record("val", trainer, metrics)

    def on_train_epoch_end(self, trainer: Any, model: Any, epoch: int, metrics: Dict[str, float]) -> None:
        self._record("epoch", trainer, metrics)


class TensorBoardLogger(Callback):
    """可选 TensorBoard 日志器；环境未安装 tensorboard 时友好降级跳过。"""

    def __init__(self, log_dir: Path, enabled: bool = True) -> None:
        self.log_dir = Path(log_dir)
        self.enabled = enabled
        self._writer = None
        self._warned = False
        self._lock = threading.Lock()

    def on_fit_start(self, trainer: Any, model: Any) -> None:
        self.start(trainer)

    def start(self, trainer: Any) -> None:
        """主线程可在 fit 前启动，供后台采样与训练共享同一事件文件。"""
        if not self.enabled or self._writer is not None or self._warned:
            return
        try:
            from torch.utils.tensorboard import SummaryWriter

            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._writer = SummaryWriter(log_dir=str(self.log_dir))
        except Exception as exc:
            self._warned = True
            trainer.log_message(
                f"[TensorBoard] 未启用（{type(exc).__name__}: {exc}），仅记录终端与 JSONL/CSV 日志。"
            )

    def log_scalars(self, step: int, data: Dict[str, float], *, flush: bool = False) -> None:
        with self._lock:
            if self._writer is None:
                return
            for k, v in data.items():
                if isinstance(v, (int, float)) and not math.isnan(float(v)):
                    self._writer.add_scalar(k, float(v), global_step=step)
            if flush:
                self._writer.flush()

    def on_train_step_end(self, trainer: Any, model: Any, logs: Dict[str, float]) -> None:
        self.log_scalars(trainer.global_step, logs)

    def on_validation_end(self, trainer: Any, model: Any, metrics: Dict[str, float]) -> None:
        self.log_scalars(trainer.global_step, metrics, flush=True)

    def on_train_epoch_end(self, trainer: Any, model: Any, epoch: int, metrics: Dict[str, float]) -> None:
        # 学习率已在 step 日志记录，避免同一步重复写入。
        self.log_scalars(trainer.global_step, {k: v for k, v in metrics.items() if k != "train/lr"})

    def on_fit_end(self, trainer: Any, model: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._writer is not None:
                self._writer.close()
                self._writer = None

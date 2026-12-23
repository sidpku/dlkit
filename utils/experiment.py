"""实验目录、设备解析、环境快照与资源统计。"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml


def resolve_device(device_spec: str = "auto") -> torch.device:
    """按配置选择运行设备：auto 优先 CUDA，其次 MPS，否则 CPU。"""
    spec = (device_spec or "auto").strip().lower()
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(spec)


def collect_env_info(device: torch.device) -> Dict[str, Any]:
    """收集环境与硬件信息，用于实验结果可追溯。"""
    info: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["cuda_version"] = torch.version.cuda
        info["gpu_count"] = torch.cuda.device_count()
        info["gpu_name"] = torch.cuda.get_device_name(0)
    return info


def get_peak_memory_mb(device: torch.device) -> Optional[float]:
    """返回 CUDA 峰值显存占用（MB）；非 CUDA 设备返回 None。"""
    if device.type == "cuda" and torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
    return None


def reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


class ExperimentRun:
    """管理单次实验的输出目录与元数据落盘。"""

    def __init__(
        self,
        output_dir: str,
        experiment_name: str,
        seed: int,
        run_id: Optional[str] = None,
    ) -> None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_id = run_id or f"{ts}_seed{seed}"
        parent = Path(output_dir) / experiment_name
        (parent / base_id).parent.mkdir(parents=True, exist_ok=True)
        suffix = 0
        while True:
            self.run_id = f"{base_id}_{suffix}" if suffix else base_id
            self.root = parent / self.run_id
            try:
                # 直接创建目录，避免并发启动的实验同时选中同名目录。
                self.root.mkdir()
                break
            except FileExistsError:
                suffix += 1

        self.checkpoints_dir = self.root / "checkpoints"
        self.tb_dir = self.root / "tb"
        self.log_path = self.root / "train.log"
        self.metrics_jsonl_path = self.root / "metrics.jsonl"
        self.metrics_csv_path = self.root / "metrics.csv"
        self.config_path = self.root / "resolved_config.yaml"
        self.env_path = self.root / "env_info.json"

        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.tb_dir.mkdir(parents=True, exist_ok=True)

    def save_config(self, config_dict: Dict[str, Any]) -> None:
        resolved = dict(config_dict)
        resolved["experiment"] = {**config_dict.get("experiment", {}), "run_id": self.run_id}
        with self.config_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(resolved, f, sort_keys=False, allow_unicode=True)

    def save_env_info(self, device: torch.device) -> None:
        with self.env_path.open("w", encoding="utf-8") as f:
            json.dump(collect_env_info(device), f, indent=2, ensure_ascii=False)

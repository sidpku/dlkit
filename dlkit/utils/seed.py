"""随机种子与可复现控制工具。"""

from __future__ import annotations

import os
import random
from typing import Callable

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False) -> int:
    """统一固定 Python / NumPy / PyTorch 随机种子。"""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)
    return seed


def seed_worker(worker_id: int) -> None:
    """DataLoader 多进程 worker 随机种子初始化。"""
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """创建带固定种子的 PyTorch Generator。"""
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return gen


def get_rng_state() -> dict:
    """采集当前进程 RNG 状态，用于断点续训。"""
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict) -> None:
    """恢复断点保存的 RNG 状态。"""
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])

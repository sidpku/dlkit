"""YAML 配置加载、深度合并与 CLI 点号覆写解析。"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import yaml

from dlkit.config.schema import FrameworkConfig


def deep_merge(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    """递归合并字典，不修改原始输入。"""
    merged = deepcopy(base)
    for key, value in (patch or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def apply_overrides(config_dict: Dict[str, Any], overrides: Sequence[str]) -> Dict[str, Any]:
    """解析形如 'optim.lr=1e-3' 或 'trainer.max_epochs=5' 的点号覆写列表。"""
    result = deepcopy(config_dict)
    for item in overrides or ():
        if "=" not in item:
            raise ValueError(f"CLI 覆写格式错误（缺少 '='）: {item}")
        key_path, raw_value = item.split("=", 1)
        keys = [k.strip() for k in key_path.split(".") if k.strip()]
        if not keys:
            raise ValueError(f"CLI 覆写键为空: {item}")
        value = yaml.safe_load(raw_value)
        cursor = result
        for k in keys[:-1]:
            if k not in cursor or not isinstance(cursor[k], dict):
                cursor[k] = {}
            cursor = cursor[k]
        cursor[keys[-1]] = value
    return result


def load_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML 顶层必须为映射字典: {path}")
    return data


def load_config(
    config_paths: Union[str, Path, Sequence[Union[str, Path]]],
    overrides: Optional[Sequence[str]] = None,
) -> FrameworkConfig:
    """加载一份或多份 YAML 配置，应用 CLI 覆写后返回强校验的 FrameworkConfig。"""
    if isinstance(config_paths, (str, Path)):
        paths: List[Union[str, Path]] = [config_paths]
    else:
        paths = list(config_paths)
    merged: Dict[str, Any] = {}
    for path in paths:
        merged = deep_merge(merged, load_yaml(path))
    if overrides:
        merged = apply_overrides(merged, overrides)
    return FrameworkConfig.from_dict(merged)


def build_cli_parser(description: str = "dlkit 训练入口") -> argparse.ArgumentParser:
    """标准 CLI 参数解析器：支持多 --config、--override 和 --resume。"""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config",
        "-c",
        nargs="+",
        required=True,
        help="一个或多个 YAML 配置文件路径（后者覆盖前者）",
    )
    parser.add_argument(
        "--override",
        "-o",
        nargs="*",
        default=[],
        help="点号路径覆写配置，例如 optim.lr=1e-3 trainer.max_epochs=5",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="断点续训的 checkpoint 路径（会覆盖 trainer.resume_from）",
    )
    return parser


def parse_cli_config(
    argv: Optional[Sequence[str]] = None,
    description: str = "dlkit 训练入口",
) -> Tuple[FrameworkConfig, argparse.Namespace]:
    """解析命令行并返回校验后的 FrameworkConfig。"""
    parser = build_cli_parser(description=description)
    args = parser.parse_args(argv)
    overrides = list(args.override or [])
    if args.resume:
        overrides.append(f"trainer.resume_from={args.resume}")
    cfg = load_config(args.config, overrides=overrides)
    return cfg, args

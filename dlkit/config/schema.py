"""框架配置的 dataclass Schema 与参数校验。"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ExperimentConfig:
    name: str = "default_exp"
    output_dir: str = "runs"
    seed: int = 42
    deterministic: bool = False
    run_id: Optional[str] = None
    tags: List[str] = field(default_factory=list)


@dataclass
class DataConfig:
    batch_size: int = 32
    num_workers: int = 0
    pin_memory: bool = False
    params: Dict[str, Any] = field(default_factory=dict)
    train_samples: Optional[int] = None  # 每轮实际参与组批的样本数，分片和 drop_last 之前
    prefetch_factor: int = 2
    persistent_workers: bool = True
    val_samples: Optional[int] = None  # 仅用于流式验证进度估算
    train_eval_samples: int = 50_000  # 固定训练子集的实际抽样条数

    def __post_init__(self) -> None:
        if type(self.train_eval_samples) is not int or self.train_eval_samples < 1:
            raise ValueError("data.train_eval_samples 必须为正整数")
        if type(self.prefetch_factor) is not int or self.prefetch_factor < 1:
            raise ValueError("data.prefetch_factor 必须为正整数")
        if not isinstance(self.persistent_workers, bool):
            raise ValueError("data.persistent_workers 必须为布尔值")
        if self.batch_size < 1:
            raise ValueError("data.batch_size 必须 >= 1")
        if self.num_workers < 0:
            raise ValueError("data.num_workers 不能为负数")
        if self.val_samples is not None and (type(self.val_samples) is not int or self.val_samples < 1):
            raise ValueError("data.val_samples 必须为正整数或 None")
        if self.train_samples is not None and (
            type(self.train_samples) is not int or self.train_samples < 1
        ):
            raise ValueError("data.train_samples 必须为正整数或 None")


@dataclass
class ModelConfig:
    name: str = ""
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SchedulerConfig:
    name: str = "none"  # none | cosine | linear_warmup_cosine | step
    warmup_ratio: float = 0.0
    min_lr_ratio: float = 0.0
    step_size: int = 10
    gamma: float = 0.1

    def __post_init__(self) -> None:
        valid = ("none", "cosine", "linear_warmup_cosine", "step")
        if self.name not in valid:
            raise ValueError(f"optim.scheduler.name 必须为 {valid} 之一，当前: {self.name}")
        if type(self.warmup_ratio) not in (int, float) or not 0.0 <= self.warmup_ratio < 1.0:
            raise ValueError("optim.scheduler.warmup_ratio 必须在 [0, 1) 范围内")
        if type(self.min_lr_ratio) not in (int, float) or not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError("optim.scheduler.min_lr_ratio 必须在 [0, 1] 范围内")
        if type(self.step_size) is not int or self.step_size <= 0:
            raise ValueError("optim.scheduler.step_size 必须为正整数")
        if type(self.gamma) not in (int, float) or not 0 <= self.gamma < float("inf"):
            raise ValueError("optim.scheduler.gamma 必须为非负有限数值")


@dataclass
class OptimConfig:
    name: str = "adamw"  # adamw | adam | sgd
    lr: float = 3e-4
    weight_decay: float = 1e-4
    betas: List[float] = field(default_factory=lambda: [0.9, 0.999])
    eps: float = 1e-8
    momentum: float = 0.9
    no_decay_keywords: List[str] = field(
        default_factory=lambda: ["bias", "LayerNorm", "layer_norm", "norm"]
    )
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)

    def __post_init__(self) -> None:
        self.lr = float(self.lr)
        self.weight_decay = float(self.weight_decay)
        self.eps = float(self.eps)
        self.momentum = float(self.momentum)
        self.betas = [float(b) for b in self.betas]
        if self.lr <= 0:
            raise ValueError("optim.lr 必须为正数")
        if self.weight_decay < 0:
            raise ValueError("optim.weight_decay 不能为负数")
        if len(self.betas) != 2:
            raise ValueError("optim.betas 必须包含 2 个浮点数")


@dataclass
class TrainerConfig:
    max_epochs: int = 10
    grad_accum_steps: int = 1
    grad_clip_norm: Optional[float] = 1.0
    precision: str = "fp32"  # fp32 | fp16 | bf16 | fp64
    device: str = "auto"
    val_interval_epochs: Optional[int] = 1
    val_interval_samples: Optional[int] = None
    val_interval_steps: Optional[int] = None
    log_every_n_steps: int = 50
    enable_tensorboard: bool = True
    resume_from: Optional[str] = None
    enable_progress_bar: bool = True
    progress_refresh_seconds: float = 1.0
    train_eval_enabled: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.train_eval_enabled, bool):
            raise ValueError("trainer.train_eval_enabled 必须为布尔值")
        if not isinstance(self.enable_progress_bar, bool):
            raise ValueError("trainer.enable_progress_bar 必须为布尔值")
        seconds = self.progress_refresh_seconds
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("trainer.progress_refresh_seconds 必须为有限正数")
        if self.max_epochs < 1:
            raise ValueError("trainer.max_epochs 必须 >= 1")
        if self.grad_accum_steps < 1:
            raise ValueError("trainer.grad_accum_steps 必须 >= 1")
        if self.grad_clip_norm is not None and self.grad_clip_norm <= 0:
            raise ValueError("trainer.grad_clip_norm 必须为正数或 None")
        if self.precision not in ("fp32", "fp16", "bf16", "fp64"):
            raise ValueError("trainer.precision 必须为 fp32 / fp16 / bf16 / fp64")
        if self.log_every_n_steps < 1:
            raise ValueError("trainer.log_every_n_steps 必须 >= 1")
        for field_name in ("val_interval_epochs", "val_interval_steps", "val_interval_samples"):
            interval = getattr(self, field_name)
            if interval is not None and (type(interval) is not int or interval <= 0):
                raise ValueError(f"trainer.{field_name} 必须为正整数或 None")


@dataclass
class EvalConfig:
    metrics: List[str] = field(default_factory=lambda: ["auc", "ks", "logloss", "ap"])
    report_unweighted: bool = True
    group_by: List[str] = field(default_factory=list)


@dataclass
class CheckpointConfig:
    enabled: bool = True
    monitor: str = "val/auc"
    mode: str = "max"
    tie_breaker: Optional[str] = "val/loss"
    tie_breaker_mode: str = "min"
    save_last: bool = True

    def __post_init__(self) -> None:
        if self.mode not in ("max", "min"):
            raise ValueError("checkpoint.mode 必须为 max 或 min")
        if self.tie_breaker_mode not in ("max", "min"):
            raise ValueError("checkpoint.tie_breaker_mode 必须为 max 或 min")


@dataclass
class EarlyStoppingConfig:
    enabled: bool = True
    monitor: str = "val/auc"
    mode: str = "max"
    patience: int = 4
    min_delta: float = 1e-4

    def __post_init__(self) -> None:
        self.min_delta = float(self.min_delta)
        if self.mode not in ("max", "min"):
            raise ValueError("early_stopping.mode 必须为 max 或 min")
        if self.patience < 1:
            raise ValueError("early_stopping.patience 必须 >= 1")
        if self.min_delta < 0:
            raise ValueError("early_stopping.min_delta 不能为负数")


@dataclass
class FrameworkConfig:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "FrameworkConfig":
        raw = dict(raw or {})
        known_sections = {
            "experiment", "data", "model", "optim", "trainer",
            "eval", "checkpoint", "early_stopping", "extra",
        }
        unknown = set(raw.keys()) - known_sections
        if unknown:
            raise ValueError(f"YAML 配置中存在未识别的顶层字段: {sorted(unknown)}")

        optim_raw = dict(raw.get("optim") or {})
        sched_raw = optim_raw.pop("scheduler", {})
        if not isinstance(sched_raw, dict):
            raise ValueError("optim.scheduler 必须是映射，例如 {name: cosine}，禁用请用 {name: none}")
        try:
            scheduler = SchedulerConfig(**sched_raw)
        except TypeError as exc:
            raise ValueError(f"optim.scheduler 配置字段错误: {exc}") from exc
        optim = OptimConfig(**optim_raw, scheduler=scheduler)

        return cls(
            experiment=ExperimentConfig(**(raw.get("experiment") or {})),
            data=DataConfig(**(raw.get("data") or {})),
            model=ModelConfig(**(raw.get("model") or {})),
            optim=optim,
            trainer=TrainerConfig(**(raw.get("trainer") or {})),
            eval=EvalConfig(**(raw.get("eval") or {})),
            checkpoint=CheckpointConfig(**(raw.get("checkpoint") or {})),
            early_stopping=EarlyStoppingConfig(**(raw.get("early_stopping") or {})),
            extra=dict(raw.get("extra") or {}),
        )

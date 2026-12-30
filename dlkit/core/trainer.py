"""d2l 风格工程化 Trainer：支持样本权重精确梯度累积、AMP、多策略验证、回调与断点续训。

离线阅读与扩展指引：
1. 训练入口：trainer = Trainer(cfg); trainer.fit(model, datamodule)
2. 为什么反传时用 `loss * weight_sum` 并在更新前除以 `window_weight_sum`？
   因为当 batch 存在 sample_weight 或 epoch 末尾存在不足 grad_accum_steps 的尾批时，
   如果简单按微批数取平均会扭曲样本权重或放大尾批梯度；按真实有效权重求和再统一归一化，
   可确保梯度累积结果与“把整个有效 batch 合并做一次前向反向”数学上完全等价。
3. 如需扩展训练行为（如自定义指标推送、模型 EMA、按步保存权重），继承 dlkit.Callback
   并通过 Trainer(cfg, callbacks=[...]) 注入，无需修改 Trainer 主循环。
"""

from __future__ import annotations

import contextlib
import math
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from torch.utils.data import DataLoader

from dlkit.callbacks.base import Callback
from dlkit.callbacks.checkpoint import ModelCheckpoint
from dlkit.callbacks.early_stopping import EarlyStopping
from dlkit.callbacks.logging import (
    ConsoleAndFileLogger,
    JsonlCsvLogger,
    TensorBoardLogger,
)
from dlkit.config.schema import FrameworkConfig
from dlkit.core.batch import Batch
from dlkit.core.data import BaseDataModule
from dlkit.core.module import BaseModule
from dlkit.core.progress import SampleProgress, sample_total
from dlkit.metrics.base import EpochMetricEvaluator, MetricFn
from dlkit.utils.experiment import (
    ExperimentRun,
    get_peak_memory_mb,
    reset_peak_memory,
    resolve_device,
)
from dlkit.utils.seed import get_rng_state, seed_everything, set_rng_state


def _to_cpu_tree(obj: Any) -> Any:
    """递归将嵌套字典/列表中的 Tensor 转为 CPU，确保跨设备（CUDA/MPS/CPU）保存与加载兼容。"""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_tree(v) for v in obj)
    return obj


def _move_optimizer_state(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    """将 optimizer.state 中的状态张量迁移到目标设备。"""
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)


class Trainer:
    """复刻 d2l.Trainer 的简洁调用方式，同时内置完整工程训练能力。"""

    def __init__(
        self,
        config: FrameworkConfig,
        callbacks: Optional[Sequence[Callback]] = None,
        custom_metrics: Optional[Dict[str, MetricFn]] = None,
        verbose: bool = True,
    ) -> None:
        self.config = config
        self.device = resolve_device(config.trainer.device)
        self._fp64 = config.trainer.precision == "fp64"
        if self._fp64 and self.device.type == "mps":
            if config.trainer.device.strip().lower() != "auto":
                raise ValueError("MPS 不支持 fp64，请选择 cpu 或 cuda")
            self.device = torch.device("cpu")
        self._compute_dtype = torch.float64 if self._fp64 else torch.float32
        self.verbose = verbose
        self._train_samples = config.data.train_samples

        seed_everything(config.experiment.seed, deterministic=config.experiment.deterministic)

        self.run = ExperimentRun(
            output_dir=config.experiment.output_dir,
            experiment_name=config.experiment.name,
            seed=config.experiment.seed,
            run_id=config.experiment.run_id,
        )
        self.run.save_config(config.to_dict())
        self.run.save_env_info(self.device)

        self.console_logger = ConsoleAndFileLogger(log_path=self.run.log_path, verbose=verbose)
        self.tensorboard_logger = TensorBoardLogger(self.run.tb_dir, enabled=config.trainer.enable_tensorboard)
        self.callbacks: List[Callback] = [
            self.console_logger,
            JsonlCsvLogger(self.run.metrics_jsonl_path, self.run.metrics_csv_path),
            self.tensorboard_logger,
        ]
        self.checkpoint_cb: Optional[ModelCheckpoint] = None
        if config.checkpoint.enabled:
            self.checkpoint_cb = ModelCheckpoint(
                dirpath=self.run.checkpoints_dir,
                monitor=config.checkpoint.monitor,
                mode=config.checkpoint.mode,
                tie_breaker=config.checkpoint.tie_breaker,
                tie_breaker_mode=config.checkpoint.tie_breaker_mode,
                save_last=config.checkpoint.save_last,
            )
            self.callbacks.append(self.checkpoint_cb)

        self.early_stopping_cb: Optional[EarlyStopping] = None
        if config.early_stopping.enabled:
            self.early_stopping_cb = EarlyStopping(
                monitor=config.early_stopping.monitor,
                mode=config.early_stopping.mode,
                patience=config.early_stopping.patience,
                min_delta=config.early_stopping.min_delta,
            )
            self.callbacks.append(self.early_stopping_cb)

        if callbacks:
            self.callbacks.extend(callbacks)

        self.evaluator = EpochMetricEvaluator(
            metric_names=config.eval.metrics,
            report_unweighted=config.eval.report_unweighted,
            group_by=config.eval.group_by,
            custom_metrics=custom_metrics,
        )

        # 运行时状态
        self.model: Optional[BaseModule] = None
        self.optimizer = None
        self.scheduler = None
        self.scheduler_interval: str = "step"
        self.scaler: Any = None
        self.current_epoch: int = 0
        self.global_step: int = 0
        self.steps_per_epoch: Optional[int] = None
        self.total_steps: Optional[int] = None
        self.epoch_complete = False
        self.samples_seen: int = 0
        self.skipped_steps: int = 0
        self._samples_since_val = 0
        self._steps_since_val = 0
        self.should_stop: bool = False
        self.last_val_metrics: Dict[str, float] = {}
        self.last_train_eval_metrics: Dict[str, float] = {}
        self._train_eval_factory = None
        self._train_eval_loader = None

        self._amp_enabled, self._amp_dtype = self._resolve_precision()

    def _resolve_precision(self):
        prec = self.config.trainer.precision
        if prec in ("fp32", "fp64"):
            return False, self._compute_dtype
        if self.device.type != "cuda":
            self.log_message(
                f"[AMP] 当前设备为 {self.device}，精度 {prec} 自动降级为 fp32。"
            )
            return False, torch.float32
        if prec == "fp16":
            return True, torch.float16
        if prec == "bf16":
            return True, torch.bfloat16
        return False, torch.float32

    def _move_batch(self, batch: Batch, non_blocking: bool) -> Batch:
        if self._fp64:
            return batch.to(self.device, non_blocking=non_blocking, dtype=torch.float64)
        return batch.to(self.device, non_blocking=non_blocking)

    def _autocast(self):
        if not self._amp_enabled:
            return contextlib.nullcontext()
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast(device_type=self.device.type, enabled=True, dtype=self._amp_dtype)
        return torch.cuda.amp.autocast(enabled=True, dtype=self._amp_dtype)

    def _make_grad_scaler(self, enabled: bool):
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            return torch.amp.GradScaler(device=self.device.type, enabled=enabled)
        return torch.cuda.amp.GradScaler(enabled=enabled)

    def log_message(self, message: str) -> None:
        self.console_logger.emit(message)

    def _dispatch(self, hook: str, *args: Any, **kwargs: Any) -> None:
        for cb in self.callbacks:
            getattr(cb, hook)(*args, **kwargs)

    def build_checkpoint(self, metrics: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        assert self.model is not None and self.optimizer is not None
        run_config = self.config.to_dict()
        run_config["experiment"]["run_id"] = self.run.run_id
        cb_states = {
            f"{idx}:{cb.__class__.__name__}": cb.state_dict()
            for idx, cb in enumerate(self.callbacks)
            if cb.state_dict()
        }
        return {
            "epoch": self.current_epoch,
            "epoch_complete": self.epoch_complete,
            "global_step": self.global_step,
            "samples_seen": self.samples_seen,
            "skipped_steps": self.skipped_steps,
            "samples_since_val": self._samples_since_val,
            "steps_since_val": self._steps_since_val,
            "model_state_dict": _to_cpu_tree(self.model.state_dict()),
            "optimizer_state_dict": _to_cpu_tree(self.optimizer.state_dict()),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            "scaler_state_dict": self.scaler.state_dict() if self.scaler is not None else None,
            "callback_states": cb_states,
            "rng_state": get_rng_state(),
            "metrics": dict(metrics or {}),
            "config": run_config,
        }

    def load_checkpoint(self, checkpoint_path: str, weights_only: bool = False) -> int:
        """加载断点；统一先读入 CPU 再迁回目标设备，兼容 PyTorch 1.12/2.x 与 MPS/CUDA/CPU。"""
        try:
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(checkpoint_path, map_location="cpu")
        assert self.model is not None
        if not weights_only and ckpt.get("epoch_complete") is not True:
            raise ValueError("续训需要完整 Epoch 结束时保存的 last.pt，当前断点仅可加载权重")
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        if weights_only:
            return 0
        if self.optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            _move_optimizer_state(self.optimizer, self.device)
        if self.scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if self.scaler is not None and ckpt.get("scaler_state_dict") is not None:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])

        self.current_epoch = int(ckpt.get("epoch", 0))
        self.global_step = int(ckpt.get("global_step", 0))
        self.samples_seen = int(ckpt.get("samples_seen", 0))
        self.skipped_steps = ckpt.get("skipped_steps", 0)
        self._samples_since_val = ckpt.get("samples_since_val", 0)
        self._steps_since_val = ckpt.get("steps_since_val", 0)
        cb_states = ckpt.get("callback_states") or {}
        for idx, cb in enumerate(self.callbacks):
            key = f"{idx}:{cb.__class__.__name__}"
            if key in cb_states:
                cb.load_state_dict(cb_states[key])
        if ckpt.get("rng_state") is not None:
            set_rng_state(ckpt["rng_state"])
        self.log_message(
            f"[Resume] 已从 {checkpoint_path} 恢复：epoch={self.current_epoch}, "
            f"global_step={self.global_step}, samples_seen={self.samples_seen}"
        )
        return self.current_epoch + 1

    def _optimizer_step(self, window_weight_sum: float) -> Optional[float]:
        """返回裁剪前的梯度范数。零权重窗口和 AMP 溢出不更新，返回 None。"""
        assert self.model is not None and self.optimizer is not None
        location = f"epoch={self.current_epoch}, global_step={self.global_step}, samples_seen={self.samples_seen}"
        if window_weight_sum == 0:
            self.optimizer.zero_grad(set_to_none=True)
            self.log_message(f"[Skip] 窗口权重和为零，跳过更新 ({location})")
            return None
        if not math.isfinite(window_weight_sum) or window_weight_sum < 0:
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(f"无效的窗口权重和 ({location}): {window_weight_sum}")
        use_scaler = self.scaler is not None and self.scaler.is_enabled()
        if use_scaler:
            self.scaler.unscale_(self.optimizer)

        denom = max(float(window_weight_sum), 1e-12)
        for param in self.model.parameters():
            if param.grad is not None:
                param.grad.div_(denom)

        grad_norm = 0.0
        clip_norm = self.config.trainer.grad_clip_norm
        if clip_norm is not None:
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=clip_norm)
            )
        else:
            sq = 0.0
            for param in self.model.parameters():
                if param.grad is not None:
                    sq += float(param.grad.detach().to(self._compute_dtype).norm(2).item() ** 2)
            grad_norm = math.sqrt(sq)

        if not math.isfinite(grad_norm):
            self.optimizer.zero_grad(set_to_none=True)
            if use_scaler:
                # unscale_ 已记录溢出。若归一化或范数计算才发生溢出，不能依赖 step 自动拦截。
                self.scaler.update()
                self.log_message(f"[AMP] 非有限梯度范数，跳过更新 ({location}): {grad_norm}")
                return None
            raise FloatingPointError(f"检测到非有限梯度范数 ({location}): {grad_norm}")

        if use_scaler:
            scale_before = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scaler.get_scale() < scale_before:
                self.optimizer.zero_grad(set_to_none=True)
                self.log_message(f"[AMP] 梯度溢出，跳过更新 ({location})")
                return None
        else:
            self.optimizer.step()

        self.optimizer.zero_grad(set_to_none=True)
        if self.scheduler is not None and self.scheduler_interval == "step":
            self.scheduler.step()
        return grad_norm

    def _estimate_steps_per_epoch(
        self, train_loader: DataLoader, datamodule: BaseDataModule
    ) -> Optional[int]:
        """优先使用加载器长度。无长度流按均匀分片估算，每个 worker 独立组批。"""
        try:
            batches_per_epoch = len(train_loader)
        except TypeError:
            samples = getattr(datamodule, "train_samples", None)
            if samples is None:
                samples = self.config.data.train_samples
            if samples is None:
                return None
            if type(samples) is not int or samples < 1:
                raise ValueError("train_samples 必须为正整数")
            size = train_loader.batch_size
            if size is None:
                raise ValueError("无法根据 train_samples 推算自定义组批步数，请提供 train_loader 长度")
            workers = max(1, train_loader.num_workers)
            base, extra = divmod(samples, workers)
            padding = 0 if train_loader.drop_last else size - 1
            batches_per_epoch = sum(
                (base + int(i < extra) + padding) // size for i in range(workers)
            )
            self.log_message(
                f"[Plan] train_samples={samples} batch_size={size} workers={workers} "
                f"drop_last={train_loader.drop_last} 按均匀分片估算"
            )
        accum = self.config.trainer.grad_accum_steps
        return (batches_per_epoch + accum - 1) // accum

    def prepare_data(self, datamodule: BaseDataModule) -> tuple[DataLoader, Optional[DataLoader]]:
        """构建加载器，估算调度器所需的更新步数。"""
        datamodule.setup("fit")
        train_loader = datamodule.train_dataloader()
        val_loader = datamodule.val_dataloader()
        self._train_eval_loader = self._train_eval_factory = None
        self.last_train_eval_metrics = {}
        if self.config.trainer.train_eval_enabled and val_loader is not None:
            # 流式任务可使用第一轮读取期间生成的索引，避免在训练前额外扫描。
            self._train_eval_factory = partial(
                datamodule.train_eval_dataloader, train_loader,
                sample_size=self.config.data.train_eval_samples, seed=self.config.experiment.seed,
            )

        self._train_samples = getattr(datamodule, "train_samples", None) or self.config.data.train_samples
        self.steps_per_epoch = self._estimate_steps_per_epoch(train_loader, datamodule)
        self.total_steps = (
            self.steps_per_epoch * self.config.trainer.max_epochs
            if self.steps_per_epoch is not None else None
        )
        self.log_message(f"[Plan] steps_per_epoch={self.steps_per_epoch} total_steps={self.total_steps}")
        return train_loader, val_loader

    def prepare_model(self, model: BaseModule) -> None:
        """按训练计划初始化模型和优化器，供后续恢复断点。"""
        self.model = model.to(device=self.device, dtype=self._compute_dtype)
        self.optimizer, self.scheduler, self.scheduler_interval = self.model.configure_optimizers(
            self.config.optim, total_steps=self.total_steps
        )
        use_fp16_scaler = self._amp_enabled and self._amp_dtype == torch.float16
        self.scaler = self._make_grad_scaler(enabled=use_fp16_scaler)

    def fit(self, model: BaseModule, datamodule: BaseDataModule) -> Dict[str, float]:
        """执行完整训练流程；返回最近一次验证指标字典。"""
        train_loader, val_loader = self.prepare_data(datamodule)
        self.prepare_model(model)

        start_epoch = 0
        if self.config.trainer.resume_from:
            start_epoch = self.load_checkpoint(self.config.trainer.resume_from)

        self.should_stop = False
        self._dispatch("on_fit_start", self, self.model)
        self.log_message(
            f"[Fit] experiment={self.config.experiment.name} | run_dir={self.run.root} | "
            f"device={self.device} | precision={self.config.trainer.precision}"
        )

        try:
            for epoch in range(start_epoch, self.config.trainer.max_epochs):
                if self.should_stop:
                    break
                self.fit_epoch(epoch, train_loader, val_loader)
        finally:
            # 训练退出后释放常驻评估 worker 和未触发的工厂持有的训练加载器。
            self._train_eval_loader = self._train_eval_factory = None

        self._dispatch("on_fit_end", self, self.model)
        return dict(self.last_val_metrics)

    def _finish_accumulation_window(self, weight_sum: float, weighted_loss: float) -> bool:
        """提交一个窗口，返回成功更新后是否已达到验证间隔。"""
        grad_norm = self._optimizer_step(weight_sum)
        if grad_norm is None:
            self.skipped_steps += 1
            return False

        self.global_step += 1
        self._steps_since_val += 1
        tcfg = self.config.trainer
        if self.global_step % tcfg.log_every_n_steps == 0:
            self._dispatch(
                "on_train_step_end",
                self,
                self.model,
                {
                    "train/loss": weighted_loss / max(weight_sum, 1e-12),
                    "train/lr": float(self.optimizer.param_groups[0]["lr"]),
                    "train/grad_norm": grad_norm,
                },
            )

        return (
            tcfg.val_interval_samples is not None
            and self._samples_since_val >= tcfg.val_interval_samples
        ) or (
            tcfg.val_interval_steps is not None
            and self._steps_since_val >= tcfg.val_interval_steps
        )

    def _progress(self, loader, stage: str) -> SampleProgress:
        cfg = self.config.trainer
        if stage == "train":
            label = f"Epoch {self.current_epoch + 1}/{cfg.max_epochs}"
            estimate = self._train_samples
        elif stage == "train_eval":
            label, estimate = "Train Eval", self.config.data.train_eval_samples
        else:
            label = "Validation" if stage == "val" else "Test"
            estimate = self.config.data.val_samples if stage == "val" else None
        return SampleProgress(
            desc=label, total=sample_total(loader, estimate),
            mininterval=cfg.progress_refresh_seconds,
            # None 让 tqdm 自动识别非交互终端。
            disable=None if self.verbose and cfg.enable_progress_bar else True,
        )

    def _run_train_eval(self) -> Dict[str, float]:
        if self._train_eval_factory is None and self._train_eval_loader is None:
            return {}
        # 额外创建迭代器或执行用户代码不能改变后续洗牌和 dropout 的随机序列。
        state = get_rng_state()
        try:
            if self._train_eval_factory is not None:
                self._train_eval_loader = self._train_eval_factory()
                self._train_eval_factory = None
                size = self.config.data.train_eval_samples
                if self._train_eval_loader is None:
                    self.log_message(
                        f"[Train Eval] 跳过：需要多于 {size} 条训练样本且支持固定子集抽样，"
                        "流式或自定义采样任务请实现 train_eval_dataloader。"
                    )
                    return {}
                self.log_message(f"[Train Eval] 固定子集 samples={size} seed={self.config.experiment.seed}")
            return self._run_eval(self._train_eval_loader, prefix="train_eval")
        finally:
            set_rng_state(state)

    def _run_fit_validation(self, val_loader: DataLoader) -> None:
        self.last_train_eval_metrics = self._run_train_eval()
        self.last_val_metrics = self._run_eval(val_loader, prefix="val")
        # 一次验证只触发一次日志、选模和早停；fit 的返回值仍只包含验证集指标。
        metrics = {**self.last_train_eval_metrics, **self.last_val_metrics}
        self._dispatch("on_validation_end", self, self.model, metrics)
        self._samples_since_val = 0
        self._steps_since_val = 0

    def fit_epoch(
        self, epoch: int, train_loader: DataLoader, val_loader: Optional[DataLoader]
    ) -> None:
        """训练一轮，按窗口和轮末条件验证，并标记迭代器是否自然耗尽。"""
        assert self.model is not None and self.optimizer is not None
        tcfg = self.config.trainer
        pin_non_blocking = bool(self.config.data.pin_memory and self.device.type == "cuda")

        self.current_epoch = epoch
        self.epoch_complete = False
        set_epoch = getattr(getattr(train_loader, "dataset", None), "set_epoch", None)
        if callable(set_epoch):
            set_epoch(epoch)
        self._dispatch("on_train_epoch_start", self, self.model, epoch)
        reset_peak_memory(self.device)
        epoch_start = time.perf_counter()

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        accum_count = 0
        window_weight_sum = 0.0
        window_loss_weighted = 0.0
        epoch_weight_sum = 0.0
        epoch_loss_weighted = 0.0
        epoch_samples = 0
        epoch_start_step = self.global_step
        validated_at_epoch_end = False
        epoch_exhausted = False

        with self._progress(train_loader, "train") as progress:
            for batch in train_loader:
                if not isinstance(batch, Batch):
                    raise TypeError(f"DataLoader 必须产出 Batch 对象，当前: {type(batch)}")
                batch = self._move_batch(batch, pin_non_blocking)

                with self._autocast():
                    step_out = self.model.training_step(batch)
                    loss = step_out["loss"]
                    weight_sum = step_out["weight_sum"]

                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"检测到非有限训练损失 (epoch={epoch}, step={self.global_step}): {loss.item()}"
                    )

                # 按实际样本权重求和反传，确保跨微批/尾批的梯度累积与合并大 batch 数学等价
                weighted_loss_sum = loss * weight_sum
                if self.scaler.is_enabled():
                    self.scaler.scale(weighted_loss_sum).backward()
                else:
                    weighted_loss_sum.backward()

                w_val = float(weight_sum.detach().item())
                l_val = float(loss.detach().item())
                bs = batch.batch_size

                accum_count += 1
                window_weight_sum += w_val
                window_loss_weighted += l_val * w_val
                epoch_weight_sum += w_val
                epoch_loss_weighted += l_val * w_val
                epoch_samples += bs
                self.samples_seen += bs
                self._samples_since_val += bs
                progress.update(bs)
                validated_at_epoch_end = False

                if accum_count >= tcfg.grad_accum_steps:
                    validation_due = self._finish_accumulation_window(
                        window_weight_sum, window_loss_weighted
                    )
                    accum_count = 0
                    window_weight_sum = 0.0
                    window_loss_weighted = 0.0
                    if val_loader is not None and validation_due:
                        with progress.paused():
                            self._run_fit_validation(val_loader)
                        validated_at_epoch_end = True
                        self.model.train()
                        if self.should_stop:
                            break
            else:
                # 只有迭代器自然耗尽才能进入完整轮次的保存流程。
                epoch_exhausted = True

        # 处理 epoch 末尾不足 grad_accum_steps 的尾批
        tail_validation_due = False
        if accum_count > 0 and not self.should_stop:
            tail_validation_due = self._finish_accumulation_window(
                window_weight_sum, window_loss_weighted
            )

        if (self.scheduler is not None and self.scheduler_interval == "epoch"
                and self.global_step > epoch_start_step):
            self.scheduler.step()

        elapsed = max(time.perf_counter() - epoch_start, 1e-6)
        epoch_metrics: Dict[str, float] = {
            "train/epoch_loss": epoch_loss_weighted / max(epoch_weight_sum, 1e-12),
            "train/samples_per_sec": epoch_samples / elapsed,
            "train/lr": float(self.optimizer.param_groups[0]["lr"]),
        }
        peak_mem = get_peak_memory_mb(self.device)
        if peak_mem is not None:
            epoch_metrics["train/peak_mem_mb"] = peak_mem

        # 尾批和轮末同时达到验证条件时只验证一次。
        epoch_validation_due = (
            tcfg.val_interval_epochs is not None
            and (epoch + 1) % tcfg.val_interval_epochs == 0
        )
        if (
            val_loader is not None
            and not self.should_stop
            and not validated_at_epoch_end
            and (tail_validation_due or epoch_validation_due)
        ):
            self._run_fit_validation(val_loader)

        self.epoch_complete = epoch_exhausted
        self._dispatch("on_train_epoch_end", self, self.model, epoch, epoch_metrics)

    @torch.no_grad()
    def _run_eval(self, loader: DataLoader, prefix: str = "val") -> Dict[str, float]:
        assert self.model is not None
        self.model.eval()
        self.evaluator.reset()
        pin_non_blocking = bool(self.config.data.pin_memory and self.device.type == "cuda")

        total_loss_weighted = 0.0
        total_weight = 0.0
        total_samples = 0
        expected = self.config.data.train_eval_samples if prefix == "train_eval" else None
        start_time = time.perf_counter()

        with self._progress(loader, prefix) as progress:
            for batch in loader:
                if not isinstance(batch, Batch):
                    raise TypeError(f"评估 DataLoader 必须产出 Batch 对象，当前: {type(batch)}")
                if expected is not None and total_samples + batch.batch_size > expected:
                    raise ValueError(f"train_eval 超过固定抽样条数 {expected}，请检查 train_eval_dataloader")
                batch = self._move_batch(batch, pin_non_blocking)
                with self._autocast():
                    out = self.model.validation_step(batch)
                w_val = float(out["weight_sum"].detach().item())
                l_val = float(out["loss"].detach().item())
                total_loss_weighted += l_val * w_val
                total_weight += w_val
                total_samples += batch.batch_size
                if batch.targets is not None and "preds" in out:
                    self.evaluator.update(
                        targets=batch.targets,
                        scores=out["preds"],
                        weights=batch.weights,
                        meta=batch.meta,
                    )
                progress.update(batch.batch_size)

        if expected is not None and total_samples != expected:
            raise ValueError(f"train_eval 应有 {expected} 条，实际读取 {total_samples} 条")
        elapsed = max(time.perf_counter() - start_time, 1e-6)
        metrics: Dict[str, float] = {
            f"{prefix}/samples": total_samples,
            f"{prefix}/loss": total_loss_weighted / max(total_weight, 1e-12),
            f"{prefix}/samples_per_sec": total_samples / elapsed,
        }
        metrics.update(self.evaluator.compute(prefix=prefix))
        return metrics

    def validate(
        self,
        model: BaseModule,
        datamodule: BaseDataModule,
        checkpoint_path: Optional[str] = None,
        stage: str = "val",
    ) -> Dict[str, float]:
        """独立验证或测试入口（stage 可为 'val' 或 'test'）。"""
        datamodule.setup("test" if stage == "test" else "validate")
        loader = datamodule.test_dataloader() if stage == "test" else datamodule.val_dataloader()
        if loader is None:
            raise ValueError(f"DataModule 未提供 {stage}_dataloader()")
        self.model = model.to(device=self.device, dtype=self._compute_dtype)
        if checkpoint_path is not None:
            self.load_checkpoint(checkpoint_path, weights_only=True)
        return self._run_eval(loader, prefix=stage)

    @torch.no_grad()
    def predict(
        self,
        model: BaseModule,
        loader: DataLoader,
        checkpoint_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """对无标签或带标签 DataLoader 输出连续预测分数与旁路 meta。"""
        self.model = model.to(device=self.device, dtype=self._compute_dtype)
        if checkpoint_path is not None:
            self.load_checkpoint(checkpoint_path, weights_only=True)
        self.model.eval()
        pin_non_blocking = bool(self.config.data.pin_memory and self.device.type == "cuda")

        preds_list: List[torch.Tensor] = []
        meta_list: List[Dict[str, Any]] = []
        for batch in loader:
            if not isinstance(batch, Batch):
                raise TypeError(f"推理 DataLoader 必须产出 Batch 对象，当前: {type(batch)}")
            batch = self._move_batch(batch, pin_non_blocking)
            with self._autocast():
                out = self.model.predict_step(batch)
            preds_list.append(out["preds"].detach().to(device="cpu", dtype=self._compute_dtype))
            if batch.meta is not None:
                meta_list.extend(batch.meta)
        preds = torch.cat(preds_list, dim=0) if preds_list else torch.empty(0, dtype=self._compute_dtype)
        return {"preds": preds, "meta": meta_list}

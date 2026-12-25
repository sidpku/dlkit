"""从配置组装任务，训练流程由 Trainer 管理。"""

from dlkit.config import parse_cli_config
from dlkit.core import Trainer

from .data import SequenceDataModule
from .model import MeanClassifier


def main(argv=None) -> None:
    cfg, _ = parse_cli_config(argv, description="合成序列二分类")
    if cfg.model.name != "mean":
        raise ValueError("本示例仅支持 model.name=mean")
    data = SequenceDataModule(
        train_samples=cfg.data.train_samples,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        seed=cfg.experiment.seed,
        **cfg.data.params,
    )
    trainer = Trainer(cfg)  # 在模型初始化前设置随机种子
    model = MeanClassifier(**cfg.model.params)
    trainer.fit(model, data)


if __name__ == "__main__":
    main()

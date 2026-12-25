# dlkit

dlkit 是面向二分类建模的 PyTorch 训练框架。任务代码负责读取数据、构建批次和定义模型，框架负责训练、验证、加权指标、早停和断点续训。

[离线使用指南](docs/使用指南.html) · [变长序列示例](examples/README.md) · [示例配置](examples/sequence_binary/configs/base.yaml)

## 运行第一个任务

在包含 `pyproject.toml` 的仓库根目录运行。使用 Python 3.12，依赖 PyTorch、NumPy 和 PyYAML。本地开发使用 Conda 环境 `fico`。

```sh
conda activate fico
python -m pip install -e .
python -m examples.sequence_binary.train --config examples/sequence_binary/configs/base.yaml
```

示例用 CPU 训练一轮，样本在内存中生成。默认配置下，65 条训练样本分为 5 批，每 2 批更新一次，含尾批共更新 3 次。检查 `runs/sequence_binary/<运行目录>/checkpoints/` 中的 `best.pt` 和 `last.pt`。再次运行时可在命令末尾追加 `--override trainer.max_epochs=3 optim.lr=0.003`。

## 在自己的项目中使用

开发时使用上面的可编辑安装，修改源码后在新进程中生效。需要普通安装时，在仓库根目录执行 `python -m pip install .`。启用 TensorBoard 日志时可安装 `python -m pip install ".[tensorboard]"`。

```python
from dlkit import BaseDataModule, Batch, BinaryClassificationModule, Trainer
from dlkit.utils import read_pickle, write_pickle
```

- **离线开发**　已备齐依赖、setuptools 和 wheel 时，执行 `python -m pip install -e . --no-index --no-deps --no-build-isolation`。
- **直接复制源码**　将内层 [dlkit/](dlkit/) 复制到业务项目中，与 `tasks/` 并排放置。从业务项目根目录启动训练。运行环境仍需安装上述运行时依赖。
- **创建新任务**　复制 [examples/sequence_binary/](examples/sequence_binary/) 到自己的任务包，按[示例说明](examples/README.md)替换数据解析、组批与模型。示例和文档随源码仓库提供，安装的 wheel 只包含框架。

## 导航

| 位置 | 内容 |
| --- | --- |
| [dlkit/core/](dlkit/core/) | Batch、DataModule、模型基类和 Trainer |
| [dlkit/config/](dlkit/config/) | YAML 配置、参数校验与命令行覆写 |
| [dlkit/metrics/](dlkit/metrics/) | 加权 AUC、KS、AP 和 LogLoss |
| [dlkit/optim/](dlkit/optim/) | 优化器与学习率调度 |
| [dlkit/callbacks/](dlkit/callbacks/) | 日志、早停、检查点 |
| [dlkit/utils/](dlkit/utils/) | Pickle 流式读写、随机种子和实验目录 |
| [docs/使用指南.html](docs/使用指南.html) | 用浏览器打开本地文件，按章节查阅任务开发、缓存、配置与评估示例 |
| [tests/](tests/) | 框架测试与示例端到端测试 |

## 验证

在仓库根目录执行以下命令。实际锁页内存测试需要 CUDA，无 CUDA 时自动跳过。

```sh
python -m unittest discover -s tests -v
```

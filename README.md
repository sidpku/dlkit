# dlkit

dlkit 是面向二分类建模的 PyTorch 训练框架。任务代码负责读取数据、构建批次和定义模型，框架负责训练、验证、加权指标、早停和断点续训。

[离线使用指南](docs/使用指南.html) · [变长序列示例](examples/README.md) · [示例配置](examples/sequence_binary/configs/base.yaml)

## 运行第一个任务

在包含 `pyproject.toml` 的仓库根目录运行。使用 Python 3.12，依赖 PyTorch、NumPy、PyYAML 和 tqdm（>=4.66）。本地开发使用 Conda 环境 `fico`。

```sh
conda activate fico
python -m pip install -e .
python -m examples.sequence_binary.train --config examples/sequence_binary/configs/base.yaml
```

示例用 CPU 训练一轮，样本在内存中生成。默认配置下，65 条训练样本分为 5 批，每 2 批更新一次，含尾批共更新 3 次。检查 `runs/sequence_binary/<运行目录>/checkpoints/` 中的 `best.pt` 和 `last.pt`。再次运行时可在命令末尾追加 `--override trainer.max_epochs=3 optim.lr=0.003`。

## 双精度

使用 `--override trainer.precision=fp64` 在 CPU 或 CUDA 上启用双精度。Trainer 在构建优化器前转换模型，迁移批次时只转换浮点张量。AMP 和梯度缩放关闭。预测返回 CPU float64。显式选择 MPS 时会报错，自动设备选择若仅有 MPS 则使用 CPU。

自定义 Batch 覆盖 `to()` 时需接收并透传 `dtype`。自定义模型和损失中避免强制调用 `.float()`。数据在读入阶段已经舍入的精度无法恢复。

## 训练和验证进度

交互式终端默认显示 tqdm 进度条，按实际处理的样本数更新。默认设置为 `trainer.enable_progress_bar=true` 和 `trainer.progress_refresh_seconds=1.0`，YAML 可省略两项。刷新间隔是两次常规刷新之间的最短秒数。设置 `verbose=False`、关闭进度条或将标准错误重定向到文件时，不绘制进度条。

进度条优先使用采样器长度。无长度的流式加载器可用 `data.train_samples` 和 `data.val_samples` 提供每轮训练和每次验证的样本数。未提供总数时只显示已处理样本、用时和速度。验证样本数只影响显示，训练样本数也参与原有的调度步数估算。ETA 只估算当前阶段剩余时间，轮中验证期间暂停训练进度计时。

`trainer.log_every_n_steps` 仍按成功的优化器更新次数控制 loss、学习率和梯度范数日志。梯度累积或 AMP 跳过更新时样本进度继续推进。动态进度条不会写入 `train.log`。

## 固定训练子集评估

`trainer.train_eval_enabled` 默认开启。每次训练触发验证时，先用当前模型在固定训练子集上推理，再评估验证集。两者共用 `val_interval_epochs`、`val_interval_steps`、`val_interval_samples` 和相同的评估配置。独立调用 `validate()` 或 `predict()` 不触发训练子集评估。

- `data.train_eval_samples` 默认为 50000。对普通可索引数据集，框架按 `experiment.seed` 从训练集中无放回抽取固定索引，保留尾批。训练集条数小于或等于抽样数时会提示并跳过。可用 `--override trainer.train_eval_enabled=false` 关闭。
- 流式数据、特殊采样器或随机增强任务可重写 `train_eval_dataloader(self, train_loader, *, sample_size, seed)`，返回一个能重复迭代、恰好包含指定条数的独立加载器。应使用固定样本和验证时的预处理。返回 `None` 表示跳过。框架在首次验证前调用一次，检查每次评估的实际条数。
- `train/epoch_loss` 汇总一轮中不同更新步的训练损失。用 `train_eval/loss`、`train_eval/auc` 等对比同一步的 `val/*`。两组指标写入同一条验证记录和 TensorBoard（启用时），验证回调只执行一次。默认按 `val/auc` 选模和早停。`fit()` 仍返回验证集指标，最近一次训练子集结果见 `trainer.last_train_eval_metrics`。

## 在自己的项目中使用

开发时使用上面的可编辑安装，修改源码后在新进程中生效。需要普通安装时，在仓库根目录执行 `python -m pip install .`。启用 TensorBoard 日志时可安装 `python -m pip install ".[tensorboard]"`。

```python
from dlkit import BaseDataModule, Batch, BinaryClassificationModule, Trainer
from dlkit.utils import read_pickle, write_pickle
```

- **离线开发**　已备齐依赖、setuptools 和 wheel 时，执行 `python -m pip install -e . --no-index --no-deps --no-build-isolation`。
- **直接复制源码**　将内层 [dlkit/](dlkit/) 复制到业务项目中，与 `tasks/` 并排放置。从业务项目根目录启动训练。运行环境仍需安装上述运行时依赖。
- **创建新任务**　复制 [examples/sequence_binary/](examples/sequence_binary/) 到自己的任务包，按[示例说明](examples/README.md)替换数据解析、组批与模型。示例和文档随源码仓库提供，安装的 wheel 只包含框架。

## 二维矩阵与稀疏字典互转

```python
import numpy as np
from dlkit.utils import dense_to_sparse, sparse_to_dense

x = np.array([[0, 3, 2], [0, 0, 0]], dtype=np.float32)
coo = dense_to_sparse(x)
np.testing.assert_array_equal(sparse_to_dense(coo), x)

for mode in ("csr", "csc"):
    compressed = dense_to_sparse(x, mode=mode)
    np.testing.assert_array_equal(sparse_to_dense(compressed, mode=mode), x)
```

两个函数默认使用 COO，模式名不区分大小写。稀疏字典包含原矩阵的 `shape` 元组和以下一维 NumPy 数组。

| 模式 | 字段 | 含义 |
| --- | --- | --- |
| COO | `row`、`column`、`value` | 行号、列号、值 |
| CSR | `indptr`、`indices`、`data` | 行指针、列号、值 |
| CSC | `indptr`、`indices`、`data` | 列指针、行号、值 |

索引从 0 开始。转换时仅存非零元素，保留值的 dtype 和空行、空列的位置。还原时也可传入列表，值类型由 NumPy 推断。越界、重复坐标和无效指针会触发 `ValueError`。CSR 和 CSC 字段相同，保存时请同时记录模式，还原时传入相同的 `mode`。

### 批量还原的可选加速

默认使用 NumPy。反复还原同类型矩阵时，可执行 `python -m pip install ".[sparse]"` 安装 Numba，然后显式指定后端。

```python
csr = dense_to_sparse(x, mode="csr")
restored = sparse_to_dense(csr, mode="csr", backend="numba")
```

Numba 在首次使用时加载并编译，短任务可直接用默认后端。加速路径要求两组索引同为 int32 或同为 int64，值为 float32、float64、int32 或 int64。COO 按行、列排序，CSR 和 CSC 的每段索引升序。`dense_to_sparse` 生成的索引满足排序要求。乱序或其他类型由 NumPy 处理，两条路径都会检查重复坐标和边界。

### 复现基准

在仓库根目录使用装有 SciPy 的环境运行 [基准脚本](tests/benchmark_sparse.py)。第二条命令还需要 Numba。输出目录必须是新目录。

```sh
python tests/benchmark_sparse.py outputs/numpy
python tests/benchmark_sparse.py outputs/numba --backend numba
```

脚本先校验合成样本的索引、值和还原结果，再测预热后的单次耗时和分配峰值。输出包含环境信息、逐轮耗时和汇总 CSV。还原分别比较预建的 SciPy 对象和从同一字典构造 SciPy 对象再还原两种情况。峰值只含 tracemalloc 可追踪的新增分配，不含输入及进程常驻内存。

## 导航

| 位置 | 内容 |
| --- | --- |
| [dlkit/core/](dlkit/core/) | Batch、DataModule、模型基类和 Trainer |
| [dlkit/config/](dlkit/config/) | YAML 配置、参数校验与命令行覆写 |
| [dlkit/metrics/](dlkit/metrics/) | 加权 AUC、KS、AP 和 LogLoss |
| [dlkit/optim/](dlkit/optim/) | 优化器与学习率调度 |
| [dlkit/callbacks/](dlkit/callbacks/) | 日志、早停、检查点 |
| [dlkit/utils/](dlkit/utils/) | 稀疏矩阵转换、Pickle 流式读写、随机种子和实验目录 |
| [docs/使用指南.html](docs/使用指南.html) | 用浏览器打开本地文件，按章节查阅任务开发、缓存、配置与评估示例 |
| [tests/](tests/) | 框架测试与示例端到端测试 |

## 验证

在仓库根目录执行以下命令。实际锁页内存测试需要 CUDA，无 CUDA 时自动跳过。

```sh
python -m unittest discover -s tests -v
```

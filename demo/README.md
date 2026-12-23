# dlkit 任务开发指南

[sequence_binary](sequence_binary/) 演示如何把变长序列接入 dlkit。每条样本包含一串随机数、一个二分类标签和一个正权重。序列总和大于零时标签为 1，空序列的标签为 0。所有数据在内存中生成，无需下载文件。

## 运行第一个任务

使用 Python 3.12、PyTorch、NumPy 和 PyYAML。仓库目录名应为 `dlkit`。在仓库的**上一级目录**执行以下命令，确保 Python 可以导入本地包。

```sh
python -m dlkit.demo.sequence_binary.train --config dlkit/demo/sequence_binary/configs/base.yaml
python -m unittest discover -s dlkit/tests -p "test_demo_sequence.py" -v
```

[默认配置](sequence_binary/configs/base.yaml) 在 CPU 上运行一轮。65 条训练样本按每批 16 条分成 5 批，每 2 批更新一次，最后 1 批单独更新。日志应显示 3 次更新，随后用 32 条样本验证。检查 `runs/sequence_binary/<运行目录>/checkpoints/` 下的 `best.pt` 和 `last.pt`。

要试验超参数，在训练命令末尾追加 `--override trainer.max_epochs=3 optim.lr=0.003`。训练产物写入启动目录下的 `runs/`。

## 任务如何分层

每个示例独立成包。阅读代码时，从 [train.py](sequence_binary/train.py) 看对象如何组装，再按下面的顺序跟踪一条样本。

| 模块 | 职责 | 接入自己的任务时 |
| --- | --- | --- |
| [schema.py](sequence_binary/schema.py) | 定义原始记录 Record 和解析结果 Sample | 写清字段类型、时间顺序、缺失值和标签语义 |
| [dataset.py](sequence_binary/dataset.py) | 产生记录，按 worker 分片，训练时按轮洗牌 | 替换生成器，保持训练与验证数据独立 |
| [preprocessing.py](sequence_binary/preprocessing.py) | 校验单条记录，转换为 CPU 张量 | 在这里处理编码、单位和时间对齐 |
| [collate.py](sequence_binary/collate.py) | 逐条解析，按批补齐，生成掩码和 Batch | 新增输入时同步更新模型及形状测试 |
| [data.py](sequence_binary/data.py) | 通过 BaseDataModule 组装数据集和 DataLoader | 由 Trainer 调用 setup，允许重复初始化 |
| [model.py](sequence_binary/model.py) | 对有效位置取均值，用小型网络输出 logits | 替换编码器时保留批次维度和掩码语义 |
| [train.py](sequence_binary/train.py) | 解析 YAML 和命令行参数，创建 Trainer、模型并调用 fit | 先创建 Trainer 设定种子，再初始化模型。复用框架的优化、验证和检查点逻辑 |

## 批次约定

B 表示当前批的样本数，T 是本批最长序列的长度，最小为 1。

| 字段 | 类型和形状 | 含义 |
| --- | --- | --- |
| `inputs["values"]` | float32 [B, T] | 按时间从早到晚排列，右侧补零 |
| `inputs["mask"]` | bool [B, T] | True 表示有效位置，真实零值也有效 |
| `targets` | float32 [B] | 取值为 0 或 1 |
| `weights` | float32 [B] 或 None | 有限非负权重。等权任务可直接传 None |
| `meta` | 长度为 B 的字典列表或 None | 仅存放允许保留的辅助信息，本例省略 |

空序列的掩码全为 False，均值按 0 处理。均值模型忽略次序，适合先验证数据流。需要建模时间顺序时，可在模型中引入位置编码，并单独测试全空输入。

继承 `BinaryClassificationModule` 时，`forward(inputs)` 返回形状为 [B] 的 logits。用 `squeeze(-1)` 保留单样本批次。框架处理加权损失、梯度累积和预测时的 sigmoid。

## 新任务自检

1. 将 `sequence_binary/` 复制为新的任务包，保留包内相对导入，修改实验名、模型名和配置。框架参数放在对应配置节，任务专用参数放在 `data.params` 或 `model.params`。
2. 先划分训练集和验证集。时序任务只使用预测时已知的信息，归一化等统计量只在训练集上拟合。
3. 流式读取时，`data.train_samples` 填写每轮分片前的训练样本总数。验证集保持稳定。示例按 worker 划分索引后在各自分片内洗牌，适合小规模合成数据。大文件可改为分片读取和有限缓冲区洗牌。若启用常驻 worker，需同步轮次到各进程。
4. 参考[自动化测试](../tests/test_demo_sequence.py)，覆盖非法输入、真实零值、空历史、单样本尾批、洗牌前后样本一致性，以及一次训练和检查点写入。
5. 公开示例仅使用合成数据和通用命名。逐项检查代码、注释、配置、测试和文档，移除业务变量名、数据源编号、内部路径及标识映射。不要提交原始数据、日志或模型文件。新增配置和文档时用 `git status --short -uall` 确认文件可被跟踪。

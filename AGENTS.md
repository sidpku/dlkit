# dlkit 项目协作指南

本地 Python 开发、训练和测试统一使用 Conda 环境 `fico`（Python 3.12）。若环境或依赖缺失，报告缺失项，不自动切换环境或遍历其他解释器。

在含 `pyproject.toml` 的仓库根目录运行测试。框架源码在 `dlkit/`，可运行示例在 `examples/`，离线指南在 `docs/使用指南.html`。

```sh
conda activate fico
python -m unittest discover -s tests
```

本机 PowerShell 未初始化 Conda 时，可在同一目录直接运行以下命令。

```powershell
& "$HOME\.conda\envs\fico\python.exe" -m unittest discover -s tests
```

## 训练与生产输入规则

1. DataModule 向模型提供的 `Batch.inputs` 与生产模型输入保持一致，包括字段名、形状、类型、编码和数值口径。CPU 负责读取、校验、格式转换和组批。标签、样本权重和元信息独立传递。
2. 模型内部所有固定的数值特征工程统一封装为独立的 `FeatureProcessor(nn.Module)`，由模型注册为子模块，跟随模型设备。
3. 所有生产推理必需的数值计算都必须经过 `forward()` 调用。Trainer 只负责设备迁移与调度，不设置 `transform_batch()`。导出概率时由推理入口的 `forward()` 包含 Sigmoid，训练入口仍输出 logits。

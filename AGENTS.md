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

## 文档示例与隐私

用户指南、测试说明和协作指引统一使用虚构示例。不要写入数据源编号、内部任务名、现场路径、真实样本量、业务字段组合或可识别的矩阵维度。修改示例后同步核对公式、表格、日志和配置。

## Windows 临时缓存测试与 WinError 32

- 负向测试在临时目录中生成缓存时，将 `assertRaisesRegex` 放在 `TemporaryDirectory` 内部，仅包住预期抛错的调用。先捕获异常，再清理临时目录。
- 异常回溯可能保留 DataLoader 迭代器，即使 `num_workers=0`，未读完的缓存仍可能打开。macOS 通常允许移除目录项，Windows 可能在 `os.unlink` 处抛出 `PermissionError: [WinError 32]`，掩盖原始异常。
- 排查时先读异常链末尾，核对占用路径和句柄生命周期。检查是否仍有代码引用迭代器，使用上下文管理器关闭文件。避免忽略清理异常或放宽数据校验。
- 分别覆盖训练和验证中途抛出预期异常的情况，断言异常类型与关键信息，确认临时目录能够删除。在非 Windows 环境可额外检查清理前文件句柄是否已关闭。

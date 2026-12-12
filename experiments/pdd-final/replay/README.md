# PDD-3 正式五窗 CPU 复算

四份新增 NPZ 仅保存九块 S3 原生语义的无损稠密解码及历史道路约束区域 `road`。000609 使用仓库已有的完整样例包。真实 S1、生成 S2、GT、有效域、覆盖和最终融合卷均从仓库现有无损资源读取。原始 TXT、块坐标、输入和预期输出的 SHA-256 见索引。 [复算索引](复算索引.json)

在满足 NumPy 和 SciPy 依赖的 Python 环境中，从仓库根目录执行下列命令。脚本比对仓库资源、原样融合配置、九块和 25 个结果的完整 NPY 哈希，并逐元素核对发布的融合卷。GT、有效域及预期输出参与核验，不输入融合计算。

```powershell
python -m pip install -r methods/pdd/research/requirements_web.txt
python -B experiments/pdd-final/replay/replay.py --repo . --output replay-verification.json
```

当前索引锁定 PR #10 合并后仓库中的输入字节，`local_source` 指向查阅原件时使用的项目归档。离线回放使用同目录精简 NPZ 和仓库文件。Windows Git 检出请使用 `core.autocrlf=false` 及 `core.eol=lf`，确保读到原样融合配置。 [研究归档](../artifact_references.json) · [冻结协议](../provenance/PDD-3A/frozen_protocol.json) · [实际运行凭证](../provenance/formal_run_receipts.json)


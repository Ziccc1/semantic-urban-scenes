# E2 四窗材料与获取

[四窗交接总索引](交接总索引.json)登记了数据出处、包名、字节数和 SHA-256，以及正式运行与仓库资源的入口。

| 窗口 | PDD 细有效体素 | 投影到 128×128×8 后的 PDD 支持体素 | 获取路径 |
| --- | ---: | ---: | --- |
| Town07 Heavy 000000 | 823,951 | 115,203 | 仓库可读 S1、S2、GT 和五种开发融合。原生九块、有效域和投影按归档索引及首帧 ZIP 取得。[窗口索引](Town07_Heavy-000000.json) |
| Town10 Light 000609 | 759,568 | 105,652 | 仓库含真实 S1、S2、五种融合、GT、有效域、覆盖和九块小包。原有 23 数组的全量 E2 目录按归档索引取得。[窗口索引](Town10_Light-000609.json) |
| Town07 Light 001424 | 287,636 | 56,582 | 仓库含展示数组与九块复算材料。独立 ZIP 包含原标签、有效域、原生块 TXT、两级条件和运行配置。[窗口索引](Town07_Light-001424.json) |
| Town10 Medium 000000 | 745,245 | 105,282 | 仓库含展示数组与九块复算材料。独立 ZIP 包含原标签、有效域、原生块 TXT、两级条件和运行配置。[窗口索引](Town10_Medium-000000.json) |

**PDD 侧材料已完成核验。** 按总索引中的文件名向 PDD 归档维护人申请三个 ZIP 或 000609 的原有目录。三个 ZIP 目前由维护人本地保管，共享盘上传及组员访问均待落实。CarlaSC 原始数据可通过官方 Cartesian Finer 入口获取，序列、帧、原文件及 SHA-256 见总索引。含 CarlaSC 数据的 ZIP 建议经组内归档交付，官方入口提供原始数据下载。 [CarlaSC 官方下载](https://umich-curly.github.io/CarlaSC.github.io/download/)

各窗 JSON 中的 `remote_arrays.path` 以仓库根目录为基准。核验 gzip 文件的 SHA-256，解压后核验第二个 SHA-256，再按 `shape` 用 C 顺序读取 uint8，按 `restore_dtype` 恢复类型。原生九块的位置、局部网格和文件哈希见 `formal_raw_tiles`，首帧使用 `tiles`。

PDD 原生网格沿右手 XYZ 且 +Z 向上，局部米制边界为 `[-25.6,-25.6,-2]` 至 `[25.6,25.6,1]`。S1、S2、S3 体素尺寸分别为 `[1.6,1.6,0.75]`、`[0.8,0.8,0.375]`、`[0.2,0.2,0.1875]` m。原生学习映射见老包和冻结正式协议。 [冻结协议](../provenance/PDD-3A/frozen_protocol.json)

PDD 有效域来自 CarlaSC Finer 的原生掩码，掩码 0 表示未知。S3 生成覆盖以九块坐标复算。投影到 SSD 格子时，每组对齐的 `2×2×2` 子格内任一 PDD 有效格即形成支持。语义投影在有效非空子格中取众数，同票取较小 ID。共同评价域需先核对 SSD 同帧的轴序、边界、标签映射和有效掩码，再逐元素计算 `SSD 有效域 & 对齐后的 PDD 支持域`。四窗的共同域核验与配对评分已完成，见[配对结果与范围](../E2_交接状态.md)。

总索引的 `score_report` 指向仓库根目录下的联合评分 JSON，按 `windows[样本 ID]` 读取 `support` 和 `common_grid_scores`。各窗交接包未内嵌联合掩码和分数，`common_mask` 与 `paired_scores` 保留为空。

以下脚本只核查 PDD 资产，输出中的 `shared_mask_verified` 与 `scoring_executed` 仅表示本次脚本执行范围。核对已发布的联合评分见[评测复核命令](../benchmark/protocol.md)。从仓库根目录运行，需 NumPy。收到三个 ZIP 后可增加 `--zip-dir <含三个 ZIP 的目录>` 参数，独立复核 ZIP 字节、成员哈希、PDD 有效域与投影。

```powershell
python -B experiments/pdd-final/e2/verify.py --repo .
```


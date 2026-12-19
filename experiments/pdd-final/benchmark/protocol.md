# PDD 评测口径与复核

[评测报告](../summary.md) · [五窗输入索引](../replay/复算索引.json) · [冻结协议](../provenance/PDD-3A/frozen_protocol.json)

## 数据表

| 文件 | 每行代表什么 | 数据来源 |
|---|---|---|
| [paper_benchmark.csv](paper_benchmark.csv) | 一种方法、条件与尺度配置 | 论文表 1 的条件生成、表 4 的条件尺度消融、表 5 的无条件生成，各 3 行 |
| [cross_scale.csv](cross_scale.csv) | 一窗的 S1 或 S2，计 10 行 | 已发布的真实粗条件与中尺度生成标签 |
| [fusion_ablation.csv](fusion_ablation.csv) | 一窗的一种细尺度融合，计 20 行 | 同窗同种子的 F00、F10、F01、F11 体素与端点结果 |
| [reproduction.csv](reproduction.csv) | 一个划分的一种输出，计 18 行 | 组内直接计分。Val、Test 分开汇总，All 重用两者的 5 窗 |

CSV 中的 IoU、MA、召回率均为 0–1 比例，乘 100 得百分数。空栏表示该项未报告或不适用。论文 F3D、MMD 按原表数值保留。组内未运行论文的分割网络、特征提取器或新增生成任务。

[论文表 1](https://yuheng.ink/project-page/pyramid-discrete-diffusion/papers/Pyramid_Diffusion_for_Fine_3D_Large_Scene_Generation.pdf#page=8)以 SparseUNet 和 PointNet++ 分别计分。同为粗场景条件时，比较 DiscreteDiff 与 P-DiscreteDiff。[表 4](https://yuheng.ink/project-page/pyramid-discrete-diffusion/papers/Pyramid_Diffusion_for_Fine_3D_Large_Scene_Generation.pdf#page=9)的数字精度较低，不能与表 1 混用计算差值。[表 5](https://yuheng.ink/project-page/pyramid-discrete-diffusion/papers/Pyramid_Diffusion_for_Fine_3D_Large_Scene_Generation.pdf#page=12)先将无条件生成输出升至 s₄，该表未按网络分列，故使用单独的 miou、ma 列。项目 S3 是第三个执行阶段，对应论文主配置 s₁ → s₂ → s₄ 的末级。

## 五窗评价

- [空间准入和运行凭证](../PDD_个人成果总览.md)按 51.2 m 方形足迹筛选，跨配准假设的最小分离轴间隙须大于 5 m。主种子 20261015，S3 子块种子 22261015，S2 和 S3 各 100 步。附加种子 20261023、20261031 单列在[种子表](../results/per_seed_metrics.csv)。
- XYZ 物理范围为 [−25.6,25.6) × [−25.6,25.6) × [−2,1) m。S1 的 32×32×4 和 S2 的 64×64×8 离散标签分别沿 XYZ 整格复制 (8,8,4) 和 (4,4,2) 倍，对齐 256×256×16 细网格。只在同帧原生细掩码内计算。S1 从真值量化得到。
- 占据 IoU 的分子为两者均非空的体素数，分母为至少一方非空的体素数。语义 mIoU 只平均该窗有真值的非空类，类别数为 semantic_classes。道路 ID 为 6，IoU = TP / (TP + FP + FN)，召回率 = TP / (TP + FN)。先按窗计算比例，再等权平均。道路 FP 为体素总数。
- F00 优先选块中心，F10 按距边距离加权投票。F01、F11 分别在两种输出上对有粗、中尺度道路支持且符合[原生子块约束](../PDD_完整研究报告.md)的小空洞补路。四策略复用同一组九块预测。开发例的布局补齐从 61,504 增至 65,536 个 XY 格，单列在[覆盖记录](../results/coverage_metrics.json)。
- [冻结端点](../provenance/PDD-3B_batch02/frozen_endpoint_annotations.json)在指定局部范围内匹配有效道路，半径 0.8 m，按四邻域搜索并检查高度可达性。连通率为 connected / positive，分母含失配 unmatched 和两端匹配后断路 broken。误接率为 false_links / negative，分母为零时无定义。负例端点失配数 negative_unmatched 单列，避免把失配当作正确分离。S1、S2 未做端点评价。

## CPU 复核

从仓库根目录运行，需 Python 3.10+、NumPy 和 SciPy。默认只读，无需下载权重或原始数据集。

```sh
python -B experiments/pdd-final/benchmark/verify.py
```

脚本读取[复算索引](../replay/复算索引.json)并校验压缩与解压后的数组哈希，重算五窗体素指标及 104 次端点状态，与[历史体素表](../results/per_window_metrics.csv)、[端点记录](../results/combined_topology_results.json)和三张派生 CSV 比对。论文表仅做格式、取值范围和页码检查，数值须对照原文。E2 核对[SSD 逐窗表](../../ssd-final/results/e2_comparison.csv)、[评分记录](../../../methods/scene-scale-diffusion/results/structure-consistency/e2-four-window-scores.json)与 PDD 交接索引，不重跑 SSD 推理或原始掩码配对。

仅在需要重新生成三张组内结果表时增加 `--write`。该参数保留论文表及所有上游数据。九块融合本身的重放命令见[五窗 CPU 复算](../replay/README.md)。

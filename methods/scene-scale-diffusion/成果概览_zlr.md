# Scene-Scale Diffusion 成果与交接

贡献者 `zlr2005` · [基础评测、缺测与端点复核](../../experiments/ssd-final/summary.md)

已使用官方公开权重完成 CarlaSC 上的 **14 个种子无条件生成、5 帧语义场景补全评估、2 个平台样例包导出**。下面的图片、指标、代码和样例入口可用于平台接入、组内汇报及报告撰写。

| 已完成的工作 | 产出 | 队友可以如何使用 |
|---|---|---|
| 配置推理环境并调用官方采样器 | 固定代码版本、权重来源、环境记录和运行命令 | 按运行说明复跑 |
| 无条件生成与结果检查 | 14 个种子的原生语义体素、运行日志、道路连通性与类别统计 | 选代表场景，说明样本差异 |
| 条件补全与定量评估 | 5 帧观测、预测、真值、有效区掩码及逐类指标 | 汇报补全效果，核对指标计算范围 |
| 稀疏 LiDAR 基线对照 | 逐帧及合并占据指标、对照图、可复算脚本 | 分析模型恢复缺失占据的收益和误报 |
| 结构一致性补充实验 | CarlaSC 占据与道路对照、CarlaOcc 跨序列与扇区方向复验 | [查看配对结果和适用范围](#结构一致性实验结果) |
| 平台数据导出 | 种子 44、7392 的清单、展示数据、原生数组和配置日志 | 从 `manifest.json` 开始接入平台 |

## 生成了什么场景

无条件生成从随机噪声开始，输出 `128 × 128 × 8` 的语义体素。体素尺寸为 `0.4 × 0.4 × 0.375 m`，对应约 `51.2 × 51.2 × 3 m` 的空间范围。`0` 表示空闲，`1–10` 为建筑、栏杆、其他、行人、杆、道路、地面、人行道、植被和车辆。

![种子 44 的俯视和三维体素中心预览](results/carla-seed-44-3d-preview.png)

同一个种子 44 场景在左侧显示俯视布局，右侧显示三维体素中心。粉色为道路、蓝色为车辆、绿色为植被、黄色为建筑。三维图使用米制坐标，展示高度范围为 `−2～1 m`。这张静态图可直接用于说明三维语义输出。

![种子 44 与 7392 的同配色、同视角俯视对照](results/platform-seed-44-vs-7392.png)

两个种子使用相同权重和采样设置。种子 44 作为主展示样例，7392 用于观察道路边缘和支路的破碎现象。道路连通性按俯视道路格的四邻域计算，表中的占比为最大连通块格数除以全部道路格数。

| 平台样例 | 占据体素数 | 非空语义类别数 | 最大道路连通块占比 | 清单入口 |
|---|---:|---:|---:|---|
| `carla-seed-44` | 13,490 | 10 | 97.93% | [主样例 manifest](../../examples/scene-scale-diffusion/carla-seed-44/manifest.json) |
| `carla-seed-7392` | 15,679 | 10 | 94.45% | [对照样例 manifest](../../examples/scene-scale-diffusion/carla-seed-7392/manifest.json) |

14 个种子均以 `batch_size=1` 运行 100 个扩散步，单样例采样耗时约 15.7–17.3 秒。最大道路连通块占比为 94.45%–100%，其中 13 个样例存在额外道路碎片。建筑出现在 8 个样例中，车辆出现在 6 个样例中。这些统计描述本次生成的 14 个样例。

## 稀疏观测补全成了什么

条件补全使用同一帧的稀疏 LiDAR 占据作为输入，预测语义体素，并与 CarlaSC 测试集真值对照。已完成 Town10 重度、中度和轻度交通序列中的固定 5 帧。

![Town10 Heavy 000000 的稀疏输入、条件预测和真值](results/completion-town10-heavy-000000/completion-comparison.png)

图中从左到右为稀疏 LiDAR、条件预测、真值。该帧输入包含 7,564 个 LiDAR 命中体素，预测恢复了更连续的道路和人行道区域，并给出车辆等语义标签。该帧占据 IoU 为 81.98%，语义 mIoU 为 39.29%。

### 五帧结果

| 序列及帧号 | 占据 IoU | 语义 mIoU |
|---|---:|---:|
| `Town10_Heavy/000000` | 81.98% | 39.29% |
| `Town10_Heavy/000600` | 74.12% | 36.52% |
| `Town10_Medium/000900` | 85.29% | 37.77% |
| `Town10_Light/000300` | 83.60% | 31.67% |
| `Town10_Light/001200` | 83.18% | 33.13% |
| **五帧合并** | **81.53%** | **40.30%** |

评估使用官方 `counts > 0` 的有效区，五帧共 574,206 个有效体素。占据 IoU 合并所有非空语义类别。语义 mIoU 对并集非零的非空语义类别取平均，排除空闲类。合并结果先累加交集和并集，再计算各类 IoU，最后取平均。本次合并纳入 10 个语义类别。[汇总指标及逐帧日志索引](results/completion-five-summary.json)

### 与原始稀疏 LiDAR 相比

![五帧稀疏 LiDAR 与条件补全的占据 IoU 对照](results/completion-five-occupancy-comparison.png)

| 五帧有效区上的占据预测 | 占据 IoU | 精确率 | 召回率 | 误报体素数 |
|---|---:|---:|---:|---:|
| 原始稀疏 LiDAR | 37.07% | 97.52% | 37.42% | 849 |
| 条件补全 | 81.53% | 94.13% | 85.90% | 4,773 |

条件补全的占据 IoU 提高 **44.46 个百分点**。在 LiDAR 未命中的有效体素中，真值占据 55,758 格，模型正确恢复 43,862 格，召回率为 78.66%。恢复更多占据的同时，误报也增加。这个子集按 LiDAR 是否命中划分，包含遮挡和采样稀疏等因素造成的空缺。[逐帧与合并对照统计](results/completion-five-occupancy-comparison.json)

### 哪些类别效果更好

![五帧逐类 IoU 与合并 IoU 热力图](results/completion-five-class-iou.png)

道路、人行道、车辆的合并 IoU 分别为 **85.81%、72.30%、51.61%**，地面类为 **16.13%**。五帧有效区的真值中没有栏杆类，模型预测了 1,632 个栏杆体素，因此该类 IoU 为 0%。汇报时应同时给出整体补全收益和逐类差异，所有定量结果的评估范围均为这 5 帧。

## 结构一致性实验结果

在已测窗口中，相同数量的 LiDAR 命中体素集中缺失时，SSD 的整体占据复原通常比随机缺测差。道路端点复验进一步观察到两种失败状态，分别是端点附近没有匹配道路，以及两端都匹配但预测路径断开。占据 IoU 衡量体素重合程度，道路端点连通按俯视四邻接和 **0.8 m** 的端点匹配半径计算。

### CarlaSC 主实验

| 实验及统计单位 | 核对后的结果 | 原始记录 |
|---|---|---|
| SSD-1，Town10 Heavy `000000` 原版复核 | 占据 IoU **81.98%**，语义 mIoU **39.29%**。观测、预测、真值和有效区与原运行逐字节一致 | [原版复核说明](README.md#ssd-1-原版复核) |
| SSD-2，开发集五帧合并占据 IoU | 50% 保留时随机 **80.43%**、扇区 **48.38%**。25% 保留时随机 **77.31%**、扇区 **25.32%** | [逐窗和逐类指标](results/structure-consistency/metrics.json) |
| SSD-3，原始观测下的约束诊断 | 强制保留命中后，**1,023 / 34,193** 个有效命中冲突归零，占据 IoU **81.53% → 81.93%**。再按射线候选空域清空后，占据 IoU 降至 **69.75%** | [约束与射线空域记录](README.md#ssd-3-占据与射线空域约束) |
| E1，开发集 7 对应连通端点 | 50% 随机 **7/7** 连通，50% 扇区 **1/7** 连通，另 6 对至少一端未匹配 | [端点和路径记录](results/structure-consistency/metrics.json) |
| Town10 种子和方向复验 | 固定扇区方向时，两档均为 **0/15** 连通，15 次来自 **5 对端点 × 3 个种子**，每次均至少一端未匹配。换用四个扇区方向后，50% 档 **2/20** 连通，25% 档 **0/20**，20 次来自 **5 对端点 × 4 个方向** | [种子与半径复验](results/structure-consistency/town10-seed-audit.json) · [方向复验](results/structure-consistency/town10-direction-audit.json) |
| Town07 与 Town10 的端点位置对照 | 5 个窗口内的 9 对端点，50% 随机、扇区避开两端、扇区遮住一端分别连通 **9/9、8/9、1/9** | [Town07 逐窗结果](results/structure-consistency/town07-endpoint-exposure-results.json) · [Town10 逐窗结果](results/structure-consistency/town10-endpoint-exposure-results.json) |
| SSD-4，扩展空间验证 | 六路线 6 个窗口在两档均观察到扇区占据 IoU 低于随机。Town07 Light 另有 **2 个空间组、每组 6 个位置**，两档均为 **12/12** 个位置低于随机 | [六路线结果](results/structure-consistency/route-audit-results.json) · [Town07 两组结果](results/structure-consistency/ssd4-town07-light-groups-results.json) |

同一窗口的端点、模型种子、扇区方向和邻近位置属于重复观测。原计划的 90–120 个空间覆盖窗口仍缺足够的已核验覆盖，Town07 Medium 的跨路线配准仍有歧义。以上按实际窗口和空间组报告。[剩余覆盖审计](results/structure-consistency/ssd4-remaining-coverage.json) · [地图配准记录](results/structure-consistency/fused-registration.json)

### CarlaOcc 外部验证

外部验证使用适配后的共同网格，以该裁剪范围内的稀疏网格真值计分。CarlaSC 使用官方 `counts > 0` 有效区。下表的占据 IoU 是 CarlaOcc 三窗算术平均，两套数据的分数各自解释。[标签、竖向采样和评价区核验](results/structure-consistency/carlaocc-ssd-adaptation.json) · [Town02 下载与选窗记录](results/structure-consistency/carlaocc-town02-source.json)

| 保留 LiDAR 命中比例 | 随机缺测占据 IoU | 连续遮挡占据 IoU | 扇区减随机 | 扇区低于随机 |
|---|---:|---:|---:|---:|
| 50% | 41.01% | 30.10% | −10.91 个百分点 | 3/3 窗口 |
| 25% | 37.74% | 13.62% | −24.12 个百分点 | 3/3 窗口 |

同样的差距在原始 LiDAR 没有命中的共同体素区仍分别为 **10.55** 和 **22.83** 个百分点。道路 IoU 随档位而变，50% 扇区为 **36.67%**、随机为 **32.03%**，25% 扇区为 **21.41%**、随机为 **31.39%**。[占据和道路逐窗结果](results/structure-consistency/carlaocc-ssd-results.json)

| 道路端点实验 | 原始观测 | 50% 随机缺测 | 50% 避开两端 | 50% 遮住一端 | 原始记录 |
|---|---:|---:|---:|---:|---|
| Town10HD 首轮，3 对端点 | 1/3 | 1/3 | 1/3 | 0/3 | [逐端点结果](results/structure-consistency/carlaocc-endpoint-results.json) |
| Town02 新序列，4 对端点 | 4/4 | 4/4 | 4/4 | 3/4 | [逐端点结果](results/structure-consistency/carlaocc-town02-endpoint-results.json) |
| 两条序列中原始观测已连通的 5 对端点 | 5/5 | 5/5 | 5/5 | 3/5 | 上两行的原始观测连通子集 |

**扇区方向复验**新增 18 次推理。4 对端点各有两组新的完整方向配对，避开两端时 **7/8** 连通，遮住一端时 **2/8** 连通。4 对端点分别统计时，遮住一端的连通次数均更少。遮住一端的 6 次失败中，**4 次至少一端未匹配，2 次两端匹配但断开**。第 5 对位于 Town02 `0161`，避开两端的可用角度不足以新增两组方向，因而单列。它复用原有可见方向，两个新增遮挡方向均成功连通。实验范围为两条 CarlaOcc 序列、固定模型种子和已选端点，旋转扇区也会改变路段其他位置的可见性。[逐方向结果](results/structure-consistency/carlaocc-direction-replication-results.json) · [冻结的端点和方向](results/structure-consistency/carlaocc-direction-replication-manifest.json)

### 复算信息与 E2 状态

结构补充实验的条件模型使用 `conditional_discrete_diffusion.tar`，本地 SHA-256 为 `896c45d969d4e170a2f8e896a394deee843e0e4889c91c6be0299c1795086923`。上游版本为 `a23745f37eddedefbf9b6069a0af8ec8b4d0f830`，扩散步数为 100。常规配对使用模型种子 42 和缺测种子 0，CarlaSC 模型随机性复验另用种子 43、44。原生数组和运行日志保存在本地 `outputs/scene-scale-diffusion/structure-consistency/`，交接时可按结果 JSON 中的窗口、观测档位和方向编号查找。[运行说明](README.md) · [CarlaOcc 适配脚本](adapt_carlaocc.py) · [端点对照脚本](endpoint_exposure.py) · [方向复验脚本](carlaocc_direction_replication.py)

**E2 首帧同位置对照已完成。** Town07 Heavy `000000` 使用 PR #10 发布的 PDD S1、S2、S3 和细尺度参考数组，与同帧 SSD 原生观测及预测对齐。S1 与本地重建的粗条件完全一致，PDD 细尺度参考也与本地核验过的参考完全一致。共同有效区投到 SSD 网格上有 **115,203** 个体素。[对齐核验](results/structure-consistency/e2-reference-audit.json) · [首帧对照图](results/structure-consistency/e2-first-frame-comparison.png) · [逐阶段记录](results/structure-consistency/e2-first-frame-comparison.json)

在先前固定的支路框内，SSD 预测没有道路列。PDD 的粗条件已经包含该支路，中、细尺度预测仍能看到它，分别与细尺度参考重合 **598** 和 **595** 个俯视道路列。这里按原生有效体素先取俯视道路、再投到共同 XY 网格，展示的是选定支路的结构变化。PR #12 已完成四窗共同有效域核验及配对评分。[四窗报告](results/structure-consistency/e2-four-window-scores.md) · [SSD 评测交付](../../experiments/ssd-final/README.md) [复算脚本](compare_e2_first_frame.py)

**Town10 Light `000609` 配对评分已完成。** 在 **105,652** 个共同有效体素上，以投影后的细尺度真值为共同参考，SSD 与 PDD S3 V3 的占据 IoU 分别为 **81.36%**、**62.20%**，道路 IoU 分别为 **86.01%**、**77.79%**。原生尺度分数另外记录。两种方法输入各异，该窗评分单独报告。[完整评分](results/structure-consistency/e2-town10-light-000609.json) · [同位置对照图](results/structure-consistency/e2-town10-light-000609.png) · [评分口径与逐阶段表](README.md#e2-同帧原生参考对齐)

## 队友可以直接接收哪些文件

### 平台负责人

两个无条件生成样例均已包含清单和原生数组，可从上表的清单入口读取。每包的结构如下。

```text
carla-seed-44/                 # 对照包为 carla-seed-7392/
├── manifest.json             # 方法、样例、标签、状态和来源
├── display/
│   └── generated.json        # 体素尺寸及 [x, y, z, label_id] 点列表
└── source/
    ├── voxels.npy            # 原生语义体素
    ├── config.json           # 采样设置、原生坐标及展示变换
    └── run.json              # 种子、耗时、类别计数和环境记录
```

展示坐标统一为米、右手系、`+Z` 向上，采用 `X` 向前、`Y` 向左。原生数组轴顺序为 `x, y, z`，从原生体素中心到展示坐标的转换为 `display_xyz = ([-25.6, -25.6, -2.0] + (index_xyz + 0.5) × [0.4, 0.4, 0.375]) × [1, -1, 1]`。标签和色表按各包 `labels` 字段读取。

本地已核对清单引用、原生数组形状、类别计数，以及每个展示点的坐标和标签。2026-12-10 在平台页面确认两个种子可加载和切换，俯视、拖动旋转和缩放均能响应。[平台接入规范](../../docs/三维语义城市场景生成_平台接入规范.md) · [平台验收状态](../../docs/平台统一接入状态.md)

### 报告和 PPT 汇总者

本文的 5 张图片均在仓库的 `results/` 目录，可直接用于汇报。五帧汇总 JSON 中的 `run_path` 指向同目录下的逐帧 `run.json`，可查回采样设置、耗时和逐类指标。两个生成样例则通过各自清单定位配置和原生数组。

本地 `outputs/scene-scale-diffusion/` 另保存 14 个种子的完整生成记录，以及五帧补全的 `observation.npy`、`prediction.npy`、`ground_truth.npy`、`valid_mask.npy`。仓库交付了两个生成样例的原生数组，五帧补全的数组可联系本方法负责人获取或按运行说明生成。

### 需要复跑的同学

| 脚本 | 用途 |
|---|---|
| [sample_discrete.py](sample_discrete.py) | 调用官方无条件采样器，保存体素和运行记录 |
| [export_sample.py](export_sample.py) | 将无条件生成结果导出为平台样例包 |
| [fetch_completion_frame.py](fetch_completion_frame.py) | 从官方压缩包提取匹配帧的 LiDAR、真值和评估数据 |
| [complete_scene.py](complete_scene.py) | 条件补全，保存观测、预测、真值、掩码和指标 |
| [compare_completion.py](compare_completion.py) | 复算稀疏 LiDAR 与补全结果的占据对照 |

已验证环境为 Windows、Python 3.13.12、PyTorch 2.11.0+cu128、RTX 5060 Laptop GPU，依赖含 NumPy、einops 0.8.2 和 PyYAML 6.0.3。模型与权重来自官方公开实现，固定上游版本为 `a23745f37eddedefbf9b6069a0af8ec8b4d0f830`。本次贡献包括推理入口、匹配帧提取、评估对照、样例导出和结果材料整理。完整命令、源码与权重来源见运行说明。[环境与复跑说明](README.md)

## 当前还需要哪些交接

| 事项 | 当前状态及下一步 |
|---|---|
| 无条件生成与条件补全实验 | 已完成，结果与证据见本文 |
| 两个无条件生成展示包 | 已通过平台验收，种子 44 和 7392 可加载和切换 |
| 平台中的条件补全展示 | 已接入五帧同视角俯视、占据误差和三档输入稀疏度对照。[打开补全板块](../../docs/index.html#ssd-completion) |
| 平台三维交互 | 已确认俯视、拖动旋转和缩放均能响应 |
| PrITTI 异常人工复核 | 待接收 PDD 负责人提供的疑似异常编号、位置和截图 |
| 四人报告与展示核对 | 待收齐各方法技术小节、案例编号和平台验收反馈 |

组内验收按分工清单逐项交接。[四人分工与验收](../../docs/三维语义城市场景生成_四人分工与验收.md)

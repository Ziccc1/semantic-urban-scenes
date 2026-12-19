# scene-scale-diffusion

| 项目 | 当前配置 |
|---|---|
| 负责人 | 待认领 |
| 上游代码与固定版本 | [官方源码 `a23745f`](https://github.com/zoomin-lee/scene-scale-diffusion/tree/a23745f37eddedefbf9b6069a0af8ec8b4d0f830) |
| 已验证环境 | Windows、Python 3.13.12、PyTorch 2.11.0+cu128、einops 0.8.2、RTX 5060 Laptop GPU |
| 数据与权重 | CarlaSC Cartesian，使用作者提供的 [discrete_diffusion.tar](https://drive.google.com/file/d/14ZEhIp3hZ-8phMx6prcusxIeiNcztypB/view) |
| 代表功能 | 无条件生成，输出 `128 × 128 × 8` 的语义体素，包含 10 个语义类别和空闲类别 |
| 当前状态 | 已跑通 14 个无条件生成种子和 5 帧条件补全。种子 44 和 7392 的无条件生成样例已导出并完成离线回读。平台联调待验收。 |

## 运行一次无条件生成

从小组仓库根目录执行。下面假设作者源码目录 `scene-scale-diffusion-upstream` 位于小组仓库旁边，权重已放入上游目录下的 `weights`，当前 Python 已安装支持 CUDA 的 PyTorch、NumPy 和 einops。本地若将 einops 单独安装到上游目录的 `.deps`，设置下面的 `PYTHONPATH`。

```powershell
$upstream = (Resolve-Path -LiteralPath '../scene-scale-diffusion-upstream').Path
$env:PYTHONPATH = Join-Path $upstream '.deps'
python -u .\methods\scene-scale-diffusion\sample_discrete.py --upstream $upstream --checkpoint (Join-Path $upstream 'weights\discrete_diffusion.tar') --output .\outputs\scene-scale-diffusion\seed-42 --seed 42
```

脚本调用官方离散扩散采样器，取权重中记录的扩散步数，从随机噪声开始采样。无条件入口只使用 `[1, 128, 128, 8]` 的参考张量形状，运行时无需本地 CarlaSC 数据路径。模型输出中 `0` 表示空闲，`1–10` 是重映射后的语义类别，模型没有独立的未知类别。条件补全的无效区域通过独立的有效区掩码标记。输出目录保存 `voxels.npy` 和 `run.json`，后者记录种子、设置、类别体素数和耗时。复跑时指定新的输出目录。

## 导出平台样例

从小组仓库根目录运行 `export_sample.py`。指定包含 `voxels.npy` 和 `run.json` 的运行目录、上游提交号和一个新输出目录。

```powershell
python .\methods\scene-scale-diffusion\export_sample.py `
  --run-dir .\outputs\scene-scale-diffusion\seed-44 `
  --output .\outputs\scene-scale-diffusion\carla-seed-44-export `
  --code-version a23745f37eddedefbf9b6069a0af8ec8b4d0f830
```

平台从 `manifest.json` 读取展示数据及原始体素的相对路径。展示坐标以米计，体素尺寸为 `0.4 × 0.4 × 0.375`，按照官方数据的范围计算体素中心，并通过 `Y → −Y` 转为右手系。导出使用上游重映射后的类别及色表。 [样例索引](../../examples/README.md) · [CarlaSC 网格配置](https://github.com/UMich-CURLY/3DMapping/blob/main/Data/Generation/SceneCompletion.py#L239-L258) · [CARLA 坐标约定](https://carla.readthedocs.io/en/latest/coordinates/) · [官方色表](https://github.com/zoomin-lee/scene-scale-diffusion/blob/a23745f37eddedefbf9b6069a0af8ec8b4d0f830/datasets/carla.yaml#L51-L75)

## 复现结果与局限

14 个种子均使用官方离散扩散权重，以 `batch_size=1` 运行 100 个扩散步，单样例采样耗时 15.7–17.3 秒。按俯视图上道路格的四邻域统计，最大连通块占该样例道路格的 94.45%–100%，其中 13 个样例出现了额外道路碎片。建筑出现在 8 个样例中，车辆出现在 6 个样例中。这里的道路连通性和类别覆盖用于描述生成结果，评估范围为本次无条件生成的 14 个样例。

两个平台样例都覆盖 10 个语义类别。主样例 `carla-seed-44` 的最大道路连通块占比为 97.93%，对照样例 `carla-seed-7392` 为 94.45%，其道路边缘和支路更易看到断点。条件补全是分工文档中的选做项。

- [种子 44 的俯视和三维体素预览](results/carla-seed-44-3d-preview.png)
- [种子 44 与 7392 的同视角俯视对照](results/platform-seed-44-vs-7392.png)

## 单帧条件补全

使用 CarlaSC Cartesian 测试集 `Town10_Heavy/000000` 的同一帧 LiDAR、语义真值和官方评估计数。提取脚本通过 HTTP Range 读取官方压缩包目录及匹配帧的四个数据文件，并记录压缩包内的路径。单帧 LiDAR 在自身坐标系按官方边界体素化为二值占据。模型使用同一上游提交的 `Con_Diffusion`。 [CarlaSC 测试集下载页](https://umich-curly.github.io/CarlaSC.github.io/download/) · [官方条件模型权重](https://drive.google.com/file/d/10XcHsL_m0ESrurVOxluwYRNZsy9hz_Fd/view)

将条件模型权重保存为上游目录下的 `weights/conditional_discrete_diffusion.tar`。该权重文件的 SHA-256 为 `896c45d969d4e170a2f8e896a394deee843e0e4889c91c6be0299c1795086923`。运行入口需要 CUDA 版 PyTorch、NumPy、einops 和 PyYAML，本地使用 PyYAML 6.0.3。从组内仓库根目录运行以下命令，复跑时为已经存在的目录指定新路径。

```powershell
$upstream = (Resolve-Path -LiteralPath '../scene-scale-diffusion-upstream').Path
$env:PYTHONPATH = Join-Path $upstream '.deps'
python .\methods\scene-scale-diffusion\fetch_completion_frame.py `
  --output .\data\carlasc-completion-test-frame
python .\methods\scene-scale-diffusion\complete_scene.py `
  --upstream $upstream `
  --checkpoint (Join-Path $upstream 'weights\conditional_discrete_diffusion.tar') `
  --frame-dir .\data\carlasc-completion-test-frame `
  --output .\outputs\scene-scale-diffusion\completion-town10-heavy-000000 `
  --seed 42
```

输出目录保存 `observation.npy`、`prediction.npy`、`ground_truth.npy`、`valid_mask.npy` 和含逐类 IoU 的 `run.json`。四个数组共用 `128 × 128 × 8` 原生坐标，预测和真值使用上游重映射后的类别，`0` 为空闲，`1–10` 为语义类别。

本帧使用 `counts > 0` 的 **119,994** 个体素计算指标，忽略 `counts == 0` 的 **11,078** 个体素。占据 IoU 把所有非空类别合并为占据。语义 mIoU 对有效区内并集非零的非空语义类别取平均，本帧共纳入 10 类。 [上游 CarlaSC 评估掩码](https://github.com/zoomin-lee/scene-scale-diffusion/blob/a23745f37eddedefbf9b6069a0af8ec8b4d0f830/utils/tables.py#L94-L105)

种子 42 以 `batch_size=1` 跑完 100 步，耗时 **15.876 秒**。本帧占据 IoU 为 **81.98%**，语义 mIoU 为 **39.29%**。道路和人行道 IoU 分别为 **82.25%** 和 **71.51%**，栏杆与植被 IoU 均为 **0%**。这些指标仅描述这一帧。

[稀疏 LiDAR、条件预测和真值的俯视对照](results/completion-town10-heavy-000000/completion-comparison.png)

### 五帧补全评估

沿用同一权重、种子 42、100 个扩散步和有效体素规则。新增四帧在推理前固定，共覆盖 Town10 的重度、中度、轻度交通序列。使用提取脚本的 `--sample Town10_Heavy/000600` 形式指定表中的序列和帧号，再把该帧目录传给补全脚本。

| 序列及帧号 | 占据 IoU | 语义 mIoU |
|---|---:|---:|
| `Town10_Heavy/000000` | 81.98% | 39.29% |
| `Town10_Heavy/000600` | 74.12% | 36.52% |
| `Town10_Medium/000900` | 85.29% | 37.77% |
| `Town10_Light/000300` | 83.60% | 31.67% |
| `Town10_Light/001200` | 83.18% | 33.13% |
| **五帧合并** | **81.53%** | **40.30%** |

合并指标先累加五帧的交集和并集，再计算 IoU，语义 mIoU 对合并后的 10 个非空类别取平均。评估共纳入 574,206 个有效体素。道路、人行道、车辆和植被的合并 IoU 分别为 85.81%、72.30%、51.61% 和 37.15%。五帧有效区的真值中没有 `Barrier` 类，模型预测了 1,632 个该类体素，因此其合并 IoU 为 0%。本评估范围为 Town10 的五帧。

各帧原生数组由上面的推理命令生成，保存在本地 `outputs/scene-scale-diffusion/`。[五帧汇总和逐帧日志索引](results/completion-five-summary.json) · [五帧逐类 IoU 图](results/completion-five-class-iou.png)

### 稀疏输入与补全结果对照

在同五帧的官方有效区上，把原始 LiDAR 命中体素直接视为占据，以此作为占据基线。模型预测的非空语义体素也统一视为占据。下表先汇总五帧的体素计数，再计算指标。纯几何的 LiDAR 基线只有二值占据，因此这里只比较占据指标。

| 有效区上的预测 | 占据 IoU | 精确率 | 召回率 |
|---|---:|---:|---:|
| 原始稀疏 LiDAR | 37.07% | 97.52% | 37.42% |
| 条件补全 | 81.53% | 94.13% | 85.90% |

在有效区内原始 LiDAR 未命中的体素中，真值占据 55,758 格。模型正确恢复其中 43,862 格，召回率为 78.66%，占据 IoU 为 73.06%。这一子集按输入是否命中划分，其中既可能有遮挡区域，也可能有采样稀疏造成的空缺。全有效区的占据召回提升伴随更多误报，五帧合计误报从 849 格增至 4,773 格。

[逐帧和合并占据对照统计](results/completion-five-occupancy-comparison.json) · [占据对照图](results/completion-five-occupancy-comparison.png)

从仓库根目录复算并保存对照统计。

```powershell
$results = '.\outputs\scene-scale-diffusion'
$frames = 'heavy-000000','heavy-000600','medium-000900','light-000300','light-001200' | ForEach-Object { Join-Path $results "completion-town10-$_" }
python .\methods\scene-scale-diffusion\compare_completion.py @frames --output (Join-Path $results 'completion-five-occupancy-comparison.json')
```

### 输入稀疏度对照

沿用上述五帧、条件权重、模型种子 42、100 个扩散步及原有效区掩码。100% 档使用原始运行。50% 和 25% 档在体素化后，按随机种子 0 打乱原始命中体素，分别取排列的前 50% 和 25%（数量向下取整）。每档各跑五次推理，并用该档的二值命中体素复算输入占据基线。先汇总五帧的交集、并集和体素计数，再计算各指标。

| 命中保留 | 输入占据 IoU | 补全占据 IoU | 道路 IoU | 车辆 IoU | 误补体素 |
|---|---:|---:|---:|---:|---:|
| 100% | 37.07% | 81.53% | 85.81% | 51.61% | 4,773 |
| 50% | 18.57% | 80.43% | 82.77% | 43.07% | 4,400 |
| 25% | 9.31% | 77.31% | 68.54% | 32.02% | 4,988 |

保留一半命中时，车辆 IoU 下降 8.53 个百分点，道路下降 3.04 个百分点。保留四分之一时，两类 IoU 都明显下降。这组结果描述固定五帧的一次随机降采样，扰动发生在命中体素层面。

从仓库根目录复跑新增十次推理。命令沿用上文的 `$upstream`，输入目录为本地已提取的配对帧。

```powershell
$inputs = [ordered]@{
  'town10-heavy-000000' = '.\data\carlasc-completion-test-frame'
  'town10-heavy-000600' = '.\data\carlasc-completion-five\Town10_Heavy-000600'
  'town10-medium-000900' = '.\data\carlasc-completion-five\Town10_Medium-000900'
  'town10-light-000300' = '.\data\carlasc-completion-five\Town10_Light-000300'
  'town10-light-001200' = '.\data\carlasc-completion-five\Town10_Light-001200'
}
foreach ($frame in $inputs.Keys) {
  foreach ($percent in 50, 25) {
    $output = ".\outputs\scene-scale-diffusion\completion-density\$frame\$percent"
    python .\methods\scene-scale-diffusion\complete_scene.py --upstream $upstream `
      --checkpoint (Join-Path $upstream 'weights/conditional_discrete_diffusion.tar') `
      --frame-dir $inputs[$frame] --output $output --seed 42 `
      --observation-percent $percent --thinning-seed 0
    if ($LASTEXITCODE -ne 0) { throw "补全失败：$frame，保留 $percent%" }
  }
}
python .\methods\scene-scale-diffusion\export_completion_viewer.py
```

导出需要 NumPy 和 Pillow。导出器核对同帧的真值、有效区、档位和嵌套命中集合，生成页面使用的俯视图与指标。语义图按每列最高的有效占据体素着色。误差图按体素判定，显示本列是否含所选误差或正确补回体素。[展示页](../../docs/index.html#ssd-completion)

## 结构一致性补充实验

CarlaSC 主实验、CarlaOcc 外部验证和 E2 对齐的结果索引见 [SSD 成果与交接](成果概览_zlr.md#结构一致性实验结果)。

### SSD-1 原版复核

重新运行 Town10 Heavy `000000`，使用上游提交 `a23745f`、原条件权重、种子 42、100 个扩散步和 `counts > 0` 评价掩码。LiDAR、预测、真值和有效掩码四个文件与原运行逐字节一致。占据 IoU 为 **81.98%**，语义 mIoU 为 **39.29%**。RTX 5060 Laptop、PyTorch 2.11.0+cu128 下的推理耗时为 **19.12 秒**，峰值 PyTorch 显存分配为 **541 MiB**。原生数组保存在 `outputs/scene-scale-diffusion/structure-consistency/recheck/town10-heavy-000000/`。

### SSD-2 随机缺测与连续遮挡

对现有五帧新增 **10 次扇区遮挡推理**。用原生坐标中的体素中心计算水平角，固定种子 0 选取起始方向，从该方向沿同一角度顺序移除命中，截断到与随机组相同的命中数。边缘同角度体素按固定索引顺序处理。两种缺测使用相同的权重、模型种子、扩散步数和有效区。十次新推理平均 **16.87 秒**，峰值 PyTorch 显存分配为 **541 MiB**。

| 保留比例与缺测类型 | 占据 IoU | 共同未知区召回 | 共同未知区误填率 | 道路 IoU | 车辆 IoU |
|---|---:|---:|---:|---:|---:|
| 原始观测 | 81.53% | 78.66% | 0.88% | 85.81% | 51.61% |
| 50% 随机 | 80.43% | 80.69% | 0.84% | 82.77% | 43.07% |
| 50% 扇区 | 48.38% | 44.29% | 1.53% | 36.49% | 23.53% |
| 25% 随机 | 77.31% | 79.39% | 0.99% | 68.54% | 32.02% |
| 25% 扇区 | 25.32% | 19.61% | 0.63% | 28.77% | 20.32% |

共同未知区为同帧两种缺测均无命中且参考有效的区域。原始观测行使用该设置自己的未知区。误填率以该区域内参考为空的体素为分母。25% 扇区组的低误填率伴随更低的召回。各帧、类别、距离分层和计数见 [完整指标](results/structure-consistency/metrics.json)。[同视角道路对照](results/structure-consistency/road-pattern-comparison.png)

### SSD-3 占据与射线空域约束

在相同的缓存预测上强制保留 LiDAR 命中体素，不分配新的语义类别。原始观测组的 **1,023 / 34,193** 个有效命中冲突降到 0，占据 IoU 从 **81.53% 升至 81.93%**，未命中区域的预测保持原样。

官方数据说明将原始扫描放在自车传感器坐标系。按传感器原点和保留命中的原始回波构建候选空域，跳过起止各一个体素对角线，排除保留命中，再与有效区参考核验。原始观测组的 **187,620** 个候选空域体素中有 **13,599** 个同时被参考标为占据。强制清空后占据 IoU 降为 **69.75%**，未命中区域召回由 **78.66% 降至 56.56%**。这组掩码保留为诊断结果，当前采用保留命中的占据约束。[CarlaSC 数据格式](https://umich-curly.github.io/CarlaSC.github.io/dataset/)

### E1 道路连通性

在五个开发窗口的参考道路上标注 **7 对应连通端点和 2 对局部应分离端点**。道路在竖向投影后用四邻接搜索，端点匹配半径为 2 格（0.8 m）。局部反例限制了搜索框，避免把框外绕行当作框内直接连通。

50% 随机组连通 **7/7**，50% 扇区组连通 **1/7**，其余 6 对缺少可匹配端点。两组分别有 2 对和 1 对可判定的应分离端点，均未观察到误接。其余条件的端点状态和路径长度偏差见 [逐端点记录](results/structure-consistency/metrics.json)。这些是开发样例的俯视连通性结果。

### SSD-4 与 E2 双城镇试跑

从官方 Cartesian 压缩包核对了 Town07 验证集和 Town10 测试集，两个城镇三种交通密度各有 1,800 个可配对帧及位姿记录。选择两个窗口先跑完全部五种观测设置。Town10 Medium `000000` 到同序列开发帧 `000900` 的位姿平移距离为 **191.81 米**。每个城镇目前各有一个试跑窗口。[数据下载](https://umich-curly.github.io/CarlaSC.github.io/download/)

| 试跑窗口 | 原始 | 50% 随机 | 50% 扇区 | 25% 随机 | 25% 扇区 |
|---|---:|---:|---:|---:|---:|
| Town07 Heavy `000000` 占据 IoU | 80.08% | 79.77% | 58.65% | 78.51% | 43.69% |
| Town10 Medium `000000` 占据 IoU | 82.52% | 81.57% | 36.74% | 77.80% | 20.45% |

正式 90–120 窗批次待核对不同交通序列的共同地图坐标和重叠区后再冻结清单。当下的序列内位姿可以排除同一路线的开发近邻，跨交通序列的空间独立性尚未核验。E2 已完成首帧诊断和四窗配对评分。[首帧对照](#e2-同帧原生参考对齐)

### 六路线验证与跨序列坐标核验

从 Town07 和 Town10 各三条交通路线选取一个窗口。每条路线从配对帧中取离最近开发或检查锚点最远的一帧，最近距离须超过 51.2 米正方形窗口的对角线。六窗最近距离为 **76.55–182.64 米**。各窗口执行原始、50% 随机、50% 扇区、25% 随机、25% 扇区五种设置，共 30 次推理。按城镇报告同窗占据 IoU 的配对差，交通序列之间的重叠仍可能存在。[冻结的六路线清单](results/structure-consistency/route-audit-manifest.json) · [逐路线结果和配对差](results/structure-consistency/route-audit-results.json)

30 次推理全部完成，合计采样耗时 **511.49 秒**，峰值 PyTorch 显存分配 **541 MiB**。同窗同档的随机和扇区输入命中数逐一核验相等。

| 城镇 | 窗口数 | 50% 扇区减随机 | 25% 扇区减随机 |
|---|---:|---:|---:|
| Town07 | 3 | −29.97 个百分点 | −38.14 个百分点 |
| Town10 | 3 | −30.41 个百分点 | −51.33 个百分点 |

表中为各城镇逐窗占据 IoU 配对差的算术平均。六窗在两个保留比例下均为负差，样本只覆盖每条路线一个窗口。

位姿首帧接近单位矩阵，但同城不同交通序列的静态场景并不重合。用建筑、道路和人行道在首帧拟合平面转角与平移，并用第 120 帧和一帧预测应相邻的样例独立检查。两个 Town10 候选变换在第 120 帧无有效重叠，其他检查的拟合质量也随验证帧变化。该轮单帧核验只支持按**同序列**位姿排除近邻。六路线结果保留为扩展验证。[坐标审计及逐类重叠](results/structure-consistency/coordinate-audit.json)

### 多帧地图配准与 Town10 确认窗口

按路线位姿的行进距离抽取 **132 帧**静态标签，每条路线 22 帧。将建筑、道路和人行道用完整三维位姿投到 0.8 m 地图网格，用沿路线交错留出的帧检查跨序列变换。Town10 三对路线在留出地图的静态 IoU 为 **88.25%–91.00%**。独立重拟合中，Medium–Heavy 变换一致，Medium–Light 在检查范围内相差 **0.8 m**。Light–Heavy 单独重拟合存在错误匹配，因此窗口筛查使用这两条稳定配准关系组成的地图，并与独立重拟合、Light–Heavy 多帧直接拟合两种结果比较。[配准结果](results/structure-consistency/multiframe-registration.json)

Town07 的 Light–Heavy 留出静态 IoU 为 **83.02%**。加入这两条路线的联合地图，以及按类别分别计分的拟合后，Medium 对联合地图的留出静态 IoU 仍为 **52.15%**，建筑为 **6.74%**。三条路线的直接变换绕行后相差 **38.35 m** 和 **86°**，这轮仍缺可信的三路线共用坐标。[联合地图复核](results/structure-consistency/fused-registration.json)

在 Town10 按每帧原生朝向投影 51.2 m 的方形窗口，并在三套变换下排除九个已做实验的窗口。按 5 m 筛查间隔，剩 **239 个候选帧**，其中 Heavy 为 0、Medium 为 65、Light 为 174。逐对检查这些候选的窗口边界，最多能选出 **3 个**彼此也相隔超过 5 m 的窗口。本轮选 `Medium/000670`、`Light/000190` 和 `Light/000449` 运行确认实验。候选帧之间存在大量重叠，正式设计需要按空间组记录组内重复。[空间筛查](results/structure-consistency/town10-footprint-screen.json) · [路线与窗口图](results/structure-consistency/town10-footprints.png) · [两窗清单](results/structure-consistency/town10-confirmation-manifest.json) · [追加一窗](results/structure-consistency/town10-additional-manifest.json)

三个窗口的五种条件共 **15 次推理全部完成**。同窗随机和连续遮挡的 LiDAR 命中数逐档相等。下表为占据 IoU，三窗逐窗配对差的均值在两档分别为 **−28.99** 和 **−39.50** 个百分点。采样耗时合计 **252.58 秒**，峰值 PyTorch 显存分配 **541 MiB**。

| Town10 窗口 | 原始 | 50% 随机 | 50% 扇区 | 25% 随机 | 25% 扇区 |
|---|---:|---:|---:|---:|---:|
| Medium `000670` | 83.44% | 82.02% | 42.96% | 78.69% | 51.84% |
| Light `000190` | 84.31% | 82.75% | 46.39% | 79.55% | 21.04% |
| Light `000449` | 93.54% | 92.57% | 81.03% | 91.55% | 58.41% |

完整双城镇验证仍受 Town07 的跨序列对齐和 Town10 Heavy 留出覆盖约束。上表的三个结果按空间窗口报告，应用范围为 Town10 的中、低交通确认样本。[逐窗指标和日志统计](results/structure-consistency/town10-screened-results.json)

### Town10 模型种子复验与道路端点

对三个经空间筛查的 Town10 窗口补跑种子 43、44，每窗仍使用五种观测设置，共 **30 次新增推理**。逐一对照种子 42 的同窗同设置文件，观察掩码、真值和有效区三个原生数组均逐字节一致。配对差先在窗内对三个种子取平均，再对三个空间窗口取平均。

| 保留命中比例 | 扇区占据 IoU 低于随机 | 三窗平均差 | 单窗单种子差范围 |
|---|---:|---:|---:|
| 50% | 9/9 | −29.29 个百分点 | −39.06 至 −11.54 个百分点 |
| 25% | 9/9 | −41.25 个百分点 | −58.51 至 −26.85 个百分点 |

在这三个窗口的参考道路上标了 **5 对应连通端点和 1 对局部应分离端点**。沿用 E1 的俯视四邻接搜索和 0.8 m 端点匹配容差。三个种子合计，50% 随机组连通 **12/15**，25% 随机组连通 **10/15**。连续扇区遮挡两档均为 **0/15**，这些端点测试均缺少可匹配端点。局部应分离案例在稀疏条件下有多次端点未匹配，可判定结果中未发现误接。15 次测试来自 5 对端点和三个组内种子。[逐窗、逐种子及逐端点结果](results/structure-consistency/town10-seed-audit.json)

种子 43 的 `Light/000190` 50% 随机组原始计时为 **5,097.48 秒**，异常原因未核实。相同设置单独复跑耗时 **19.12 秒**，预测数组的 SHA-256 与原运行一致。原始计时保留在记录中，本批累计耗时不用于估计正式批跑的速度。[复验入口](seed_audit.py)

**端点指标复核。** 两档连续遮挡在 0.8 m 主评价下均为 **0/15 对成功恢复连通，15/15 对至少一个端点未匹配**。两端均匹配的分母为 0，所以条件连通率记为不可计算。各对端点中离预测道路较远的那个，最近道路距离中位数分别为 **13.82 m** 和 **16.65 m**。匹配半径放宽到 1.6 m 后仍全未匹配。放宽到 3.2 m 后，50% 扇区组有 **1 对连通、1 对断开、13 对未匹配**，25% 扇区组仍全部未匹配。该结果描述三个窗口、固定扇区方向下的端点恢复，三个种子重复用于评估模型随机性。[半径敏感性和逐端点状态](results/structure-consistency/town10-seed-audit.json)

### Town10 遮挡方向复验

沿用三个经空间筛查的窗口、模型种子 42、参考有效区和原先的 5 对应连通道路端点。原扇区起始方向作为 0° 相对偏移，新增 90°、180°、270° 三档方向。每个方向跑 50% 和 25% 两档，共 **18 次新增推理**。从旋转后的起始位置连续移除命中体素，每档的保留数与同窗随机组完全一致。不同方向的局部命中密度不同，移除角宽可以不同，逐例记录实际角宽。端点匹配沿用 0.8 m 半径和俯视四邻接。四个方向是同一空间窗口的重复条件。

18 次新增推理全部完成。计入原方向后，每档包含 **3 窗 × 4 方向**的占据 IoU 配对比较。端点恢复计数以已有 5 对端点为单位，连续组每对检查 4 次，随机基线每对检查 1 次。

| 保留命中比例 | 连续遮挡占据 IoU 低于随机 | 占据 IoU 平均差 | 随机组连通 | 四方向连续组连通 | 连续组至少一端未匹配 |
|---|---:|---:|---:|---:|---:|
| 50% | 12/12 | −24.77 个百分点 | 4/5 | 2/20 | 18/20 |
| 25% | 12/12 | −52.52 个百分点 | 3/5 | 0/20 | 20/20 |

50% 档的两次成功分别出现在 +90° 和 +270°。两端都找到的两次也都连通，此批连续遮挡的主要失效是道路未延伸到所标端点附近。按实际移除角宽检查，50% 档 20 次端点测试中有 19 次至少一端位于扇区内，25% 档为 20 次。两档中的占据 IoU 劣势在各测试方向均出现。道路端点的结论适用于被标注的路段和三个窗口，尤其是端点受遮挡的条件，空间泛化仍待新窗口验证。[逐窗与方向数据](results/structure-consistency/town10-direction-audit.json) · [同位置道路对照](results/structure-consistency/town10-direction-roads.png)

复跑可从仓库根目录在 CUDA PyTorch 环境执行以下命令。报告与图中的随机组和 0° 扇区组复用此前的种子 42 运行记录。

```powershell
$upstream = (Resolve-Path -LiteralPath '../scene-scale-diffusion-upstream').Path
$env:PYTHONPATH = Join-Path $upstream '.deps'
python -B methods/scene-scale-diffusion/direction_audit.py run `
  --upstream $upstream --checkpoint (Join-Path $upstream 'weights/conditional_discrete_diffusion.tar')
$results = 'methods/scene-scale-diffusion/results/structure-consistency'
python -B methods/scene-scale-diffusion/direction_audit.py summarize `
  --report "$results/town10-direction-audit.json" --figure "$results/town10-direction-roads.png"
```

### Town10 端点遮挡位置对照

只用原始命中和已标注的道路端点，遍历 360 个相对起始方向。沿用种子 42、50% 命中保留量、0.8 m 匹配半径与俯视四邻接。每对参考端点选两臂，一臂扇区避开两端，另一臂覆盖一端。端点离扇区边界至少 3°，优先选择角宽最接近的两臂。三个窗口的 5 对端点有 4 对满足条件，两臂角宽差均小于 0.05°。Light `000449` 的转弯支路在 50% 保留量下找不到同时避开两端的扇区，保留在筛查记录中。[推理前冻结的角度清单](results/structure-consistency/town10-endpoint-exposure-manifest.json)

端点位于扇区外指该位置未被本次角度裁剪覆盖，原始 LiDAR 在端点附近仍可能没有回波。记录每个端点 0.8 m 内保留的命中数，并区分端点未匹配和两端匹配后的连通。调整遮挡位置会同时改变扇区内其它结构的可观测性，逐对结果用于描述这批道路的恢复差异。

8 次新推理全部完成。每对端点的两臂与随机基线的保留命中数完全一致。

| 50% 命中保留条件 | 成功恢复连通 | 两端都匹配但断开 | 至少一端未匹配 |
|---|---:|---:|---:|
| 随机缺测 | 4/4 | 0/4 | 0/4 |
| 扇区避开两端 | 4/4 | 0/4 | 0/4 |
| 扇区遮住一端 | 0/4 | 0/4 | 4/4 |

遮住一端时，四组都是被遮端未匹配，另一端仍能找到道路。相对避开端点的同窗条件，被遮端 0.8 m 内保留的 LiDAR 命中从 1–12 个降至 0，端点到最近预测道路的距离为 1.65–11.54 m。两端均匹配时，随机组和避开端点组均连通 4/4，遮住一端组无可计算的条件连通率。四对可配对道路来自三个 Town10 窗口，结果支持这一批道路的端点恢复对遮挡位置敏感。[逐窗与端点结果](results/structure-consistency/town10-endpoint-exposure-results.json) · [同位置道路对照](results/structure-consistency/town10-endpoint-exposure-roads.png)

Light `000449` 避开两端组的原始计时为 9,291.55 秒。单独复跑耗时 19.34 秒，输入、预测、真值和有效区的 SHA-256 均与原运行一致。原始计时保留供核查，异常原因未核实。

### Town07 跨城镇端点遮挡复验

从官方 CarlaSC 验证集选取 Heavy `000419` 和 Light `001248`。使用两条路线在独立重拟合中一致的平面变换，按带朝向的 51.2 m 正方形窗口计算分离间隔。两窗彼此间隔 **46.26 m**，与此前已评估的 Heavy 和 Light 窗口最小间隔分别为 **27.10 m** 和 **27.34 m**。已有 Medium 窗口在三套候选变换下均与新窗分离，但 Medium 的跨序列变换尚未核验，因此这里的可核实空间分离限于 Heavy 和 Light。[窗口清单](results/structure-consistency/town07-endpoint-window-manifest.json)

在查看新增预测前，从有效参考区的俯视道路标注 **5 对应连通端点**，分别覆盖两段直路和三组支路接入。沿用 Town10 的种子、50% 命中保留量、0.8 m 匹配半径、四邻接和相同的扇区选取规则。五对均可构造避开两端及遮住一端的两臂，保留命中数按窗严格相等，扇区角宽最大差 **2.25°**。[参考端点](results/structure-consistency/town07-endpoint-annotations.json) · [冻结的遮挡角度](results/structure-consistency/town07-endpoint-exposure-manifest.json)

十次新扇区推理与四次基线推理均已完成。两端匹配后的预测路径均连通。匹配失败和恢复情况如下。

| 窗口 | 随机缺测连通 | 扇区避开两端连通 | 扇区遮住一端连通 |
|---|---:|---:|---:|
| Heavy `000419` | 2/2 | 2/2 | 0/2 |
| Light `001248` | 3/3 | 2/3 | 1/3 |
| 合计 | 5/5 | 4/5 | 1/5 |

五对中有三对在遮住一端后从连通变成端点未匹配。Light 直路即使一端附近的命中从 6 个降为 0，仍然恢复连通。Light 上方支路在两种扇区下均有端点未匹配，缺失的端点随扇区位置改变。下方支路在遮住一端后，两端都未匹配，说明旋转扇区也会改变其它位置的可观测结构。

合并 Town10 和 Town07 的描述性计数，随机缺测连通 **9/9**，扇区避开两端 **8/9**，扇区遮住一端 **1/9**。九对来自五个空间窗口，窗内有重复端点测试，推断范围为两城镇已检验窗口的固定模型种子和 50% 命中条件。[逐窗与端点结果](results/structure-consistency/town07-endpoint-exposure-results.json) · [同位置道路对照](results/structure-consistency/town07-endpoint-exposure-roads.png)

### E2 同帧原生参考对齐

从官方 CarlaSC Finer 档案提取 Town07 Heavy `000000` 的参考标签和二值有效区。核对两套参考的笛卡尔原点、轴向、物理边界和重映射标签。PDD 网格为 `256 × 256 × 16`，SSD 网格为 `128 × 128 × 8`，覆盖同一 **51.2 × 51.2 × 3 m** 体积。把高分辨率有效区按 `2 × 2 × 2` 子体素投到 SSD 网格后，两套掩码完全相同，均有 **115,203** 个有效体素。按官方的非空标签多数规则重建了 PDD `32 × 32 × 4` 的真实粗条件。高分辨率参考降到 SSD 网格后的参考间占据 IoU 为 **90.25%**，道路 IoU 为 **82.81%**。配对评分需在各自的原生参考上解释这部分分辨率差异。[公开数据](https://umich-curly.github.io/CarlaSC.github.io/download/) · [PDD 官方预处理](https://github.com/yuhengliu02/pyramid-discrete-diffusion/blob/964fca4bd56485e67e283ab56bc78bd11188bff6/Tools/data_process/carla_process.py)

首轮对齐核验在图中固定了一个支路框，并记录了逐体素量化后投影的参考道路。PR #10 随后补齐了同帧 PDD 的 S1 条件、S2 预测和 S3 V3 预测。复核通过后，首帧图按各网格的有效区先投影道路列、再在共同 XY 网格上并排显示，保留原有支路框。该框内，SSD 预测没有道路列，PDD 的 S1、S2、S3 都保留可见支路。PR #12 已完成四窗共同有效域核验及配对评分。[四窗报告](results/structure-consistency/e2-four-window-scores.md) · [SSD 评测交付](../../experiments/ssd-final/README.md) [首帧七图对照](results/structure-consistency/e2-first-frame-comparison.png) · [逐阶段记录](results/structure-consistency/e2-first-frame-comparison.json) · [原始对齐核验](results/structure-consistency/e2-reference-audit.json)

Town10 Light `000609` 复用 SSD 原始 LiDAR 推理与 PDD 已归档的 S1、S2 和 S3 V3 输出。细尺度有效区投影后与 SSD 掩码逐格一致，共 **105,652** 个共同有效体素。原生评分使用各自尺度的参考。共同评分先剔除无效细体素，再用 `2 × 2 × 2` 块的非空多数标签，把 PDD 预测和细真值投到 SSD 网格，两份预测共用投影后的细真值。[逐类评分与来源](results/structure-consistency/e2-town10-light-000609.json) · [同位置七图](results/structure-consistency/e2-town10-light-000609.png) · [评分脚本](score_e2_town10.py)

| 评分网格 | 预测 | 占据 IoU | 语义 mIoU | 道路 IoU |
|---|---|---:|---:|---:|
| 原生 | SSD | 81.08% | 37.32% | 84.61% |
| 原生 | PDD S2 | 74.84% | 47.14% | 97.60% |
| 原生 | PDD S3 V3 | 48.26% | 22.68% | 57.61% |
| 共同 SSD 网格 | SSD | 81.36% | 36.81% | 86.01% |
| 共同 SSD 网格 | PDD S3 V3 | 62.20% | 32.97% | 77.79% |

共同网格上，两套参考之间的占据 IoU 为 **88.45%**、道路 IoU 为 **95.53%**，说明有效区相同的情况下，离散标签仍有差异。原生 SSD 和 PDD S3 评分分别与原运行和 PDD 归档逐窗表一致。图中 PDD S2 的主路和右侧分支在 S3 中仍可见，但交汇附近和下方路段更零碎。结论限于该窗和两种方法各自使用的输入。

### 复算与网页实跑

新增的扇区推理沿用上文五帧循环，给补全命令加 `--observation-pattern sector`，输出改为 `outputs/scene-scale-diffusion/structure-consistency/sector/<frame>/<percent>`。下列命令在仓库根目录运行，统计与导出需要 NumPy 和 Pillow。

```powershell
python -B methods/scene-scale-diffusion/evaluate_structure.py `
  --runs outputs/scene-scale-diffusion `
  --params data/carlasc-completion-test-frame/params.json `
  --report methods/scene-scale-diffusion/results/structure-consistency
python -B methods/scene-scale-diffusion/export_completion_viewer.py --pattern sector
```

静态网页可切换既有预测的缺测类型。若要从网页运行模型，用带 NumPy 和 Pillow 的 Python 启动本地服务，并把 `--inference-python` 指向 CUDA PyTorch 环境。

```powershell
$upstream = (Resolve-Path -LiteralPath '../scene-scale-diffusion-upstream').Path
python -B methods/scene-scale-diffusion/serve_completion.py `
  --upstream $upstream `
  --checkpoint (Join-Path $upstream 'weights/conditional_discrete_diffusion.tar') `
  --inference-python 'D:/anaconda3/envs/Project3/python.exe'
```

[打开本机推理页](http://127.0.0.1:8767/docs/#ssd-completion)。运行完成后可以切换输入、预测、真值及误差图，并查看日志和占据 IoU。

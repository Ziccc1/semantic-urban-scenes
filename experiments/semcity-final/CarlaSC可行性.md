# CarlaSC 联合生成：本轮不开展，仅保留可行性说明和论文参照

2026-12-20 范围确认。联合实验比较 **SSD 与 SemCity 的无条件生成分布**，不是补全、精细化或 RQ2。按分工第 6 节，缺对应权重时交付可行性与论文参照即可。本轮 SemCity 仅使用原有 SemanticKITTI 数据和自训模型，不下载 CarlaSC、不重训、不用跨域替代实验。下面两种资源估算是前期核查记录，不是待办计划。

## 队友到底用了多少数据？

| 方法 | 仓库中可核实的实际规模 | 能否直接复用 |
|---|---|---|
| [SSD](../../methods/scene-scale-diffusion/README.md) | 作者无条件权重 `discrete_diffusion.tar`，14 个种子，100 步，15.7–17.3 秒/例；生成时只需张量形状，无需训练集 | 可请朱翎融核验无条件权重与原始输出。不能用条件权重或预测补全替代 |
| [SSD 补全](../ssd-final/summary.md) | [Town10 索引](../ssd-final/results/town10_inventory.csv) 5,400 帧；基础计分 5 帧，另有 20 个缺测输入；端点、复验和 E2 是其他子集 | [按帧读取](../../methods/scene-scale-diffusion/fetch_completion_frame.py)用 HTTP Range 提取 LiDAR、真值、计数、参数。真值及计数可用于核查，不等于已有 5,400 帧实物 |
| [PDD](../../methods/pdd/README.md) | 三套公开权重，12 种子覆盖检查；[正式对照](../pdd-final/summary.md)是 Town07 验证 1 窗、Town10 测试 4 窗，每窗 9 块，四种主要融合共享 45 块预测；3 窗 × 3 种子稳定性另列 | Cartesian Finer 最细 256×256×16，不能直接换成标准 Cartesian 参考。4 窗 E2 仅用于共同范围的体素对照 |
| PrITTI | KITTI-360 上的生成与外扩 | 不是 CarlaSC 训练集或同域参考 |

这些是实验纳入量，不是下载流量。没有队友的传输日志，无法从窗口数倒推其硬盘或网络用量。

## 关键差别是权重

本机核实到的 SemCity AE 和扩散权重来自 SemanticKITTI，网格 256×256×32、20 个学习标签；CarlaSC 是 128×128×8、11 个学习标签，三平面尺寸和网络分支也不同。不能通过重命名或标签映射代替重训。[作者实现](https://github.com/zoomin-lee/SemCity)提供训练路径；本地及已查公开入口未找到可核验的 CarlaSC **AE + 匹配扩散权重**，并不证明未公开渠道一定没有。

### A. 拿到配套权重：现实可行，不必下载训练集

1. 核实来源、许可、SHA-256、网络配置和标签语义；SSD 也要核对无条件版本。先各跑 1 例，核对原点、物理范围、轴顺序、类别（尤其 road、ground）和 counts > 0 的处理。原有 SemanticKITTI 脚本固定了数据集，须使用 CarlaSC 分支并验证导出。
2. 与朱翎融、邵子翀冻结同一参考清单、有效区规则、等量生成预算、色表、相机、分辨率及计分版本。建议预先从 Town10 三档各取 10 帧，双方各生成 30 例，只做管线与耗时检查。每帧标签和计数共 1 MiB，30 帧解包约 30 MiB，另加参数和索引开销。先问队友是否有同帧原始真值。
3. 按 SSD 已报速度，30 例约 8–9 分钟、100 例约 26–29 分钟，仅 SSD 采样；不是 SemCity 实测。预留半天做适配和首轮互检，按实测吞吐再定正式规模。不能把小样本试跑当稳定的 FID 排名，也不能挑好看的种子。全 Town10 参考标签与计数约 5.27 GiB 解包。

### B. 缺权重：相当于再做一轮跨数据集复现

按[数据集说明](https://umich-curly.github.io/CarlaSC.github.io/dataset/)、[下载页](https://umich-curly.github.io/CarlaSC.github.io/download/)和[上游划分](https://github.com/zoomin-lee/SemCity/blob/5d317202a662df312a8db8f919ae436e5573e03b/dataset/carla.yaml)估算：

| 标准 Cartesian | 名义帧数 | 站点标称整包 |
|---|---:|---:|
| Town01–03、04–06 训练 | 18 序列 × 1,800 = 32,400 | 40.3 + 39.7 GB |
| Town10（SemCity 配置为 valid，数据站为 Test） | 3 × 1,800 = 5,400 | 14.6 GB |
| Town07（数据站 Val） | 3 × 1,800 = 5,400 | 14.9 GB，原配置未用 |

- 依原划分整包约 **94.6 GB**，再加 Val 为 109.5 GB。下载页标称单位与字节换算可能不同，按约 100 GB 排期。10 MB/s 约 2.6–2.8 小时、2 MB/s 约 13–14 小时，未计重试。Town10 若用于验证就不能同时宣称盲测；若需盲测，须先约定独立验证划分并注明协议变更。
- [加载器](https://github.com/zoomin-lee/SemCity/blob/5d317202a662df312a8db8f919ae436e5573e03b/dataset/carla_dataset.py)只需将 evaluation 映射到 voxels，读取 uint32 标签、float32 计数和 params.json。37,800 帧 × 1 MiB ≈ **36.9 GiB 解包**，不是压缩传输量。可优先共享已解包数据，或先查 ZIP 目录再决定是否定向读取；数万次小请求未必快。[可选目录核算](scripts/carla_inventory.py)仅查目录，不是下载器；未完成线上核验，不报推测的压缩节省率。
- 本机 `../semcity/data/carla/zips` 的两个 train 和一个 **val** 均为预分配残件：表观约 95 GiB，实际占块约 6.9 GiB，0/3 能识别为完整 ZIP，无完成标记，日志有超时。还缺 Test。旧 fast_resume 按文件长度判断完成，不能直接重跑；应以分段记录、中央目录、CRC、配对帧和尺寸验收。原件未删改。
- 若另行批准，建议预留 ≥200 GiB 临时空间（保留整包、仅解出必要成员）、可独占的 24 GiB 级 GPU 和稳定网络。先验证读取、AE 显存、编码吞吐及正式全局 batch 的更新时间，再完整训练 AE、编码、训练扩散、采样、统一渲染与计分。若按 50,000 次更新预算，实测每步 0.2/0.5/1 秒就分别需 2.8/6.9/13.9 小时，仅扩散训练。至少留 1–2 天工程窗口，网络或训练异常可能更长；不是已测工期。不能缩短步数、抽少量训练帧冒充完整复现。

## 只引用，不作为本组成绩

[SemCity 论文表 1](https://sglab.kaist.ac.kr/SemCity/resource/semcity.pdf#page=6) · CarlaSC：

| 来源 | FID ↓ | KID ↓ | IS ↑ | Precision ↑ | Recall ↑ |
|---|---:|---:|---:|---:|---:|
| 论文 SSD | 87.39 | 0.09 | 2.44 | 0.14 | 0.07 |
| 论文 SemCity | 40.63 | 0.02 | 3.51 | 0.31 | 0.09 |

**答辩口径：** 受限于同域模型与可比协议，而非单纯受限于文件大小。上表不计入本组实测。项目以 [SemanticKITTI 生成与同窗连续编辑](summary.md) 回答 SemCity 的研究问题，详见[六页汇报提纲与讲稿](../../docs/SemCity与项目汇报主线.md)。

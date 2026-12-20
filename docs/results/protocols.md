# 实验配置与证据索引

[返回四方法实验总报告](README.md)　·　2026 年 12 月 16 日核对

本页把运行配置、统计分母、复现范围和证据位置放在一起。按实际完成规模计数。重复种子、同窗多种掩码、按次保存的候选及同一轨迹的不同帧都属于重复观测。

## 1　模型与随机种子

| 方法与任务 | 模型及关键设置 | 样本、种子和预算 | 核对依据 |
|---|---|---|---|
| SSD 无条件生成 | 官方 discrete_diffusion.tar，100 步，批量 1 | 负责人记录 14 个种子。本仓库可直接查到 44 和 7392 两个展示包，未逐条复核其余 12 个原始运行 | [种子 44](../../examples/scene-scale-diffusion/carla-seed-44/source/run.json) · [7392](../../examples/scene-scale-diffusion/carla-seed-7392/source/run.json) · [成果记录](../../methods/scene-scale-diffusion/成果概览_zlr.md) |
| SSD 条件补全 | 官方 conditional_discrete_diffusion.tar，100 步，批量 1，128 × 128 × 8 | Town10 五帧，模型种子 42。缺测种子 0，复验追加模型种子 43、44。相同保留比例时匹配观测数量 | [设置与五帧合并](../../methods/scene-scale-diffusion/results/completion-five-summary.json) · [稀疏对照](../../methods/scene-scale-diffusion/results/completion-five-occupancy-comparison.json) · [缺测记录](../../methods/scene-scale-diffusion/results/structure-consistency/metrics.json) |
| PDD 真实条件细化 | 官方 infere_s_1_to_s_2.tar 和 infere_s_2_to_s_3.tar。正式对照从量化粗输入开始，S2、S3 各 100 步，批量 1 | 五空间组主种子 20261015，S3 配置 tile_seed 为 22261015。三个空间组追加 20261023、20261031，形成 9 个窗与种子组合 | [五窗运行记录](../../experiments/pdd-final/provenance/formal_run_receipts.json) · [S2、S3 配置](../../experiments/pdd-final/provenance/formal_configs/) · [多种子明细](../../experiments/pdd-final/results/per_seed_metrics.csv) |
| SemCity 训练与生成 | SemanticKITTI，按论文设置自训 AE 和扩散模型。配置种子 2024，扩散优化 50,000 次，EMA 0.9999，FP32，采样 100 步 | 生成 815 份，计划种子 0–814。固定 00/001335 编辑用 0–4。08 序列用于验证，未用于梯度训练 | [训练配置](../../reproduction/semcity/SemCity-repro/repro/configs/semkitti-paper.json) · [训练记录](../../reproduction/semcity/SemCity-repro/repro/evidence/stage6_diffusion.json) · [生成核查](../../reproduction/semcity/SemCity-repro/repro/evidence/stage6_generation_audit.json) |
| SemCity 局部与连续编辑 | 冻结同一组权重，RePaint 跳步 20、重采样 5，掩码 32 × 20 × 32 | SC-2 选 60 窗、15 个空间块，每窗两掩码 × 种子 0/1/2。SC-3 直接复用 360 份输出。SC-4 另取其中 24 窗，每窗三对 (0,100)、(1,101)、(2,102)，直接 B 与先 A 后 B 共 216 次调用 | [SC-2 协议](../../methods/semcity/protocols/formal-manifest.json) · [SC-4 协议](../../methods/semcity/protocols/sequential-manifest.json) · [权重哈希与实验报告](../SemCity多场景边界与重复编辑实验报告.md) |
| PrITTI 外扩 | 官方 lvae.ckpt 和 DiT-B（ldm_b），沿 +X 外扩，250 步，CFG 4.0，类别 1。主干冻结 | 每步新增 32 m。不同实验的种子和每步预算分列下表 | [旧入口](../../methods/pritti/run_abc.sh) · [连续外扩入口](../../methods/pritti/run_feedback.sh) · [运行逻辑](../../methods/pritti/run_feedback.py) |
| 团队道路 U-Net | 六通道输入，初始宽度 12，共 66,997 个参数。主模型用掩码 BCE + Dice，学习率 0.001，批量 12，16 轮，阈值 0.60 | 主种子 51，损失消融含 51/52/53。训练序列 0000、0002、0004、0005、0006，验证 0003、0007，测试 0009、0010。模型测试与生成接缝分开统计 | [训练与消融](../PrITTI轻量道路修复实验.md) · [2,000 窗](unet-expanded-test.json) · [训练参数与端点计数](pritti-audit.json) |

## 2　各方法的评价范围

- **SSD** 在官方有效体素（counts > 0）内合并五帧的交并计数，合计 574,206 个有效体素。另一个端点位置实验以 0.8 m 匹配半径和四邻域连通检查 9 对端点。[Town07](../../methods/scene-scale-diffusion/results/structure-consistency/town07-endpoint-exposure-results.json) 和 [Town10](../../methods/scene-scale-diffusion/results/structure-consistency/town10-endpoint-exposure-results.json) 的端点不可与开发集 7 对相加。
- **PDD** 在 256 × 256 × 16 细网格上固定九块，各 128 × 128 × 16。F00 为中心优先选块，F10 为距边加权投票，F01 和 F11 分别在前两种结果上加保守道路约束。五窗道路 IoU 等权均值依次为 F00 67.05%、F10 68.83%、F01 67.66%、F11 69.25%。V3 是另一个历史参考策略。[统计汇总](../../experiments/pdd-final/results/recomputed_statistics.json) · [融合协议与负面影响](../../experiments/pdd-final/PDD_完整研究报告.md)
- **SSD 与 PDD 的 E2** 使用 Town07 Heavy 000000 开发首帧以及 Town07 Light 001424、Town10 Light 000609、Town10 Medium 000000 三个正式窗口。PDD 选用 V3-reference，按 2 × 2 × 2 有效非空众数投影到 SSD 网格。两侧以投影后的细参考评分，四窗等权。该组和 PDD 五组 F11 试验的样本、预测和参考均有差异。[四窗明细](../../methods/scene-scale-diffusion/results/structure-consistency/e2-four-window-scores.md)
- **SemCity** 区外零改动只指恢复标签后的交付结果。对比 [SC-2](../../methods/semcity/results/local-editing/sc2-per-output.json) 中 raw_outside_changes_before_restore 和 raw_outside_changes。SC-3 只对掩码内侧 5 格带执行修正，[逐输出复算](../../methods/semcity/results/local-editing/sc3-per-output.json) 与 SC-2 的样本、掩码、种子一一匹配。SC-4 以 B 区评分，[逐对记录](../../methods/semcity/results/local-editing/sc4-per-pair.json) 中半重叠与相离各 36 组。

## 3　PrITTI 试验批次与候选预算

一次扩散调用指一次完整生成，不等于一个去噪时间步。以下次数按策略单独运行的逻辑成本计，跨策略复用缓存时，实际新增调用更少。旧批的 A/B/C 与五步批的四策略是不同实验。

| 批次 | 初始样本与随机种子 | 预算与计数 |
|---|---|---|
| 早期 A/B/C | [4733](../pritti-evidence/pritti-outpaint/abc/comparison/2013_05_28_drive_0000_sync_val_4733/summary.json)、[4118](../pritti-evidence/pritti-outpaint/abc/comparison/2013_05_28_drive_0006_sync_val_4118/summary.json) 各两步，首次种子 0、1 | A 直接扩展，B 整块重试、C 局部重生成。B/C 每步至多额外 1 次，重试种子 10000、10001 |
| 旧批 100 帧 | [val 缓存的逐例状态](../pritti-evidence/pritti-outpaint/batch-100/state.json)，9 条序列。筛查种子 0，17 帧继续两步 | 每步首次种子 0、1。每个触发步骤再生成 3 种掩码 × 3 种子。首步 170 次，次步 35 次，两步合计 205 次，含额外 171 次。旧批汇总的 13/17 为首步采用 |
| 新批 100 窗 | 选窗种子 208。0009 和 0010 的 train 缓存，按 U-Net 的序列划分属留出集。首轮外扩种子 0，实际触发 12 + 4 窗 | 每例固定 9 个额外候选。共用池回放 1、3、5、9 前缀。16/16 代表配对材料齐全，2/16 才是严格通过数。轻量单独严检 0/16，全部回退。[逐例配对](pritti-audit.json) |
| 五步主批 | 24 + 16 个起点各跑种子 0，12 个起点再跑 73、314，共 64 组 | 原始每步 1 次，重选、仅修当前和写回每步最多 3 次，包含首抽。各策略独立折算 320、358、358、358 次。额外种子不是独立空间样本 |
| 十步试验 | 4 个预选起点，种子 0，独立列示 | 同五步预算。原始、重选、仅修当前、写回依次完成 4/4、0/4、1/4、1/4，调用 40、36、34、37 次 |
| 2964 视频展示 | 复用同一首步，基础种子 0。后续第 2–5 步沿用主批种子公式 | 原始每步 1 次，组合方案每步最多 4 次，允许前向候选回退。首步复用后分别新增 4、5 次。约 59 ms 是该例首步修复模块的一次计时，不代表模型平均耗时或全流程延迟。[展示脚本](../../methods/pritti/run_hero_2964_rollout.py) |
| 11227 出口筛查展示 | 复用前两步，从第 3 步开始筛查，后续实际选中种子 130、140、150 | [入口默认每步上限 3](../../methods/pritti/run_gated_extrapolation.py)，[选中候选](candidate-summary.json) 和[平面连通记录](route-connectivity.json)单列 |

### 接缝检测、候选验收与外扩终止条件

1. **接缝修复触发条件**　 [接缝检测](../../methods/pritti/abc_step.py)比较前块道路第 0 行和新窗口第 127 行。前块有路、新块同列无路，记为一列缺失。每列宽 0.25 m，连续至少 4 列触发。两批均按此触发。
2. **旧批候选采用标准**　 [选择逻辑](../../methods/pritti/candidate_selection.py)要求缺失列减少，接缝高差 P95 增幅不超过 0.05 m（首次有可比值时），保护区类别变化率不超过 2%，同类地面高差 P95 不超过 0.15 m。三档编辑带依次为窄、当前、宽，向新增侧延伸 2、4、8 个潜格。每档在首次种子上加 10000、20000、30000。新批九候选同序。
3. **新批独立验收标准**　 [独立检查](../../methods/pritti/feedback_evaluation.py)要求最长缺口小于 1 m、跨缝至少 4 列、接缝绝对高差 P95 不超过 0.35 m，保护区两项上限为 2% 和 0.15 m。轻量分支还要求已采用、保护区无变化、无新增建筑重叠。候选池内有合格解的样本仅 0009-2419 和 0010-701。其余 14 个样本的候选池均无合格解。
4. **连续外扩准入条件**　 [拓扑验收](../../methods/pritti/run_gated_extrapolation.py)要求贯通分量的入口、出口连续宽度均至少 4 格（1 m），覆盖原入口至少 80%。原边界无路时可跳过该判断。[四策略外扩](../../methods/pritti/run_feedback.py)先验收再修复。第 t 步（从 1 开始）的第 i 次尝试（从 0 开始）用种子 s + t − 1 + 10000i。通过[写回检验](../../methods/pritti/road_feedback.py)还需目标道路保留率至少 80%、缺失列减少、高差增幅合格、无新增建筑重叠、物体和受保护潜变量不变。

[终点路径计算](../../methods/pritti/feedback_geometry.py)的 0.35 m 约束作用于路径上的每一条相邻边。新批接缝严检使用的是跨缝列高差的第 95 百分位。两者数值相同，评价对象不同。

### 五步外扩的起始条件一致性检验

按起点和基础种子配对，从四个策略的第 1 步第 1 次采样读取 input.json，比较条件张量哈希、保留掩码哈希、种子、权重文件签名与采样配置等全部记录字段。四份记录相同的组与四份条件哈希相同的组在本批完全重合。[逐组结果](pritti-audit.json)中的 same_condition 标识该子集。此检查不保证后续各步输入相同。

| 固定种子 0，按首步记录分组 | 原始外扩到达 224 m | 三种验收策略各自到达 224 m |
|---|---:|---:|
| 首步一致，检查相邻高差 | 4/17 | 4/17 |
| 首步有差异，检查相邻高差 | 3/23 | 8/23 |
| 全部起点，检查相邻高差 | 7/40 | 12/40 |

首步一致的 17 组中，0009-442 仅原始外扩到达，0010-777 仅三种验收策略到达。若要估计单个模块带来的增益，应为各策略复用同一份初始条件和首抽结果，并在相同总调用预算下做新的配对试验。

## 4　数据复核与更新流程

在仓库根目录运行。前两条只读，第三条在更新结果时使用。

```bash
python -B scripts/audit_course_results.py
python -B scripts/audit_course_results.py --refresh-pritti
python -B scripts/audit_course_results.py --refresh-pritti --write
```

- 默认检查使用仓库内的 SSD、PDD、SemCity 证据、旧批记录和 [PrITTI 精简数据](pritti-audit.json)。它重新计算主表并对照 Markdown 和网页，无需推理环境。
- 完整检查另需 NumPy、SciPy，以及本机 outputs/pritti-feedback 和 outputs/pritti-road-repair 的原始文件。脚本核对每次尝试的配置、种子与预算，读取 trajectory.npz，分别计算平面和带高差约束的最远 X，并与保存的路径终点对照。原生缓存和大权重未打入仓库。
- `--write` 使用精简数据更新 Markdown 主表。若本地还有带标记的首页与已生成的阅读版，也会同步相应表格。更新阅读版需安装 Markdown。更改原始数据后需复核正文。

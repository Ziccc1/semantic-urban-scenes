# PrITTI 轻量道路修复实验

## 配对数据

从 KITTI-360 的 PrITTI 训练缓存预检 36 组，再导出 1,488 组 64 × 128 配对栅格。训练、验证和测试分别包含 1,008、240、240 组。按驾驶序列划分，训练使用 0000、0002、0004、0005、0006，验证使用 0003、0007，测试使用 0009、0010。每组记录来源帧和裁剪位置。完整道路指该窗在合成扰动前的缓存道路，保留原始标注的边界和缺失。自然终止类包含沿扩展方向自然离开的道路边缘。

每格 0.25 m，行号向 −X 增长，列号向 +Y 增长。源地面 mask 为 0 时有效，无效高度为 NaN。配对文件的 `complete`、`damaged`、`edit` 均为布尔数组，`edit=True` 表示允许修改。模拟接缝位于第 31、32 行之间，使用零基索引。第 32 行起为原侧，局部缺损只在第 31 行及其上方。全部配对通过形状、米制高度范围和编辑区外一致性检查。建筑占用由缓存中两个建筑类别的三维基元投影得到。 预检叠图（本地输出） · [配对清单](../experiments/pritti-evaluation/road-repair/pairs/manifest.json)

## 合成留出集

U-Net 有 66,997 个参数。输入为两侧受损道路、编辑掩码、有效地面、可见地面高度、相对最近观测道路的高差和建筑占用。受损位置的原道路高度只用于核验配对。16 轮训练用时 33.8 秒，RTX 4060 Laptop 上训练峰值 CUDA 分配量为 87.9 MiB。验证集选中第 16 轮及 0.60 概率阈值。用人工破坏的道路真值监督修复的做法参考了 Batra 等的连通性细化方法。 [Batra 等，CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Batra_Improved_Road_Connectivity_by_Joint_Learning_of_Orientation_and_Segmentation_CVPR_2019_paper.html)

| 第一阶段方法 | 编辑区 IoU | 接缝跨越列 IoU | 恢复的缺失像素 / 10,626 | 错补像素 | 有新增道路的负例 / 120 |
|---|---:|---:|---:|---:|---:|
| 无修复 | 49.45% | 52.39% | 0 | 0 | 0 |
| 逐列双端延伸 | 93.15% | 97.13% | 9,848 | 13 | 3 |
| U-Net | 97.43% | 98.10% | 10,305 | 47 | 9 |

误连按预测组件是否合并两个在真值中分离的原有道路组件计算。两种修复在留出集上的该指标、掩码外改动像素和新增建筑重叠均为 0。自然终止类的编辑区 IoU 从规则法的 93.62% 降至 66.02%，体现了补全偏好。图中 9938 帧恢复了局部断带，3368 帧靠建筑一侧仍有漏补。 [逐类指标](../experiments/pritti-evaluation/road-repair/model/synthetic_metrics.json) · 合成案例（本地输出）

## 已保存的生成接缝回放

从同一批 100 帧筛查触发的 17 帧读取第一步首次解码结果，沿用扩散基线记录。原块第 0 行和生成窗口第 127 行分别对应网格世界 X=64.00 m、64.25 m。缺失列口径与已有实验一致。

| 方法 | 缺失列合计 | 最长缺口中位数 | 改善帧 / 17 |
|---|---:|---:|---:|
| 无修复 | 399 | 2.00 m | 0 |
| 逐列双端延伸 | 399 | 2.00 m | 0 |
| U-Net | 375 | 1.50 m | 6 |
| 既有九候选扩散 | 182 | 1.25 m | 13 |

轻量回放在同机 CUDA 预热后，中位数 3.33 ms、P95 4.79 ms，覆盖道路候选计算与栅格门控。首轮 DiT-B 生成、权重加载、建筑投影和网格导出各有独立成本。九候选扩散第一步有 153 次额外调用，使用历史记录比较修复质量和调用预算。回放中 U-Net 有 2 个候选连通组件被误连规则拦截，采用结果的掩码外道路改动和新增建筑重叠均为 0。真实生成缺口没有完整道路真值。

4136 帧的缺失列从 20 降至 12，九候选扩散为 15。2905 帧的长缺口保留了 110 列，九候选扩散降至 0。若按第一步线上策略模拟，接受 6 帧 U-Net 结果，其余使用已有扩散结果，总缺失列为 245，额外扩散调用为 99 次。其中 2964 帧的 U-Net 从 84 降至 76 列，扩散从 84 降至 8 列，反映当前接受门槛的质量取舍。这 17 帧属于已知开发案例。 [逐帧对照](../experiments/pritti-evaluation/road-repair/replay/first_step_comparison.csv) · 同视角案例（本地输出）

### 达到筛查阈值以下的比例

百帧筛查以连续缺路至少 1 m 为触发条件。17 帧中，规则修复、普通 U-Net 和九候选扩散分别有 0、1、6 帧修复后低于 1 m。设定“通过当前几何门控且剩余缺口小于 1 m 才跳过扩散”，以已有候选模拟回退，仅 1 帧由轻量模块单独处理。额外扩散调用为 144 次，少于全量扩散的 153 次。缺失列合计均为 182。原始最长缺口达到 2 m 的 9 帧中，普通 U-Net 有 4 帧改善，0 帧达到 1 m 以下。该策略在回放中单独计数，线上入口仍使用原门控。

以每帧首次输出来计算完整生成窗的道路有无变化，普通 U-Net 共改动 132 格，扩散改动 5,136 格。以同一轻量编辑区作空间参照，区外变化分别为 0 和 3,042 格。扩散各候选使用不同大小的编辑掩码，并按各自掩码验收，区外计数衡量相同空间参照下的改动范围。 [同口径回放数据](../experiments/pritti-evaluation/road-repair/ablation/bce-dice/replay/first_step_comparison.json)

## soft-clDice 损失消融

沿用显式掩码小型 U-Net、相同数据分割、训练轮数和验证集阈值选择。各随机种子的普通 BCE＋Dice 与添加 0.25 倍 soft-clDice 的实验成对运行。soft-clDice 使用 24 次软骨架化迭代，先保留接缝两侧上下文进行骨架化，再只对编辑区内的骨架计分。 [Shit 等，CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Shit_clDice_-_A_Novel_Topology-Preserving_Loss_Function_for_Tubular_Structure_Segmentation_CVPR_2021_paper.html)

240 组留出集包含 2 个满足评价定义的完全断连组件。每个组件的上下锚点来自真值中同一条路，破坏后的道路在裁剪窗内失去这两组锚点之间的连通。接缝跨越列 IoU 可测局部连续性，对两个断连组件的恢复单独记录。

| 训练损失 | 编辑区 IoU 均值 | 跨接缝列 IoU 均值 | 完全断连恢复，每个种子 | 平均训练耗时 | 17 帧缺失列范围 |
|---|---:|---:|---:|---:|---:|
| BCE＋Dice | 97.43% | 97.95% | 2 / 2 | 35.1 秒 | 373–375 |
| BCE＋Dice＋0.25 soft-clDice | 97.53% | 98.09% | 2 / 2 | 79.2 秒 | 378–379 |

加入 soft-clDice 后，三组种子的编辑区 IoU 都小幅提高。跨接缝列 IoU 有两组提高、一组下降。真实生成回放中，三个种子的剩余缺失列均增加了 3–6 列。六组权重在最长缺口小于 1 m 的口径下均只通过 1 帧。当前主方法沿用普通损失。这里的合成缺损覆盖局部断带、路缘缩窄和错位，弯道没有单独分层。 [三组配对消融数据](../experiments/pritti-evaluation/road-repair/ablation/summary.csv)

## 论文样本量与扩展测试设计

样本量由主指标、可接受的不确定性和抽样单位决定。若估计一个二元事件的比例，在独立随机抽样且事件比例约为 50% 的条件下，1,000 与 2,000 个样本对应的 95% 近似误差分别为 ±3.1 与 ±2.2 个百分点。100 和 200 个样本的对应误差约为 ±9.8 和 ±6.9 个百分点。这些数字用于量级规划。KITTI-360 相邻窗有空间相关性，本文的 IoU 与恢复率使用配对空间块重抽样估计不确定性。 [比例样本量公式](https://online.stat.psu.edu/stat506/Lesson02) · [分割指标置信区间研究](https://arxiv.org/abs/2307.10926)

扩展测试固定已有训练权重、验证集阈值和规则。使用 0009、0010 两条留出序列，从 2,000 个未用作前期样本的源帧各取一窗，按 2 m 世界坐标小格去重。新窗口中心距离实际用于训练和验证的窗口中心至少 36 m。64 × 128 窗口在水平面上的外接圆直径约为 35.8 m。统计以两条序列共享的世界坐标网格划分 128 m 空间块，进行 4,000 次配对块 bootstrap，并用 256 m 块做敏感性核对。两条序列的覆盖范围限制了跨城市外推。

扩展集包含 300 组完整横断、300 组弯道横断、275 组局部缺损、275 组路缘缩窄、275 组错位，以及 575 组天然终止、建筑相邻或完整的负例。完整横断需核验真值道路连通、损坏后裁剪窗内上下锚点断连。弯道横断还要求接缝两侧拟合的走势至少相差 15°，并排除带明显分叉的横截面。完整横断子集用于评价恢复的连通组件。各类均衡配额用于比较方法在这些缺损上的表现。

扩展集实际得到 72 个 128 m 空间块，0009 有 1,301 窗，0010 有 699 窗。所用冻结模型在原验证集上选轮次和阈值。以 seed 51 主模型做配对比较，编辑区 IoU 较规则法提高 **3.61 个百分点**，95% 配对块 bootstrap 区间为 **[2.74, 4.52]** 个百分点。256 m 敏感性核对得到 29 块，区间为 **[2.51, 4.68]** 个百分点。

| 2,000 窗测试 | 无修复 | 规则法 | 普通 U-Net（seed 51） | soft-clDice U-Net（seed 51） |
|---|---:|---:|---:|---:|
| 编辑区 IoU | 19.13% | 93.59% | 97.20% | 97.43% |
| 弯道横断编辑区 IoU | 0% | 91.35% | 95.52% | 96.06% |
| 600 个完整横断组件接通 | 0 | 600 | 600 | 600 |
| 575 个负例中有新增道路的窗口 | 0 | 1 | 44 | 55 |

规则和普通 U-Net 均恢复了包含局部样例在内的 628 个可测断连组件。当前 600 个横断的二元连通率出现天花板效应，配对重抽样无法量化未观察到的失败模式。三个种子的 soft-clDice 编辑区 IoU 改变量为 +0.23、+0.01 和 −0.06 个百分点，只有第一组配对区间全部大于零。 [扩展集清单](../experiments/pritti-evaluation/road-repair/expanded-test/manifest.json) · [逐窗结果](../experiments/pritti-evaluation/road-repair/expanded-test/per_window.csv) · [配对区间](results/unet-expanded-test.json)

随后探索性新增 200 个 4–6 m 长断带，来自另外 200 个源帧和 61 个 128 m 空间块。其中 100 窗的道路走向与扩展方向夹角至少 35°。在这 100 个斜向断带上，规则与普通 U-Net 均成功接通两端，编辑区 IoU 分别为 48.84% 和 93.09%。对每个窗口取编辑带内真值道路覆盖最差的一行，两种方法的覆盖率中位数分别为 45.97% 和 90.12%。该宽度指标描述道路掩码的几何恢复。 [长断带逐窗结果](../experiments/pritti-evaluation/road-repair/long-gap-test/per_window.csv) · [指标汇总](../experiments/pritti-evaluation/road-repair/long-gap-test/results.json)

对于真实生成的扩散回退问题，论文的评估目标为 100–200 个来自不同路段的触发接缝，按原始最长缺口分层。旧批 100 帧得到 17 个触发结果，以这次比例估算，需要筛约 600–1,200 个初始帧才能获取上述触发量。该估算受新路段触发率影响。先锁定 0009、0010 各两个新验证帧作为生成试跑，任意两个入选帧的位姿距离大于 100 m，离前期百帧和 A/B/C 已知样本大于 64 m。 [生成试跑锁定清单](../experiments/pritti-evaluation/road-repair/holdout-generated/selection.json)

四帧均完成单步生成。7816 帧在原侧接缝有 28 列道路，首轮全部跨过接缝。其余三帧的原侧接缝无道路，四帧均低于 1 m 触发条件。按“原始地面缓存第 0 行至少有 4 列道路”预筛，旧百帧中保留 81 帧，涵盖全部 17 个已知触发案例。这一效率统计来自历史回放。按同一预筛口径并保留与已知筛查位置大于 64 m 的间隔，0009 和 0010 剩余的已编码验证缓存只有 11 个候选，集中在 1 个 128 m 空间块。真实接缝主实验需要先扩展验证的地理覆盖。 [四帧生成评分](../experiments/pritti-evaluation/road-repair/holdout-generated/results.json) · [剩余缓存候选清单](../experiments/pritti-evaluation/road-repair/holdout-generated/next_pool.json)

## 复现

在仓库根目录的 WSL 环境执行以下命令。轻量入口在一次 +X 解码后、构网格前尝试修改新增侧道路。候选需要改善缺失列指标，并通过高差、建筑和误连检查。生成接缝的可比道路高差 P95 最多增加 0.05 m。被拒绝时转入既有约束扩散分支。该入口只接收一个扩展步。采用 U-Net 时，修复结果用于道路栅格与网格导出，潜变量仍对应首次解码，尚未重新编码为后续扩展条件。

4136 帧已通过正式入口的单步运行。一次扩散调用后采用 U-Net，缺失列从 20 降至 12，最长缺口从 2.75 m 降至 1.50 m。逐点核实新增的 102 个道路栅格均写入最终道路网格，包含 8 个接缝栅格。该帧中心线采样为 227 个点，低于上游整段轨迹的 500 点阈值。 [实跑记录](../experiments/pritti-evaluation/road-repair/live-4136/visualizations/seed_0/scene_0_step_1/record.json) · 导出网格布局（本地输出）

对比同次生成的修复前后网格，新增道路栅格至少涉及 183 个新增路面的三角面。两个路块之间直接跨块的道路三角面数量仍为 0，俯视图中可见分块间的细缝。当前入口更新新增侧道路语义和路面网格。原语义配色对照直接用 Open3D 渲染两个 PLY。蓝灰色诊断图使用自定义配色，并裁到接缝附近，用于辨认网格边界。可用 `python methods/pritti/render_lightweight_repair.py outputs/pritti-road-repair/live-4136 --center-y -1.2` 重绘诊断图。 原配色全景与特写（本地输出） · 蓝灰色诊断图（本地输出） · [网格核验](../experiments/pritti-evaluation/road-repair/live-4136/mesh-verification/verification.json)

```bash
py=../env/bin/python3.9
"$py" methods/pritti/export_road_repair_pairs.py \
  --cache outputs/pritti-3d/cache/autoencoder_cache \
  --annotations ../dataset/dataset/data_3d_bboxes/train_full/2013_05_28_drive_0003_sync.xml \
  --output outputs/pritti-road-repair/pairs --counts 1008 240 240 --stride 12 --seed 51
"$py" methods/pritti/train_road_repair.py \
  --pairs outputs/pritti-road-repair/pairs --output outputs/pritti-road-repair/model \
  --device cuda --epochs 16 --width 12 --batch 12 --lr 0.001 --seed 51
"$py" methods/pritti/replay_road_repair.py \
  --batch outputs/pritti-outpaint/batch-100 \
  --checkpoint outputs/pritti-road-repair/model/road_unet.pt --output outputs/pritti-road-repair/replay
bash methods/pritti/run_abc.sh lightweight 2013_05_28_drive_0006_sync/val/4136 \
  outputs/pritti-road-repair/model/road_unet.pt outputs/pritti-road-repair/live-4136
```

复跑损失消融时，训练入口分别使用 `--seed 51`、`--seed 52` 和 `--seed 53`。普通损失保持默认参数，soft-clDice 组增加 `--cldice-weight 0.25 --cldice-iterations 24`。两种损失各用独立输出目录。逐个把生成的权重传给 `replay_road_repair.py`，即可复算缺口阈值、改动面积和两种回退策略的模拟统计。

```bash
"$py" methods/pritti/expanded_road_repair_test.py export \
  --cache outputs/pritti-3d/cache/autoencoder_cache \
  --annotations ../dataset/dataset/data_3d_bboxes/train_full/2013_05_28_drive_0003_sync.xml \
  --poses ../dataset/dataset/data_poses/poses_5_15_5.txt \
  --exclude-manifest outputs/pritti-road-repair/pairs/manifest.json \
  --output outputs/pritti-road-repair/expanded-test --seed 170
"$py" methods/pritti/expanded_road_repair_test.py evaluate \
  --pairs outputs/pritti-road-repair/expanded-test --ablation outputs/pritti-road-repair/ablation
```

导出长断带集时，在上述导出命令中加入 `--stress --seed 171 --exclude-test-manifest outputs/pritti-road-repair/expanded-test/manifest.json`，并指定一个新的输出目录。评价入口对两个测试集通用。

生成试跑使用锁定清单中的验证潜变量。将对应的 `sequence/val/frame/lvae_latent.gz` 复制到试跑目录的 `inputs` 下并保留相对路径。然后执行同一首步扩展和栅格评价。

```bash
holdout="$PWD/outputs/pritti-road-repair/holdout-generated"
bash methods/pritti/run_abc.sh batch-item A "$holdout/inputs" 1 "$holdout/run" 4
"$py" methods/pritti/evaluate_road_repair_screen.py --screen "$holdout" \
  --checkpoint outputs/pritti-road-repair/model/road_unet.pt
```

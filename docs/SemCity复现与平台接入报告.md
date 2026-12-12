# SemCity 复现与平台接入报告

## 摘要

本组固定 SemCity 官方提交 `5d317202a662df312a8db8f919ae436e5573e03b`，在 SemanticKITTI 上从头训练三平面自编码器和生成扩散模型。自编码器验证 mIoU 为 80.351%，随后编码得到 19,945 个有限的三平面表示，并完成 50,000 次扩散模型优化更新。正式评估使用 seeds 0–814 共 815 个生成结果；所有原生输出哈希互异，合计覆盖 19 个非空学习类。固定场景 `00/001335` 进一步完成五个 RePaint 输出，掩码外原始标签逐体素保持不变。

首次复现交付了 generation 与固定 inpainting 两个真实平台包；新增实验继续补充 SC-2/SC-3 和 SC-4 两个包，目前共四包。每包均保留 manifest、完整原生标签、浏览器展示 JSON、静态回退预览、权重哈希和证据索引。正式查看使用仓库根目录启动的三维页面，地址为 `http://127.0.0.1:8000/docs/?method=semcity&experiment=sc2#methods`，步骤见 [三维展示打开方式](三维展示打开方式.md)。

## 1. 与开题计划的对应关系

开题报告计划优先完成 SemCity 新场景生成，并在局部重生成和单次扩展中至少验证一项。本次完成了 SemanticKITTI 无条件场景生成和固定区域 RePaint，因此覆盖“新场景生成”和“局部重生成”两项核心任务，也完成了输入、掩码、输出、配置、日志、原生体素、类别映射、坐标转换和离线平台交付。

场景扩展（outpainting）与 SSC 补全细化未纳入正式交付：前者不能用当前 inpainting 结果替代，后者依赖外部场景补全预测。本成果满足并超过开题报告最低代表功能要求，但不宣称复现了 SemCity 论文的全部应用分支。

| 开题承诺 | 本轮结果 | 状态 |
|---|---|---|
| 新场景生成 | 815 个固定 seed 正式结果 | 完成 |
| 局部重生成或单次扩展至少一项 | 五个固定 seed RePaint | 完成（局部重生成） |
| 输入、掩码、输出、配置、日志、原生体素 | 两个真实离线包及云端全量记录 | 完成 |
| 类别映射、坐标转换、复现限制 | README、manifest 和本报告 | 完成 |
| 离线展示平台 | 静态预览与交互三维接入 | 完成 SemCity 专项接入 |
| Outpainting / SSC refinement | 不属于本轮正式范围 | 未实施，未冒充完成 |

## 2. 数据、表示和训练口径

- 训练集：SemanticKITTI sequences 00–07、09、10，共 19,130 帧。
- 验证集：sequence 08 中 `frame_id % 5 == 0` 的 815 帧。
- 原生体素网格：`256×256×32`，每格 0.2 m。
- 学习标签：20 类，learning ID 0 是 empty/ignored，1–19 是非空语义类。
- 三平面打包表示：`(16,160,160)`，不是输入体素网格，二者不可混写。
- `100 diffusion steps` 是扩散时间步；模型训练实际完成 `50,000 optimizer updates`，不是只训练 100 步。

### SemanticKITTI raw ID 到 learning ID

| Learning ID | 类别 | Raw ID 来源 |
|---:|---|---|
| 0 | empty / ignored | 0、1、52、99 |
| 1 | car | 10、252 |
| 2 | bicycle | 11 |
| 3 | motorcycle | 15 |
| 4 | truck | 18、258 |
| 5 | other-vehicle | 13、16、20、256、257、259 |
| 6 | person | 30、254 |
| 7 | bicyclist | 31、253 |
| 8 | motorcyclist | 32、255 |
| 9 | road | 40、60 |
| 10–19 | parking、sidewalk、other-ground、building、fence、vegetation、trunk、terrain、pole、traffic-sign | 44、48、49、50、51、70、71、72、80、81 |

AE mIoU 在上述 815 个验证帧上计算，忽略 learning ID 0，对 19 个非空语义类的 IoU 取平均。本轮选择第一个达到预声明 `mIoU ≥ 80%` 门禁且没有前景类别坍塌的真实 checkpoint。

## 3. 冻结配置

| 模块 | 正式配置 |
|---|---|
| AE | 128 hidden width、4 hidden layers、global batch 4、Adam 1e-3、CE + Lovász、milestones 30/40 |
| Diffusion | L2、100 timesteps、FP32、global batch 18、AdamW 1e-4 线性衰减、EMA 0.9999、50,000 updates |
| Generation | seeds 0–814，共 815 个样本，不挑 seed |
| Inpainting | `00/001335.label`，mask `[92,127)×[107,126)×[0,32)`，jump 20，resampling 5，seeds 0–4 |
| 评估 | 815 对 815、pyrender 1440×2048、torch-fidelity 0.4.0、KID 100 subsets × 815 |

多卡仅并行独立样本或保持全局 batch 18 的 DDP；未改变网络、损失、学习率、精度、训练更新次数、采样步数或正式样本数。

## 4. 验证环境与资源开销

| 项目 | 实际环境 |
|---|---|
| 操作系统 | Linux 5.15.0-139-generic，x86_64 |
| Python | 3.10.22 |
| PyTorch | 2.1.0+cu118 |
| CUDA build / driver | CUDA 11.8 build；NVIDIA driver 535.230.02（运行时报告 CUDA 12.2） |
| GPU | 8 × NVIDIA GeForce RTX 4090，单卡 24,564 MiB |
| AE 并行 | global batch 4，四卡正确性 smoke；正式 checkpoint 达标至 epoch 2 |
| Diffusion 并行 | 6 卡 DDP，local batch 3，global batch 18 |
| 推理显存观测 | 七卡并行 generation 时约 8.6–9.4 GiB/卡 |
| 云端全量工作区 | 约 52 GiB：diffusion checkpoints 45 GiB、AE 3.3 GiB、815 generation 3.2 GiB、renders 532 MiB、inpainting 23 MiB |

原训练 logger 未记录端到端 wall-clock 和训练峰值显存，因此不事后编造精确数值。checkpoint 时间显示 AE epoch 1 到 epoch 2 间隔约 39 分钟；diffusion 曾在 39k 处中断并精确续训，跨日完成 50k。代表性单样本耗时为 generation 2.26 秒，五个 RePaint 分别约 12.44–13.92 秒；这些推理耗时来自本机多进程运行记录。

## 5. 无条件生成结果

![SemCity seed 0 的冻结三维视图和原生俯视图](../methods/semcity/results/generation-seed-0000-overview.png)

815 个原生输出全部为 `256×256×32 uint16`，哈希互异且非空。每个单样本覆盖 7–19 个非空语义类，全部 815 个样本的集合覆盖 19 类；代表样本与整套结果采用不同的类别覆盖口径。

![seed 0 的单样本类别覆盖局限](../methods/semcity/results/generation-seed0000-limitation.png)

## 6. RePaint 局部重生成

![condition、固定 mask、seed 0 输出和变化区域](../methods/semcity/results/inpainting-condition-mask-output.png)

五个 seed 都只改变 mask 内部，mask 外原始 `uint16` 标签逐体素不变。官方代码会把完整 condition 映射到 20 个学习类，再逆映射为 canonical raw ID，导致 mask 外 1,785 个 raw alias 在保存时变化。本实现不改 mask 内生成结果，仅在最终序列化时恢复 mask 外的原始 raw ID，并记录恢复前计数。

![五个 RePaint seed 的同视角对照](../methods/semcity/results/inpainting-five-seeds.png)

![mask 内外逐体素变化统计](../methods/semcity/results/inpainting-change-statistics.png)

| Seed | Mask 内变化 | Mask 外变化 |
|---:|---:|---:|
| 0 | 2,106 | 0 |
| 1 | 2,210 | 0 |
| 2 | 1,948 | 0 |
| 3 | 2,167 | 0 |
| 4 | 1,961 | 0 |

## 7. 正式生成指标

![论文值、本次项目协议和项目门禁](../methods/semcity/results/generation-metrics-comparison.png)

| 指标 | 论文 Table 1 | 本次项目协议 | 项目门禁 | 判断 |
|---|---:|---:|---:|---|
| FID ↓ | 56.55 | 53.7774 | ≤ 67.86 | 通过 |
| KID ↓ | 0.040 | 0.037003 | ≤ 0.048 | 通过 |
| IS ↑ | 3.25 | 2.2506 | ≥ 2.60 | 未通过 |
| Precision ↑ | 0.39 | 0.2515 | ≥ 0.312 | 未通过 |
| Recall ↑ | 0.32 | 0.3571 | ≥ 0.256 | 通过 |

论文值来自 SemCity Table 1。项目门禁在训练前冻结为论文值的 80% 容差（下降型指标取 120% 上限），不是论文原值。本次 FID、KID 和 Recall 在数值上达到或超过论文表中结果，IS 与 Precision 仍有差距。论文未公开 pyrender 相机参数，本项目采用冻结的统一相机协议，因此对比用于说明当前复现效果，不宣称与作者评估环境完全等价，也未通过挑 seed、checkpoint 或相机来美化指标。

## 8. 交付边界

### 实现仓库内证据

- `methods/semcity/`：冻结配置、推理入口、补丁、结果图、成果说明和机器可读摘要。
- `examples/semcity/`：两个真实代表包，含完整原生标签、展示 JSON、manifest 和日志。
- `docs/project-site/assets/method-semcity-*.webp`：双击网页时使用的七张高分辨率真实体素俯视预览。
- `reproduction/semcity/SemCity-repro/`：修改后的上游源码、复现脚本、冻结配置、测试、精简日志与证据。
- `weights/semcity/`：本机最终 AE 与 diffusion EMA 权重；该目录由 Git 忽略，不进入源码提交。

### 云端全量证据

- `semcity/SemCity-repro/repro/evidence/`：数据、AE、triplane、diffusion、指标和交付证据。
- `semcity/SemCity-repro/repro/runs/`：完整 checkpoints、815 个结果、五个 RePaint 和正式渲染，约 52 GiB。

普通源码交付包不复制 52 GiB 工作区。本地仓库已接收其脚本、配置、精简证据和最终可推理权重；完整 checkpoint 历史、815 个批量原生结果与正式渲染仍保留在云端。权重按以下哈希校验：AE `f1a58f...cb3b`，diffusion EMA `f42f2a...e0a0`，完整值见 `reproduction-results.json` 和两个 manifest。

## 9. 平台接入与查看

SemCity 的正式展示是可旋转三维页面。在仓库根目录运行 `python -m http.server 8000`，浏览器打开 `http://127.0.0.1:8000/docs/`，进入「探索生成的街区」后点击 `SemCity`。页面加载 manifest 和展示 JSON，可旋转、缩放、俯视、自动旋转，并切换生成 seed 0、修补条件和五个 RePaint 输出。启动与操作步骤见 [三维展示打开方式](三维展示打开方式.md)，样例文件对应关系见 [SemCity 最终成果查看指南](../methods/semcity/查看最终成果.md)。

## 10. 个人贡献口径

负责 SemCity 官方实现审计、SemanticKITTI 数据检查、三平面自编码器与扩散模型从头训练、815 个正式样本生成与指标评估、五个固定 seed 的 RePaint 实验，以及原生标签保护和平台样例导出。平台部分完成了 SemCity manifest 接入、语义体素状态切换、掩码区域叠加、静态预览回退和交付校验；项目公共网页框架、其他方法的模型与素材不计入本人的 SemCity 贡献。

## 11. 多场景边界与重复编辑扩展

在冻结权重和原论文推理参数下，已完成 SC-1 至 SC-4。正式 SC-2 使用 sequence
08 的 60 个窗口、15 个空间块、boundary/control 两个等体积掩码和三个 seeds，
共得到 360/360 个成功输出；mask 外 raw 与 learning label 改动均为 0。总体
mask 内 Occupancy IoU 为 0.518861、Semantic mIoU 为 0.345991，其中
road/boundary 的两项指标为 0.819692 和 0.629326。

SC-3 的朴素区内边界修正使总体 Occupancy IoU 下降 0.017395、Semantic mIoU
下降 0.009910，是明确负结果。SC-4 完成 72 组 direct-B / A→B 对照和 216 次
扩散调用；相离掩码基本稳定，半重叠掩码下 A∩B 第一轮结果有 5.22% 被改写，
Semantic mIoU 平均下降 0.047809。sequence 08 未参与梯度训练，但属于验证序列，
因此上述结论不表述为严格未触碰测试集。完整协议、图表、资源开销和逐输出结果见
[SemCity 多场景边界与重复编辑实验报告](SemCity多场景边界与重复编辑实验报告.md)。

网页现已增加第三个真实包 `semkitti-08-000285-formal-boundary` 和第四个真实包
`semkitti-08-001210-sequential-overlap`，可切换正式边界、修正消融和重复编辑状态。
页面按 SC-2/SC-3/SC-4 分组，提供指标卡、局部聚焦和差异高亮。平台仍是冻结结果离线展示，
本轮没有实现任意用户 mask 的在线模型托管。

## 12. 结论

本轮已完成开题要求中的新场景生成、局部重生成和离线展示交付，并进一步完成多场景边界诊断、负结果消融和重复编辑稳定性实验。在本项目冻结协议下，FID、KID 与 Recall 的数值达到或超过论文表值，IS 与 Precision 仍有差距；论文未公开的相机协议使这些数值不能视为作者环境下的严格同条件复测。SemCity 部分已形成包含真实训练、正式多场景实验、逐输出证据和平台展示的完整交付。

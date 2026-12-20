# PrITTI 道路修复反馈与连续外扩

以下是历史批次。固定初始条件的两分支实验见[补充评测](../experiments/pritti-evaluation/README.md)。

> 本文保留原执行计划。实际完成的新批筛查为 100 窗，16 个触发案例的九候选均已补齐。原计划的 537 窗和 150 个触发上限不计入结果。[当前批次与预算](results/protocols.md) · [四方法结果](results/README.md)

本实验考察接缝修复在后续生成中的继承、跨块三维路面的连续性，以及轻量修复能减少的扩散调用。使用已有 PrITTI LVAE、DiT-B 和 `outputs/pritti-road-repair/model/road_unet.pt` 权重，全程在本机运行。新写回实现只优化局部地面潜变量，物体和受保护区域的潜变量保持逐元素一致。

## 已复核的证据

| 实验 | 可核对的结果 | 输出 |
| --- | --- | --- |
| 缓存配对与自训练模型 | 复用已导出的完整道路、合成缺损和编辑区。已有 2,000 个留出窗口，覆盖 72 个空间块。规则和主 U-Net 在编辑区的 IoU 为 0.936 与 0.972。主 U-Net 同时出现更多错误新增像素，分别是 108 与 1,373 个。 | `outputs/pritti-road-repair/expanded-test/results.json` |
| 端点反例 | 200 个长缺口窗口包含 209 对应连通端点、30 对应分离端点。缺损输入、规则、U-Net 分别连通 13、206、208 对。三个变体在这 30 对上的误连接数均为 0。 | `outputs/pritti-feedback/road-graph-paired-200/` |
| 写回前后解码 | 4136 的 102 个新增道路格中保留 93 个，新增建筑重叠为 0。首接缝缺失列从 20 降到 11，最长缺口从 2.75 m 降到 1.50 m。重新解码时原半区道路占用有 46 格变化，已承诺的上一块网格仍直接使用原块。 | `outputs/pritti-feedback/4136-building-gate/report.json` |
| 下一步继承 | 4136 写回后，实际重叠条件中有 1,248 个潜变量元素改变。同种子第二步里，展示修复组、写回组分别看到 14、98 个首步修复目标格。第二步新接缝最长缺口均为 0.25 m，高度差 P95 分别为 1.871 m、1.839 m。 | 同一报告的 `conditions` 与 `step2` |
| 三维补面 | 4136 的完整街区网格新增 26 个跨块道路三角面。导出可旋转的 PLY 和用相机对齐的整幅对照。 | `outputs/pritti-feedback/mesh-4136/` |
| 固定候选池开发回放 | 17 个历史案例使用同一候选池。9 次预算时，独立条件可接纳候选的窗口有 3 个，现有排序选中的候选在其中 2 个窗口达标。 | `outputs/pritti-feedback/replay-pool-dev/` |
| 有参考外扩 | 32 个候选中 23 个窗口达到相邻条带覆盖门槛。首个实际结果 `0009-4678` 的 8 m 邻接条带有 4,474 个有效格，直接外扩道路 IoU 为 0.960，入射角误差为 1.85°，匹配端点可达。 | `outputs/pritti-feedback/reference-cohort/` |

写回的目标保留率按是否保留道路且与目标路面高差不超过 0.25 m 计算。验收同时要求保留率至少 80%、接缝缺失列减少、接缝高度差 P95 增幅至多 0.05 m、无新增建筑重叠。第二步继承以同一重叠位置的道路占用计数，第二步新接缝单独计量。三维补面利用原生道路网格边界，逐对验证水平距离和高度差后才连面。

端点反例保留输入已观测的道路，用最近的已观测道路高度为新增格赋高。三维路径比较使用同一高度跳变门槛，避免仅凭二维接触把高低道路判成连通。

## 批次与验收顺序

1. **引导案例。** 4136 完成双分支实测。2905 和 2964 复用缓存的基线潜变量，11227 按同配置重新生成首步。每例记录修复是否可采用、写回是否通过，以及可用时的第二步配对结果。列表固定在 `methods/pritti/feedback_pilots.json`。
2. **正式连续外扩。** 首批 24 起点和追加 16 起点跑四组五步，同一场景和重复种子配对。另存 12 起点的两个补充种子，以及 4 起点的十步外扩。`direct` 每步至多 1 次生成，另外三组至多 3 次候选生成。相同条件与同种子的候选跨分支复用，报告同时记录每个策略独立运行时的调用数和实验实际生成数。失败分支保留最后一个可用完整网格。自然尽头候选中，目前只有 1 个具备高覆盖率且参考条带中道路为零，先作为观察到的无跨界道路对照。追加批次用三类常见结构补足样本量，自然尽头只能做案例比较。
3. **真实触发和扩散费用。** 先用 100 个固定顺序的窗口直接外扩，记录触发率及规则与 U-Net 的几何验收。扩展清单共 537 个候选，保留原 100 窗口的顺序。每个真实触发案例补齐固定的 3 个编辑带、每带 3 个种子的扩散候选。在同一独立验收标准下比较轻量优先与直接扩散，在 150 个触发或清单耗尽时停止。主报告列出实际完成数和空间块数。
4. **有参考外扩。** 参考使用同序列附近姿态对齐的标注栅格，投影到原始输入切线之外 0.25–8 m。每格至少两次观察并达到语义共识，覆盖率至少 35% 的有效窗口进入近接缝评估。参考仅在评分端读取。导出道路 IoU、入射角、跨界端点可达率和高度误差。当前脚本对第一个接缝处理真实条带，多步参考仍需连续标注支持。
5. **连续街景。** 在同一 PrITTI 五步场景的三个轨迹段，各比较 24 张逐帧生成图与深度、语义遮挡约束的相邻帧重投影。对照使用相同相机与场景，输出两组动图和共同可见像素的重投影误差。三个轨迹段共用一个几何场景，完成后按轨迹段报告。

## 在本机复查与续跑

下面命令在仓库根目录的 WSL 中执行。生成过程使用可恢复的潜变量缓存，`series.status` 记录百窗预筛，`pending.status` 记录后续队列。`screen/*/screen.json` 只在对应窗口的结果写完后出现。

~~~bash
out=outputs/pritti-feedback
poses=../dataset/dataset/data_poses/poses_5_15_5.txt
python=../env/bin/python3.9
bash methods/pritti/run_feedback.sh "$out/4136-building-gate"
"$python" methods/pritti/prepare_feedback_cases.py . "$poses" "$out/screen-100.json"
"$python" methods/pritti/prepare_feedback_cases.py . "$poses" "$out/screen-extended.json" --limit 650
"$python" methods/pritti/prepare_feedback_cases.py . "$poses" "$out/rollout-proposed-v2.json" --task rollout --limit 1200 --spacing 8
"$python" methods/pritti/feedback_reference.py build-batch . "$poses" "$out/rollout-proposed-v2.json" "$out/reference-cohort"
"$python" methods/pritti/prepare_feedback_rounds.py rollouts "$out/rollout-proposed-v2.json" "$out/reference-cohort/index.json" "$out" --reserve "$out/screen-extended.json"
bash methods/pritti/run_feedback_series.sh "$out" "$out/4136-building-gate"
bash methods/pritti/run_feedback_pending.sh "$out"
~~~

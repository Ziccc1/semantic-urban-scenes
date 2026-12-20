# SemCity 多场景边界与重复编辑实验报告

冻结实验完成日期：2026 年 12 月 8 日
报告更新日期：2026 年 12 月 9 日

## 1. 实验目的与复现边界

本轮在已完成的 SemCity 从头训练、815 个无条件生成和固定五 seed RePaint 基础上，补充开题主线所需的多场景边界连续性、边界修正消融和重复编辑稳定性。训练权重完全冻结，没有重训、挑 checkpoint、缩短采样或改变论文推理参数。所有新增 RePaint 均使用 100 diffusion steps、jump 20、resampling 5 和 FP32；五卡只按独立样本分片。

实验使用 SemanticKITTI sequence 08。该序列不参与梯度训练，但曾用于 AE 验证和训练监控，因此本报告将结论表述为“验证序列上的空间与场景类型泛化”，不宣称严格未触碰测试集。实验不是 outpainting，也不代表复现了 SemCity 论文的全部应用。

冻结权重：

| 模块 | 文件 | SHA-256 |
|---|---|---|
| Triplane AE | `2_miou=80.351.pt` | `f1a58fdc49815f4d7091e36686725ad5f8cb9ba89920454a7df85c8bea30cb3b` |
| Diffusion EMA | `ema_0.9999_050000.pt` | `f42f2aa5a9829107bc66e82c687ed34a39b9249ee63bfa876cc25792c2c1e0a0` |

## 2. 冻结协议

SC-2 正式协议包含 60 个窗口，按 road、building、mixed 各 20 个分层，覆盖 15 个 100 米空间块。同一块同一类型最多选择 4 帧，入选帧沿轨迹至少相隔 10 米。每窗设置一个跨结构边界的 boundary mask 和一个等体积 control mask，尺寸均为 `32×20×32`，使用 seeds 0、1、2，共 360 个输出。

最初候选会在停车片段中选入过多高度相关帧，因此在正式运行前主动废弃。最终协议哈希为：

`f3501558cf84255ae48622877eabe0318035a12e0139243a0f5b770a50d14aa7`

SC-4 从 SC-2 中预选 24 窗，其中 12 个使用相离 A/B 掩码，12 个使用半重叠掩码。固定三组 seed 对 `(0,100)`、`(1,101)`、`(2,102)`；每组比较 direct-B 和 A→B，总计 72 组、216 次扩散调用。协议哈希为：

`9b15d42fafb2eb67c9fd37385ae2cfd0130a9798858c41477ce161ba74433d94`

## 3. SC-1 固定五 seed 诊断

原固定案例 `00/001335` 的五个输出均满足 mask 外 raw label 零改动。mask 内均值如下：

| 指标 | 均值 |
|---|---:|
| Occupancy IoU | 0.586543 |
| Semantic mIoU | 0.390513 |
| Seed 两两学习类一致率 | 0.958495 |
| 逐体素熵 | 0.070766 bits |

该案例证明保护区契约成立，但一个场景的五次采样不能替代多场景泛化验证，因此 SC-2 才是本轮正式边界实验。

## 4. SC-2 多场景边界诊断

保护区统计取恢复原始区外标签之后的交付结果。逐例记录中，恢复前的 `raw_outside_changes_before_restore` 在全部 360 例均大于 0。区外零改动反映的是最终输出的保护机制。

360/360 输出成功，失败数为 0；所有输出 mask 外 raw label 和 learning label 改动均为 0。总体结果：

| 指标 | 均值 |
|---|---:|
| Mask 内 Occupancy IoU | 0.518861 |
| Mask 内 Semantic mIoU | 0.345991 |
| 内侧 5 voxel 环带 Occupancy IoU | 0.554011 |
| 内侧 5 voxel 环带 Semantic mIoU | 0.378256 |
| 120 个 seed 组两两一致率 | 0.939026 |
| 120 个 seed 组逐体素熵 | 0.084579 bits |

![SC-2 场景类型和掩码角色分层](../methods/semcity/results/local-editing-sc2-strata.png)

主要分层结果：

| 场景 / mask | 输出数 | Occupancy IoU | Semantic mIoU | 关键结构指标 |
|---|---:|---:|---:|---|
| road / boundary | 60 | 0.819692 | 0.629326 | 道路连接率 1.000 |
| road / control | 60 | 0.349073 | 0.236051 | 部分 control 本身几乎无目标前景 |
| building / boundary | 60 | 0.501810 | 0.240617 | 内环 building edge F1 0.633479 |
| building / control | 60 | 0.500371 | 0.374752 | 内环 Semantic mIoU 0.420769 |
| mixed / boundary | 60 | 0.567712 | 0.356663 | 道路连接率 1.000 |
| mixed / control | 60 | 0.374505 | 0.238538 | 多类混合区波动较大 |

road/boundary 的结果明显最好，说明已有道路结构跨越掩码边界时，RePaint 能较稳定地恢复连续路面。建筑边界语义 mIoU 较低，显示几何占据恢复与精确类别恢复并不等价。control mask 用来控制掩码体积和同帧差异，并非保证与 boundary mask 具有相同前景量；因此两者差值是诊断性对照，不应解释为单一处理效应的无偏因果估计。

![代表性成功、失败和修正案例](../methods/semcity/results/local-editing-representative-success-failure.png)

代表性成功案例是 `08/000285` boundary seed 2，mask 内 Semantic mIoU 为 0.9166；同帧 control seed 0 的目标前景为空且指标为 0，作为指标失效/稀疏案例保留，不从正式结果中删除。

## 5. SC-3 区内边界修正消融

修正规则只允许修改 mask 内侧 5 voxel 边界带，不读取 mask 内真值，不覆盖已有非空预测，只将空体素填充为同 z 平面最近的受保护 road/building 类。360 个结果中 216 个触发，共修改 127,313 个体素；mask 外改动仍为 0。

![SC-3 边界修正相对原结果的变化](../methods/semcity/results/local-editing-sc3-correction-delta.png)

| 指标 | 原版 | 修正后 | 差值 |
|---|---:|---:|---:|
| Mask 内 Occupancy IoU | 0.518861 | 0.501466 | -0.017395 |
| Mask 内 Semantic mIoU | 0.345991 | 0.336081 | -0.009910 |
| 内环 Occupancy IoU | 0.554011 | 0.529617 | -0.024395 |
| 内环 Semantic mIoU | 0.378256 | 0.365879 | -0.012376 |

这是正式负结果：简单最近邻填空在总体上恶化质量，不能包装为方法改进。它只在 building/boundary 的内环 Semantic mIoU 上得到 `+0.010789`，但该局部收益不足以抵消 road 和 mixed 场景的退化。结论是：边界后处理必须具有类别与结构感知，不能把保护区类别直接向编辑区传播。

## 6. SC-4 重复编辑与顺序效应

72/72 组成功，216/216 次调用完成。允许区并集外 raw 改动为 0，A∖B 在第二步后的 raw 改动也为 0，说明两轮编辑仍严格遵守保护区契约。

![SC-4 相离与重叠掩码顺序效应](../methods/semcity/results/local-editing-sc4-sequential.png)

| 指标 | 相离掩码 | 半重叠掩码 |
|---|---:|---:|
| Direct-B Semantic mIoU | 0.473171 | 0.377906 |
| A→B Semantic mIoU | 0.481326 | 0.330097 |
| A→B 相对 Direct-B Semantic mIoU 差值 | +0.008155 | -0.047809 |
| Direct-B 与 A→B 在 B 内学习类变化率 | 0.004695 | 0.035405 |
| A∩B 第一轮结果被覆盖率 | 不适用 | 0.052205 |
| B 内环顺序相关变化率 | 0.004647 | 0.035339 |
| A∖B 第二步变化率 | 0 | 0 |

相离掩码下，第一次编辑仅通过全场景重新编码带来很小的第二步差异，平均语义 mIoU 没有下降。掩码重叠时，第一轮结果成为第二轮的可编辑条件，5.22% 的重叠有效体素被改写，B 内语义 mIoU 平均下降 0.0478。由此可见 SemCity 的逐步编辑不是交换操作；保护区契约能保证“哪里不能改”，但不能保证重叠编辑的历史结果保持不变。

AE 单次全场景 encode/decode 的学习类变化率约为 1.87%–1.90%。该值是整个有效场景上的表示往返误差，不是保护区泄漏；实际序列化输出会恢复 B 外原始 raw label。它解释了为什么即使 A/B 相离，direct-B 与 A→B 仍可能在 B 内出现少量差异。

## 7. 资源开销

| 批次 | 规模 | 累计单卡计时 | 峰值 CUDA 分配 |
|---|---:|---:|---:|
| SC-2 | 360 输出 | 2289.32 s | 5.24 GiB |
| SC-3 | 复用 360 输出，0 次扩散 | 后处理 | CPU 离线规则 |
| SC-4 | 72 组、216 次扩散 | 1410.17 s | 10.87 GiB |

正式批使用五张 RTX 4090 并行独立样本。累计单卡计时是各任务 GPU 时间之和，不是五卡墙钟；多卡不改变网络、权重、随机种子、采样步数或单样本计算流程。

## 8. 网页与证据查看

在仓库根目录执行：

```bash
python -m http.server 8000
```

浏览器打开 `http://127.0.0.1:8000/docs/?method=semcity&experiment=sc2#methods`。SemCity 页面按基础复现、SC-2、SC-3 和 SC-4 四个实验页签组织；正式实验默认聚焦掩码区域，并提供新增/删除/类别变化的差异高亮。

- `正式案例条件`；
- `正式原版 seed 0–2`；
- `修正消融 seed 0–2`。
- SC-4 的 `Edit-A`、`Direct-B`、`A→B`、顺序差异和第二步改写。

SC-2/SC-3 平台包位于 `examples/semcity/semkitti-08-000285-formal-boundary/`；SC-4 平台包位于 `examples/semcity/semkitti-08-001210-sequential-overlap/`。两包均保留完整原生标签、展示 JSON、冻结协议、逐输出指标、权重哈希和日志。网页限点只影响显示，所有指标均由完整 `256×256×32` 原生体素计算。

机器可读结果位于 `methods/semcity/results/local-editing/`：

- `sc2-per-output.json/csv`、`sc2-seed-stability.json` 和 block bootstrap；
- `sc3-boundary-correction-index.json`、逐输出结果和 block bootstrap；
- `sc4-per-pair.json/csv` 与 `sc4-summary.json`；
- `resource-summary.json`。

## 9. 最终结论

本轮完成了计划中的 SC-1 至 SC-4，没有重训或降低论文推理质量。SC-2 用 60 窗、15 个空间块和 360 个输出将单案例 RePaint 扩展为多场景证据；SC-3 证明朴素边界填充总体无效；SC-4 量化了重叠编辑的历史改写与性能下降。最终可支持的结论是：SemCity 能严格保护掩码外标签，并能在道路边界上较稳定地局部恢复，但建筑语义和重叠顺序编辑仍是明显薄弱点。

# PrITTI 补充评测

[四方法实验总报告](../../docs/results/README.md) · [轻量道路修复](../../docs/PrITTI轻量道路修复实验.md) · [模型环境](../../methods/pritti/README.md) · [生成与评分](../../scripts/pritti_a800/README.md)

在仓库根目录用 Python 3.9 或更新版本复核已归档的结果。两条命令均无需 GPU、模型权重或原始场景。

```bash
python -B experiments/pritti-evaluation/verify.py
python -B scripts/audit_course_results.py
```

第一条命令按种子重建生成样本编号，检查参考样本编号和已发布分数，按逐例记录重算五步结果。第二条检查四方法历史报告的 13 行主表。重新渲染、运行特征模型和从三维网格搜索路径需另行准备原始数据。

## 生成基准

按 [DiT-B 生成配置](generation/protocol.json) 在 A800 上以批量 96、250 步、引导系数 1.0 生成 50,000 例，共 521 批。每批的随机种子为批次起始编号。低、中、高植被条件分别为 16,667、16,667、16,666 例。

按升序编号，以随机种子 0 无放回抽取 [1,000 个生成样本](generation/samples-ids.json)，云端渲染。参考端从 KITTI-360 训练位姿最远点采样 [1,000 例](generation/ref-ids.json)，本地渲染。两端均为 256 × 256 俯视图，采用相同的上游渲染函数，OpenGL 后端不同。上游先渲染生成池再抽样，本次提前固定编号，失败后重试同一编号。保留[两组像素和云端压缩包摘要](generation/verified.json)。

| 指标 | [课程复现](generation/scores.json) | [论文表 3，DiT-B](https://arxiv.org/html/2506.19117v2#S4.SS2) |
|---|---:|---:|
| FID ↓ | 81.4111 | 73.952 |
| sFID ↓ | 165.9954 | 未列出 |
| IS ↑ | 3.8172 | 3.856 |
| Precision ↑ | 0.6650 | 0.712 |
| Recall ↑ | 0.4090 | 0.491 |

使用官方评分器 FPS 模式，近邻数为 3，TensorFlow CPU 2.17.1，NumPy 1.26.4。分数取自评分日志。结果反映一次抽样下的生成分布，与道路连通实验分开解释。

## 五步外扩

[任务清单](rollout/primary.json)包含固定种子 0 的 40 对起点。每对起点的首步条件摘要相同。两组都执行候选验收与局部修复，差别在于通过验收的修复是否更新下一步条件。初始范围 64 m，最多沿同一方向推进五次，每次 32 m。所有起点均纳入分母，包括提前停止的样本。

| 分支 | 生成到 224 m | 平面连通 | 相邻高差 ≤ 0.35 m 且连通 | 扩散调用 |
|---|---:|---:|---:|---:|
| 仅修当前输出 | 14/40 | 13/40 | 12/40 | 213 |
| 修复并写回 | 14/40 | 13/40 | 12/40 | 213 |

[逐例明细](rollout/primary-pairs.csv)中，0009-1259 的平面路径到达 X = 224 m，加入相邻高差限制后最远达到 X = 192 m。X 表示纵向坐标。该判据仅评价道路栅格连通性。

[三对写回记录](rollout/primary-matched-retention.csv)中只有 0009-11304 在下一步还有可配对观测的修复目标。两组均保留 4 格中的 1 格。其余两对缺少后续观测，表中留空。这批结果未显示写回增益，有效观测过少，无法据此判定两组等效。

[修复事件](rollout/primary-retention.csv) · [统计汇总](rollout/primary-summary.json) · [实验时的输入文件摘要](rollout/run-inputs.json)

具备已预处理的 KITTI-360 输入、起始潜变量及自训修复权重后，可在 Linux 或 WSL 中按以下步骤重新推理。命令会占用 GPU。历史筛查、追加种子和本批配对分开统计。

```bash
out="$PWD/outputs/benchmark/pritti-reproduction"
mkdir -p "$out"
cp experiments/pritti-evaluation/rollout/primary.json "$out/primary.json"
export PRITTI_CANDIDATE_SEEDS=3
bash methods/pritti/run_feedback.sh "$out/rollouts" --manifest "$out/primary.json"
../env/bin/python3.9 -B scripts/pritti_followup.py primary "$out"
```

## 复核范围

[道路修复记录](road-repair/)提供训练配对索引、合成测试、消融、生成接缝评测和局部网格检查结果。运行清单记录实验当时的代码与权重摘要。仓库中的脚本后来调整了连接配置、续跑检查和报告路径，部署时需生成独立的运行清单。原始数据、模型、全量生成池、参考图和云端日志留在实验存储中。

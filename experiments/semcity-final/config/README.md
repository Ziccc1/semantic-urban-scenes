# SemCity 执行计划与复跑

## 资源与步骤

本组仓库以 `method/semcity` 的 `edbcaafd154d0d7877c63153b3757f7b7a606a4a` 为基线；独立复现仓库为 `5d317202a662df312a8db8f919ae436e5573e03b` 加既有复现适配。Linux、Python 3.10.22、PyTorch 2.1.0+cu118、CUDA 11.8、RTX 4090 24 GiB。训练配置种子 2024，扩散训练 50,000 次优化更新，推理 100 时间步；不重训、不调整模型参数、不挑种子。两份权重及 SHA-256 见 [基线记录](../../../methods/semcity/reproduction-results.json)及[冻结配置](overlap.json)。

| 阶段 | 目标、资源及计时 | 完成条件 |
|---|---|---|
| 1 已完成 | CPU 核原 815 组、权重与 24 窗；旧归档不覆盖 | 72 个直接 B 哈希匹配，96 组 A/B 有效覆盖通过 |
| 2 已完成 | SC-5 单卡 FP32，batch 1，RePaint jump=20、resampling=5，每对恰好 2 次调用，合计 576 次，约 2.7 GiB | 288 对完整；12 对与历史 A 位置完全一致，其 A 及 A→B 输出逐字节复验均通过 |
| 3 已完成 | SC-6 两张卡，各单进程 batch 1，种子交替分片，每片 1,628 个，新增约 13 GiB | 双方各 4,071 份原生标签、参考有效位图、归档图编号通过；不改原归档 |
| 4 待统一渲染 | 邵子翀；给一张空闲 GPU、EGL 和 ≥5 GiB 新图空间，先核两侧首图、再全量，建议预留 1–2 小时 | 8,142 张 2048×1440 RGB PNG、两份协议、完整图像清单；失败或少一张就不计分 |
| 5 待计分与互审 | 王婧秋；独占 GPU、足够主存和预缓存 Inception 权重，暂留 30–60 分钟；另留 30 分钟互审 | 检查全量图名和协议，单次计算五项，与归档分列；邵子翀交叉复核，陈云舒登记 |
| 6 可选 | [CarlaSC 审查](../CarlaSC可行性.md)已完成 | 缺权重则停止，不阻塞主线 |

SC-5 每对计时包含两步生成、保护写回、落盘及部分核验，不含加载模型和后续评分。累计 3,639.89 秒，约 60.7 分钟，峰值为 PyTorch 已分配约 5.23 GiB，非整卡峰值。SC-6 逐例采样到原生落盘累计 5,047.83 秒，约 1.55 秒/例，两卡均分折合约 42 分钟，非完整墙钟。阶段 4–5 是排期预算，不是实测，不含等卡、传输和返工；可用前 50 张耗时外推。归档两侧 PNG 合计约 464 MiB，全量同密度预计约 2.3 GiB。

## 执行入口

从小组仓库根目录用 Bash 执行。已有结果优先复核。仅第一条离线检查不要求服务器数据、GPU 或第三方包（Python ≥3.10）。其余命令依赖 [原件目录](../raw/README.md) 和已有 SC-4 归档。SC-5 及清单重建会写本目录的派生表，先在副本复算。

```bash
python3 -B experiments/semcity-final/scripts/check.py
W="$(realpath ../semcity)"
P="$W/env/bin/python"
R="$W/SemCity-repro/repro/runs"
S=experiments/semcity-final/scripts
"$P" -B "$S/full.py" archive --root "$R/renders"
"$P" -B "$S/overlap.py" freeze --workspace "$W"
"$P" -B "$S/score.py" --workspace "$W"
"$P" -B "$S/inventory.py" --workspace "$W"
```

freeze 在已有冻结表时仅校验，不改掩码。若需重建，先在独立副本准备好原有数据、SC-4 及权重，并确保两个新增输出目录不存在。按实际分配设置 GPU 编号，不占用他人的卡。SC-5 可断点续跑；SC-6 原生成脚本会覆盖同名文件，不能在已有成果上重跑。两分片分别在两个终端运行下方生成命令，第二个终端将 i 设为 1，并使用另一张获分配的卡。

```bash
CUDA_VISIBLE_DEVICES="${EDIT_GPU:?指定编辑卡}" "$P" -Bu "$S/overlap.py" run --workspace "$W"
i=0
CUDA_VISIBLE_DEVICES="${GEN_GPU:?指定生成卡}" "$P" -Bu "$W/SemCity-repro/repro/scripts/generate.py" \
  --data-root "$W/data/dataset/sequences" --ae "$R/ae-paper/2_miou=80.351.pt" \
  --diffusion "$R/diffusion-paper/ema_0.9999_050000.pt" --output "$R/generation-4071-extra" \
  --first-seed 815 --last-seed 4070 --num-shards 2 --shard-index "$i"
```

## 待办：统一渲染与全量计分

原 `--validation-root`、`--generation-root` 和旧计分入口均限 815。新入口重核原件后按清单显式传入原渲染器，拒绝已有输出目录；默认全量重渲。使用 pyrender 0.1.45、trimesh 5.2.2，[冻结相机](render_protocol.json)，全部体素。须由渲染负责人确认 EGL 绑定到获分配的设备。若另机渲染，回传图像、协议及 images-4071.csv，与原始 ID 交叉复核；verify 只核格式、编号、协议及清单哈希，不能从图片内容反推出原始种子。

```bash
OUT="$R/renders-4071"
"$P" -Bu "$S/full.py" render --workspace "$W" --root "$OUT"
"$P" -Bu "$S/full.py" verify --root "$OUT"
CUDA_VISIBLE_DEVICES="${SCORE_GPU:?指定计分卡}" "$P" -Bu "$S/full.py" score --root "$OUT"
```

全量计分建议沿用 torch-fidelity 0.4.0、默认随机种子 2020、batch 64、KID 100 组 × 815（这次从 4,071 个样本池抽取）。先与组内确认该口径再运行 score。生成侧为 input1，参考侧为 input2。新结果仅写到 OUT/metrics-4071.json，不能覆盖 815 归档。未回传全量图片前不得登记新分数。

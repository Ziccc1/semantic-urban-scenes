# SemCity 执行计划与复跑

## 资源与步骤

本组仓库以 `method/semcity` 的 `edbcaafd154d0d7877c63153b3757f7b7a606a4a` 为基线；独立复现仓库为 `5d317202a662df312a8db8f919ae436e5573e03b` 加既有复现适配。Linux、Python 3.10.22、PyTorch 2.1.0+cu118、CUDA 11.8、RTX 4090 24 GiB。训练配置种子 2024，扩散训练 50,000 次优化更新，推理 100 时间步；不重训、不调整模型参数、不挑种子。两份权重及 SHA-256 见 [基线记录](../../../methods/semcity/reproduction-results.json)及[冻结配置](overlap.json)。

| 阶段 | 目标、资源及计时 | 完成条件 |
|---|---|---|
| 1 已完成 | CPU 核原 815 组、权重与 24 窗；旧归档不覆盖 | 72 个直接 B 哈希匹配，96 组 A/B 有效覆盖通过 |
| 2 已完成 | SC-5 单卡 FP32，batch 1，RePaint jump=20、resampling=5，每对恰好 2 次调用，合计 576 次，约 2.7 GiB | 288 对完整；12 对与历史 A 位置完全一致，其 A 及 A→B 输出逐字节复验均通过 |
| 3 已完成 | SC-6 两张卡，各单进程 batch 1，种子交替分片，每片 1,628 个，新增约 13 GiB | 双方各 4,071 份原生标签、参考有效位图、归档图编号通过；不改原归档 |
| 4 本地完成 | EGL 设备 0、2、5 各一个进程；8,142 张 2048×1440 RGB PNG，约 2.3 GiB | 逐图解码、两份协议、哈希与 ID 核对通过；排除 0 |
| 5 本地完成，待互审 | CPU 分别计算同编号 815/侧和全量 4,071/侧的五项分数 | 结果与归档分列；待邵子翀复核统一渲染和样例、陈云舒登记 |
| 6 可选 | [CarlaSC 审查](../CarlaSC可行性.md)已完成 | 缺权重则停止，不阻塞主线 |

SC-5 每对计时包含两步生成、保护写回、落盘及部分核验，不含加载模型和后续评分。累计 3,639.89 秒，约 60.7 分钟，峰值为 PyTorch 已分配约 5.23 GiB，非整卡峰值。SC-6 逐例采样到原生落盘累计 5,047.83 秒，约 1.55 秒/例，两卡均分折合约 42 分钟，非完整墙钟。全量首张 PNG 至清单落盘约 17 分 34 秒，不含启动及预检。全量计分和渲染有重叠，不据文件时间估算独立计分耗时。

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

## SC-6：全量渲染、同编号复算与全量计分

原 `--validation-root`、`--generation-root` 和旧计分入口均限 815。新入口用原渲染器的显式文件列表，按行号对设备数取余分片，同时核验原件；拒绝已有渲染目录。使用 pyrender 0.1.45、trimesh 5.2.2，[冻结相机](render_protocol.json)，全部体素。预检种子 0、帧 08/000005 与历史 PNG 分别有 4、1 个像素不同（每张 2,949,120 像素），因此没有直接拼接旧图。原始协议只更新每侧数量。EGL 编号为本次运行记录，复跑前须按本机分配调整。仅复核时跳过 render。

```bash
OUT="$R/renders-4071-reproduction"  # 新目录；只核验已有图时使用 renders-4071，跳过 render 和 score
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$P" -Bu "$S/full.py" render --workspace "$W" --root "$OUT" --egl-devices 0 2 5
"$P" -Bu "$S/full.py" verify --root "$OUT"
"$P" -Bu "$S/verify_pixels.py" --root "$OUT"
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=4 "$P" -Bu "$S/full.py" score --root "$OUT" --cpu --replay
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=4 "$P" -Bu "$S/full.py" score --root "$OUT" --cpu
```

计分使用 CPU、torch-fidelity 0.4.0、随机种子 2020、batch 64、KID 100 组 × 815（全量时从 4,071 个样本池抽取）。生成侧为 input1，参考侧为 input2。Inception 权重 SHA-256 为 `6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2`，PR 使用 VGG16 `fc2_relu`、第三近邻，权重 SHA-256 为 `397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0`。每个规模一次整体计分，不平均分片。实际全量命令追加了 `--stream`，按原次序读取已就绪图片；815 例复算未用此选项。每张送入特征提取的图片单独计算 SHA-256；所有分片、原件和 PNG 校验完成，且推理使用的图片与最终清单一致，才允许写结果。上面串行复跑无需此选项。复跑时在副本操作，`verify_pixels.py` 会写入副本中的审计表，`score` 拒绝覆盖已有分数。

### 复跑补充诊断与汇报图

```bash
CUDA_VISIBLE_DEVICES="${AUDIT_GPU:?指定复核卡}" "$P" -Bu "$S/precision_audit.py" --root "$R/renders-4071"
"$P" -B "$S/diagnostics.py" --workspace "$W"
"$P" -B "$S/figures.py" --workspace "$W"
```

`precision_audit.py` 以清单哈希锁定原图，独立重提 VGG16 特征（本次 GPU 2，FP32，batch 16，禁用 cuDNN TF32），在 CPU 上用双精度欧氏距离排除自身后取第三近邻，交叉组合两组生成和参考 ID。该脚本也可加 `--cpu`。仅作诊断，不写正式分数。换用新图需先在副本同步新清单及分数。

`diagnostics.py` 以逐类布尔交并复核 288 对混淆矩阵统计，重新比较两条路径在有效 B 和远端固定四分之一区域的学习标签。制图另需 Matplotlib、Noto Sans CJK 字体；`--font` 可指定本地字体族。所有汇报图只用于展示，不输入指标计算。

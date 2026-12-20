# 原生数据与渲染交接

仓库和报告包提供清单、配置、脚本和统计，不含数据集、模型、批量标签或计分 PNG。当前工作区根为服务器 `/mnt/sdb/yqf/semcity`，下文记作 W；仓库与它同级。换机器时挂载或复制对应目录，不要把服务器路径当作 Windows 本地路径。当前执行账号已实读；其他账号仍须确认共享权限。

### 仅复核编辑实验，不必下载整个训练工作区

本地交接另有 `transfer/semcity-sc5-raw-20261220.zip`，含 1,176 个原始文件及 SHA256SUMS。该包仅供有相应数据使用权限的人员内部复核，不提交 Git、不对外分发。SHA-256 为 `7a8d7f7463cabed560c89f99379cf453a853ab4dba4a0ea5c62ad4d3e920d54a`。

解压到新的空目录，保留生成的 semcity 子目录，预留 4 GiB。把报告包覆盖到匹配的小组仓库副本后，从仓库根目录运行下列命令。将参数换成解压得到的 semcity 目录。诊断只需 Python 3.10+、NumPy、PyYAML，不需要 GPU、模型或完整训练数据。脚本重建两份 sc5-disagreement 表，建议在副本上核对。整包仅含编辑分支，不能复跑完整生成计分或直接重训。

```bash
python -B experiments/semcity-final/scripts/diagnostics.py --workspace ../semcity
```

## 全量生成与参考

[manifest.csv](../manifest.csv) 每行一份原件，`path`、`invalid`、`archived_png` 相对 W，`mapping` 相对项目仓库，`full_png` 相对**新的**渲染根。生成和真实是两个分布，不存在种子到某帧的一一真值。只按各自的 ID 排序，不能把二者视为配对重建。

- R = `W/SemCity-repro/repro/runs`。生成前 815 份在 `R/generation-paper`，后 3,256 份在 `R/generation-4071-extra`；各有 seed 目录与 run.json。生成无 invalid 文件。原生标签合计约 15.9 GiB。
- D = `W/data/dataset/sequences`。参考在 `D/08/voxels`，每帧必须同时保留同名 .label 与 .invalid，约 16.9 GiB。各原件 SHA-256 在清单内。
- 本地计分目录 `R/renders-4071`（约 2.3 GiB），含 `generated/`、`real/`、各侧 `render_protocol.json`、[图片清单](../results/images-4071.csv)、[815 同编号复算](../results/metrics-815-replay.json)及[4,071 全量计分](../results/metrics-4071.json)。[解码记录](../results/pixel-audit.json)与[独立近邻复核](../results/precision-audit.json)在报告包中。新增生成分片记录见 `R/generation-4071-extra/generation_shard_00.json` 和 `generation_shard_01.json`。复核时先核对 `images_sha256`，再按图片清单回查原始样本 ID；未排除任何图片。
- **旧图不能直接按编号拷贝。** 例如 08/000005 的旧图是 `real/000001.png`，全量应为 `real/000005.png`。旧图按 n/5 编号，生成图按种子编号。为简化来源核验，默认全量重新渲染到独立目录；如复用旧图，须逐份核对原件、协议、图像哈希与映射，不能覆盖旧结果。
- 标签：小端 uint16，C 顺序 XYZ = 256×256×32，体素边长 0.2 m，网格下界 (0, −25.6, −2) m，中心 = 下界 + (索引 + 0.5) × 0.2 m。.invalid 为高位在先的位图，1 表示无效；按相同形状展开。应用 [learning_map](../../../reproduction/semcity/SemCity-repro/dataset/semantic-kitti.yaml)，学习标签 0 为空/忽略映射，1–19 为非空语义。颜色按 learning_map_inv 取对应 BGR 后转 RGB。生成、参考同相机；展示叠加层不进入计分。
- [冻结相机](../config/render_protocol.json)中的 image_count=815 是旧规模；新协议只改为 4,071。使用 [原渲染器](../../../reproduction/semcity/SemCity-repro/repro/scripts/render_voxels.py)，不抽稀。需要回传每侧协议、PNG、ID 与哈希表及异常记录。运行方式见[复跑说明](../config/README.md)。

## RQ2 原件

[metrics.csv](../metrics.csv) 是编辑配对清单。condition、invalid 相对 D，mask_a、mask_b、edit_a、direct_b、a_then_b 相对 R。条件、有效位图哈希及掩码半开区间见 [overlap.json](../config/overlap.json)；三份输出的 SHA-256 在配对表中。mask 是 bool 数组，True 为编辑区；先 A 后 B 的第二步输入是已恢复保护区的 edit_a。direct_b 来自 sequential-formal，不能把文件夹名 disjoint/overlap 当成本轮重叠等级。

展示固定选 50% 档、种子 (0,100)，同镜头依次画原场景、A/B 轮廓、A 后、直接 B、A 后 B。按该种子结果选例，仅用于解释，所有窗口都保留在计分中。

| 用途 | sample_id | 单对 B 差值（百分点） | 该窗三对均值 |
|---|---|---:|---:|
| 接近该档均值的道路例 | 08-000545 | −4.40 | −2.33 |
| 改善反例 | 08-002935 | +3.64 | +10.50 |
| 建筑退化例 | 08-001210 | −14.98 | −22.51 |

互审建议以 08-001210 为例，从 R 取三份输出与 mask，从 D 取原始标签及无效位图，先核摘要，再按有效 B 重建两个 20×20 混淆矩阵，核对 [逐对表](../metrics.csv) 和 [逐窗表](../results/per-window.csv)。生成展示可用固定首种子 0000，不挑最佳样本。

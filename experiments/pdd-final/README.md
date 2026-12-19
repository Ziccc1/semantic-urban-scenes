# PDD 评测交付 · 陈云舒

[评测报告](summary.md) · [完整研究报告](PDD_完整研究报告.md) · [实验对账](PDD_总体实验对账表.md) · [公共评价状态](公共评价状态.md)

| 用途 | 入口 |
|---|---|
| 汇报与引用 | [论文基准](benchmark/paper_benchmark.csv)和[组内五窗结果](benchmark/reproduction.csv)分列，指标定义见[评测口径](benchmark/protocol.md) |
| 跨尺度与融合 | [粗、中尺度](benchmark/cross_scale.csv)和[细尺度四策略](benchmark/fusion_ablation.csv)按样本 ID、种子对应 |
| 结构与稳定性 | [逐对路径](results/combined_topology_results.json) · [逐种子记录](results/per_seed_metrics.csv) · [恢复案例](figures/recovered-paths.png) |
| SSD 与 PDD 配对 | [E2 四窗评分](E2_交接状态.md) · [原始材料索引](e2/README.md) |
| CPU 复核 | [五窗九块融合](replay/README.md) · [数组和偏移](replay/复算索引.json) · [指标校验脚本](benchmark/verify.py) |

在仓库根目录运行 `python -B experiments/pdd-final/benchmark/verify.py`，即可用已有数据核对评测表。

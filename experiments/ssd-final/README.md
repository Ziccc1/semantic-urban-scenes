# SSD 评测交付 · 朱翎融

[评测报告](summary.md) · [逐次评分](metrics.csv) · [原始文件索引](manifest.csv) · [原始数据与校验](raw/README.md) · [复算命令](config/reproduce.md)

本轮复核 111 份既有预测。每份运行以样本、种子、观测方式和扇区方向标识。对照实验可复用同一份运行，统计时按帧或端点对计数。

| 使用者 | 入口 | 用法 |
|---|---|---|
| 评测汇总 | [论文表](benchmark/paper_benchmark.csv)、[五帧合并](benchmark/reproduction.csv)、[指标口径](benchmark/protocol.md) | 分列作者报告和组内复核，CSV 比例乘 100 得百分数 |
| 结构复核 | [逐帧道路变化](results/missing_observation.csv)、[端点记录](results/endpoint_connectivity.csv)、[四窗 E2](results/e2_comparison.csv) | 用 sample_id 和 variant 回查 manifest，种子列须一致 |
| 统一渲染 | [案例清单](visualization/selected_cases.md) | 备齐本地数据后按 manifest 的仓库相对路径读取四个数组 |
| 交叉检查 | [逐类交并计数](results/class_counts.csv)、[核验脚本](verify.py) | 优先检查 Town07 Heavy 000419 的同一对端点及 Town10 Light 000609 的共同域 |

PDD 侧交接索引记录的是交付当时的状态。PR #12 已完成四窗配对，可据此更新组内对账表和公共评价状态，将四窗阶段结果与原定 20–30 窗目标分列。

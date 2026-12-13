# E2 四窗 SSD–PDD 配对评分

四窗都复用了已有预测。SSD 使用种子 42 和完整的原始稀疏 LiDAR 观测，PDD 使用各窗已有的场景派生粗语义条件和 `V3-reference` 细尺度预测。Town07 Heavy 是开发首帧，其余三窗使用 PDD 正式产物。

每个窗口内，PDD 的细预测和细参考分别投影到同一个 SSD XYZ 网格（128 × 128 × 8）。每个 2 × 2 × 2 网格块只统计有效且非空的标签，取众数，同票取最小标签 ID。两套预测以同一个投影细参考评分。PDD 支持域与 SSD 官方有效域在四窗逐体素一致，交集等于各自有效域。

每格为 SSD / PDD。语义 mIoU 排除空闲类和并集为零的类别，四窗均值按窗口等权。

| CarlaSC 窗口 | 共同有效体素 | 占据 IoU | 道路 IoU | 语义 mIoU |
| --- | ---: | ---: | ---: | ---: |
| Town07 Heavy `000000` | 115,203 | 83.52% / 81.76% | 48.04% / 90.75% | 35.89% / 45.68% |
| Town10 Light `000609` | 105,652 | 81.36% / 62.20% | 86.01% / 77.79% | 36.81% / 32.97% |
| Town07 Light `001424` | 56,582 | 53.44% / 46.91% | 52.75% / 76.58% | 9.98% / 29.61% |
| Town10 Medium `000000` | 105,282 | 80.62% / 69.57% | 87.27% / 92.80% | 35.24% / 33.39% |
| 四窗等权均值 | | **74.74% / 65.11%** | **68.52% / 84.48%** | **29.48% / 35.41%** |

SSD 在四窗的占据 IoU 都更高，PDD 在三窗的道路 IoU 更高。两者的输入条件不同，且 SSD 原生参考与投影细参考的道路 IoU 为 70.42%–97.44%。这些分数反映指定输入、参考和四窗下的结果。

[评分明细](e2-four-window-scores.json)记录了逐类分子分母、掩码核验、源预测标识和哈希，也保留了原生 SSD 参考与投影参考的差异。四窗的 SSD 原生占据 IoU 和语义 mIoU 均复现归档值，`000609` 的公共评分与现有单窗 JSON 完全一致。

从仓库根目录复算，需 NumPy、PyYAML、Pillow 以及已存档的本地 SSD 数组和 CarlaSC 参考。

```powershell
python -B methods/scene-scale-diffusion/score_e2_four_windows.py --repo . `
  --ssd-config ../scene-scale-diffusion-upstream/datasets/carla.yaml `
  --pdd-config outputs/pdd-official-source/Tools/data_process/carla.yaml `
  --report methods/scene-scale-diffusion/results/structure-consistency/e2-four-window-scores.json
```

# 原始样例索引

按 [manifest.csv](../manifest.csv) 的 sample_id、variant 和 seed=42 取同帧数组。体素顺序 XYZ，+Z 向上，俯视图 +X 向右、+Y 向上。道路标签为 6，先应用 valid_mask 再沿 Z 取任一道路。原始 LiDAR 仅表示命中。

| 样例 | 读取条件 | 推荐理由 |
|---|---|---|
| Town10_Medium-000900 | original-100 | 补全占据 IoU 85.29%，可并列观测、预测和参考 |
| Town10_Heavy-000000 | original-100、random-50、sector-50 | 等量缺测，随机与扇区道路 IoU 相差 60.56 个百分点，选取的是五帧中该档差距最大的案例 |
| Town07_Heavy-000419 | random-50、offset-323、offset-333 | main-straight 两端为 (10,55)、(114,55)，三组各 3,988 个命中，前两组连通，第三组端点未匹配 |
| Town07_Heavy-000000 | original-100、PDD S1/S2/V3 | 固定支路框，SSD 无道路列，PDD 保留支路 |
| Town10_Light-000609 | original-100、PDD V3 | 共同参考下 SSD 道路 IoU 86.01%，PDD 77.79%，与首帧方向相反 |

E2 的 PDD 标签路径、形状及哈希见 experiments/pdd-final/e2/ 下对应的窗口 JSON。端点条件、角度与路径长度见 [配对明细](../results/endpoint_connectivity.csv)。

# SemCity 真实样例

- `semkitti-generation-seed-0000/`：50k EMA checkpoint 的真实 seed 0 无条件生成。
- `semkitti-00-001335-inpaint/`：真实 condition 和 RePaint seeds 0–4。
- `semkitti-08-000285-formal-boundary/`：SC-2 正式 boundary 案例，包含 condition、原版 seeds 0–2 和 SC-3 修正消融 seeds 0–2。
- `semkitti-08-001210-sequential-overlap/`：SC-4 重叠掩码代表案例，包含 condition、Edit-A、Direct-B、A→B 和两个差异高亮状态。

每包均含 manifest、完整原生 `.label`、浏览器展示 JSON、冻结配置和运行记录。展示 JSON 最多确定性保留 120,000 个占用体素；该限点只用于浏览器显示，原生输出和所有指标均未限点。inpainting 包的 mask 为半开区间 `[92,127)×[107,126)×[0,32)`。

# SemCity 真实样例

- `semkitti-generation-seed-0000/`：50k EMA checkpoint 的真实 seed 0 无条件生成。
- `semkitti-00-001335-inpaint/`：真实 condition 和 RePaint seeds 0–4。

每包均含 manifest、完整原生 `.label`、浏览器展示 JSON、冻结配置和运行记录。展示 JSON 最多确定性保留 120,000 个占用体素；该限点只用于浏览器显示，原生输出和所有指标均未限点。inpainting 包的 mask 为半开区间 `[92,127)×[107,126)×[0,32)`。

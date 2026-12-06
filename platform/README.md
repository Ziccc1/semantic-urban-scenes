# 离线展示平台

平台是 `docs/` 下的三维展示网页。查看和展示都从仓库根目录启动本地 HTTP 服务，再打开 `http://127.0.0.1:8000/docs/`。完整命令和页面操作见 [三维展示打开方式](../docs/三维展示打开方式.md)。该地址会读取 `examples/` 的 manifest 与展示 JSON，并启用旋转、缩放、俯视和自动旋转。用文件管理器直接打开 `docs/index.html` 时，页面只显示静态预览图。

在“探索生成的街区”中选择方法。SemCity 提供以下真实模型状态：

- 生成 seed 0；
- 修补 condition；
- 修补 seeds 0–4。

鼠标拖动或方向键旋转，滚轮或 `+/-` 缩放，`Home` 恢复视角；“俯视”和“自动旋转”按钮可切换观察方式。SemCity 修补状态会显示红色 mask 框。

样例加载失败时，先确认启动命令位于仓库根目录，并检查以下文件是否存在：

- `examples/semcity/semkitti-generation-seed-0000/manifest.json`
- `examples/semcity/semkitti-00-001335-inpaint/manifest.json`

四种方法的接入范围与负责人确认状态见
[平台统一接入状态](../docs/平台统一接入状态.md)。

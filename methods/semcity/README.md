# SemCity：SemanticKITTI 复现与平台交付

最终网页的启动方式、页面操作、原生结果和证据文件索引见
[查看最终成果](查看最终成果.md)。已完成内容与正式指标见
[成果与交接](成果与交接.md)。环境、标签映射、开题对应关系、结果图、个人贡献
和交付边界见 [完整复现与平台接入报告](../../docs/SemCity复现与平台接入报告.md)。

本目录对应开题报告中的 SemCity 部分。正式复现固定官方提交
`5d317202a662df312a8db8f919ae436e5573e03b`，从头训练 triplane
autoencoder 和生成 diffusion；不使用 CarlaSC、SSC refinement、outpainting
或缩短训练的替代结果。

## 完成标准

- SemanticKITTI 00–07、09、10 共 19,130 帧训练；08 序列按官方
  `frame % 5 == 0` 取 815 帧验证。
- AE 使用 128 宽、4 层 MLP，batch 4、Adam 1e-3、CE + Lovász，验证
  mIoU 至少 80%。
- 导出 19,945 个 `(16,160,160)` triplane；diffusion 使用 L2、100 步、
  FP32、全局 batch 18、LR 1e-4 线性衰减、EMA 0.9999，完成 50,000
  次优化更新。
- 固定 seeds 0–814 生成 815 个样本；使用同一冻结 pyrender 协议计算
  FID/KID/IS/Precision/Recall。正式图像严格使用论文 Table 1 的
  1440×2048 分辨率；KID 的 100 个子集各使用全部 815 个样本（库默认
  1000 超出样本数，无法计算）。目标阈值见 [paper 配置](configs/semkitti-paper.json)。
- 对 `00/001335.label` 的 `[92,127)×[107,126)×[0,32)` 区域运行 seeds
  0–4；RePaint jump 20、resampling 5，掩码外必须逐体素不变。

## 推理

先对官方源码应用 [upstream.patch](upstream.patch)，并设置数据和权重：

```bash
export SEMCITY_SEMKITTI_ROOT=/path/to/dataset/sequences
export SEMCITY_AE_CHECKPOINT=/path/to/selected-ae.pt
export SEMCITY_DIFF_CHECKPOINT=/path/to/ema_0.9999_050000.pt

python methods/semcity/run_generation.py \
  --upstream /path/to/SemCity --output /tmp/semcity-generation --seed 0
python methods/semcity/run_inpainting.py \
  --upstream /path/to/SemCity \
  --input "$SEMCITY_SEMKITTI_ROOT/00/voxels/001335.label" \
  --output /tmp/semcity-inpaint --seeds 0 1 2 3 4
```

随后用 `export_sample.py` 分别导出 generation（一个 native）和 inpainting
（condition 后接五个 outputs）；脚本始终保留完整原生 `.label`，只对浏览器
展示 JSON 做确定性限点。

便携复现控制、冻结配置、测试、精简日志与证据已落到
`reproduction/semcity/SemCity-repro/`。本机最终 AE 与 diffusion EMA 权重位于
`weights/semcity/`；该目录由 Git 忽略，避免把约 239 MiB 二进制权重误提交。
云端 52 GiB 全量 checkpoints、815 个批量输出和正式渲染仍按交付边界保留，
不复制进普通源码仓库。

## 平台包

训练完成后必须放入两包真实输出：

- `examples/semcity/semkitti-generation-seed-0000/`
- `examples/semcity/semkitti-00-001335-inpaint/`

生成包包含 seed 0；修补包包含 condition 和 seeds 0–4，并在 `regions`
记录 mask。原始 `.label`、展示 JSON、冻结配置、运行日志和哈希全部使用
相对路径。统一坐标为米、右手系、`+Z` 向上，体素中心为
`[0,-25.6,-2] + (index_xyz + 0.5) * 0.2`。

当前仓库包含四个真实输出包；完整结果和未通过的 IS/Precision 门禁均如实
记录在 [成果与交接](成果与交接.md) 与 `reproduction-results.json`。不得用
挑选 seed、checkpoint 或改变渲染协议的方式覆盖未通过项。

## 多场景局部编辑扩展

冻结权重上追加的 SC-1 至 SC-4 已全部完成，参数仍为 100 diffusion steps、
jump 20、resampling 5 和 FP32。正式协议使用 SemanticKITTI sequence 08 的
60 个窗口、15 个空间块、两个等体积掩码和三个 seeds，共 360 个 SC-2 输出；
SC-4 使用 24 个窗口完成 72 组 direct-B / A→B 配对和 216 次调用。sequence 08
未参与梯度训练，但用于过 AE 验证，因此只称为验证序列泛化。

代码位于 `reproduction/semcity/SemCity-repro/repro/scripts/`，冻结协议位于
`protocols/`，逐输出机器可读结果位于 `results/local-editing/`。正式数值、
负结果、资源开销和复跑边界见
[多场景边界与重复编辑实验报告](../../docs/SemCity多场景边界与重复编辑实验报告.md)。
网页第三个包为 `semkitti-08-000285-formal-boundary/`，第四个包为
`semkitti-08-001210-sequential-overlap/`。前端按基础复现、SC-2、SC-3、SC-4
四个页签组织，并提供局部聚焦与新增/删除/类别变化的差异高亮。

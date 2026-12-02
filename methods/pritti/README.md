# pritti

| 项目 | 待负责人填写 |
|---|---|
| 负责人 | 待认领 |
| 上游代码与固定版本 | 待填写 |
| Python / CUDA / GPU | 待填写 |
| 数据与权重来源 | 待填写 |
| 代表功能与输入 | 见 docs 中的分工文档，补充实际配置 |
| 最小运行命令 | 待填写 |
| 导出命令与样例路径 | 待填写 |
| 当前状态和局限 | 待填写 |

将本方法的推理配置、运行脚本和样例导出工具维护在本目录。按平台接入规范交付样例。

## 已完成的 PrITTI 阶段

[复现与批量接缝修复报告](../../docs/PrITTI复现与批量接缝修复报告.md)收录官方权重复现、修复判据、A/B/C 和百帧实测，以及随仓库分发的代表性图表与网格。证据文件中的运行路径用于追溯本地实验，全量推理缓存和模型权重由各自的运行环境管理。

在仓库根目录用 Linux 或 WSL 准备上游代码。补丁包含单样本潜变量缓存和扩展诊断入口的本地改动。

~~~bash
git clone https://github.com/autonomousvision/pritti.git third_party/pritti
git -C third_party/pritti checkout e9f03c687f1b403c5fbb9bb6095137e7fe8b6ab9
git -C third_party/pritti apply ../../methods/pritti/upstream.patch
~~~

按[官方说明](https://github.com/autonomousvision/pritti)准备依赖与 KITTI-360 数据。在本项目的 WSL 布局中，权重置于 `weights/pritti/lvae.ckpt` 和 `weights/pritti/ldm_b/`，Python 位于仓库父目录的 `env/bin/python3.9`，处理好的 KITTI-360 输入位于父目录的 `dataset/dataset`。构建入口以该布局定位依赖，迁移至其他机器时应核对路径。

- `smoke_test.py` 运行单样本生成及可选补全。
- `build_3d.sh` 调用官方预处理、统计和三维导出。
- `run_seam_diagnostic.sh` 验证 11227 帧单步接缝。
- `run_abc.sh` 运行候选筛查、A/B/C 或约束选择实验。
- `run_batch_repair.py` 运行批量筛查、修复和续跑。

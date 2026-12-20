# PrITTI

使用官方布局 VAE 与 DiT-B 权重进行场景生成、补全与外扩。小组实现候选验收、道路接缝修复和潜变量写回，比较连续外扩中的道路保持与可达性。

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

## 补充实验

- [生成与评分步骤](../../scripts/pritti_a800/README.md)使用 50,000 例生成池和两组各 1,000 张俯视图。
- `export_road_repair_pairs.py` 导出训练配对，`train_road_repair.py` 训练轻量道路修复网络，`replay_road_repair.py` 复核冻结输出。
- `run_feedback.sh` 读取外扩任务清单，`feedback_evaluation.py` 与 `feedback_reference.py` 分别复核候选和真实邻接区域。运行脚本按上述 Linux 目录结构定位权重和数据。

仓库根目录可直接执行以下两项 CPU 检查。第一项依赖 NumPy、SciPy 和 Pillow，第二项只依赖 Python 标准库。两者均不启动模型推理。

~~~bash
python -B methods/pritti/test_feedback.py
python -B scripts/pritti_a800/test_resume.py
~~~

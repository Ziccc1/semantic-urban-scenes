# PrITTI 单卡生成与评测

本次课程复现使用 DiT-B、250 步、引导系数 1.0、批量 96。生成 50,000 例，先固定 1,000 个生成编号再渲染，参考端从 KITTI-360 训练位姿最远点采样 1,000 个。先渲染全量再按文件系统顺序抽样的上游流程会有样本差异。

## 准备

在仓库根目录按 [PrITTI 环境说明](../../methods/pritti/README.md) 准备上游源码、模型和数据。打包还需要仓库下的 `third_party/pritti-runtime/pytorch3d/lib/python3.9/site-packages/pytorch3d`、`outputs/pritti-3d/cache/autoencoder_cache/min_max_values.json`，以及仓库上一级的 `env/lib/python3.9/site-packages/kitti360scripts` 和 `dataset/dataset/data_3d_bboxes/train_full`。仅在有授权的环境内使用包含这些文件的私有运行包。

```bash
python -B scripts/pritti_a800/test_resume.py
python -B scripts/pritti_a800/build.py --pack
```

## 云端生成

将 `outputs/benchmark/pritti-a800.tar` 送到已配置 CUDA 驱动、Conda、libGL 和 EGL 的 Linux x86_64 主机。云端安装脚本创建独立 Python 3.9 环境。正式运行会产生计算费用。

```bash
tar -xf pritti-a800.tar
cd pritti-a800
bash setup.sh
bash run.sh bench
bash run.sh full 96 2>&1 | tee results/full-worker.log
bash run.sh verify
```

编号按低、中、高植被条件循环。批次以起始编号设置随机种子，末批只保存所需的 80 例。用 `touch results/PAUSE` 请求在下一批前暂停，移走暂停标记后用相同命令继续。每批检查两个压缩文件的内容和摘要。版本清单参与续跑校验，代码更新后应在新目录开始。

## 渲染与评分

将仓库中的 `scripts/pritti_cloud_render.py` 放入云端运行包的 `results/`。核验全量生成池后，在云端 `pritti-a800/` 内执行以下命令。脚本按种子 0 从升序编号抽样，失败时重试相同编号。渲染结束后日志末行应以 `COMPLETE` 开头。

```bash
EGL_PLATFORM=surfaceless env/bin/python -B -u results/pritti_cloud_render.py >results/bev-1000.log 2>&1
```

本地 Linux 或 WSL 仓库根目录中，设置 `PRITTI_SSH_HOST` 为已验证的 SSH 配置别名，`PRITTI_REMOTE_RESULTS` 为云端运行包中 results 目录的绝对路径。端口和密钥在本机 SSH 配置中管理。参考端需要本地 PrITTI 真实场景缓存与 KITTI-360 位姿文件。

```bash
PRITTI_REFERENCE_ONLY=1 bash scripts/render_pritti_eval.sh
python -B scripts/collect_pritti_bev.py
bash scripts/setup_pritti_score.sh
bash scripts/score_pritti_bev.sh
```

评分前将上游评测器所用的 `classify_image_graph_def.pb` 放入 `outputs/benchmark/pritti-metrics/`。采集脚本比对编号、数组形状和像素，输出两份核验后的 NPZ。评分使用官方 FPS 模式、近邻数 3，结果保存在同一目录的 `scores.log`。评分脚本将旧名称 `np.bool` 映射为 `bool` 以兼容 NumPy 1.26.4。

需要存档全部样本时，可另运行 `python -B scripts/download_pritti_pool.py`。它按批次核对 50,000 对文件，依赖云端生成日志和完整清单。样本分卷、模型、第三方代码和参考数据均不纳入 Git。

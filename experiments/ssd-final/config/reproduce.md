# 复核方法

在仓库根目录使用 Python 3.10 以上、NumPy、Pillow 和 PyYAML。仅有 GitHub 仓库时，以下命令从五帧交并计数复核各观测条件的占据和道路 IoU，并核对端点与四窗表。

    python -B experiments/ssd-final/verify.py --tables

完整复算需要本地 data/、outputs/ 中的归档数据，以及 ../scene-scale-diffusion-upstream/datasets/carla.yaml 和 outputs/pdd-official-source/Tools/data_process/carla.yaml。准备好后运行以下命令。

    python -B experiments/ssd-final/verify.py

完整模式校验 577 项 SHA-256，从原生数组重新计算体素指标、端点路径和四窗结果，并与已提交的 CSV 对照。论文表按原文人工核对。维护者可加 --build 从归档重新生成表格和校验清单。

[运行环境](environment.json) · [实验参数](experiment_config.json) · [数据与推理命令](../../../methods/scene-scale-diffusion/README.md)

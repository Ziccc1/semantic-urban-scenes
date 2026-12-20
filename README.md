# 三维语义城市场景生成

四种方法的代表功能复现、PrITTI 连续扩展对照，以及读取离线样例的三维展示平台。

## 实验与复核

[四方法实验总报告](docs/results/README.md) · [PrITTI 生成基准与五步外扩](experiments/pritti-evaluation/README.md) · [答辩内容提纲](docs/defense/defense-discussion.md)

在仓库根目录执行 `python -B experiments/pritti-evaluation/verify.py`，可复核抽样编号、40 对起点的可达性、扩散调用和写回保留记录。执行 `python -B scripts/audit_course_results.py` 可复核四方法历史报告主表。

## 查看最终网页

用可旋转三维页面查看和展示。在仓库根目录执行 `python -m http.server 8000`，浏览器打开 `http://127.0.0.1:8000/docs/`，进入「探索生成的街区」后选择方法。启动命令、端口和页面操作见 [三维展示打开方式](docs/三维展示打开方式.md)。

SemCity 在该三维页面中切换 generation、原固定 condition/五个 RePaint seeds，以及正式多场景代表案例的原版/边界修正结果。文件入口和成果对应关系见 [查看最终成果](methods/semcity/查看最终成果.md)。

Scene-Scale Diffusion 的已完成工作、结果图片和样例入口见 [zlr 成果与交接](methods/scene-scale-diffusion/成果概览_zlr.md)。

PDD 的三尺度结果、原始数据和检视入口见 [PDD 成果与交接](methods/pdd/成果与交接.md)。

SemCity 的论文参数复现范围、推理入口和当前门禁见 [SemCity README](methods/semcity/README.md)、[成果与交接](methods/semcity/成果与交接.md) 与 [查看最终成果](methods/semcity/查看最终成果.md)。
环境、标签映射、开题对应关系、论文值与项目指标、结果图、个人贡献和交付边界见
[SemCity 复现与平台接入报告](docs/SemCity复现与平台接入报告.md)。

## 目录

| 路径 | 内容 | 维护人 |
|---|---|---|
| methods/scene-scale-diffusion/ | CarlaSC 无条件生成与可选补全 | Scene-Scale Diffusion 负责人 |
| methods/pdd/ | CarlaSC 多尺度生成与子块衔接 | PDD 负责人 |
| methods/semcity/ | SemanticKITTI 从头训练、无条件生成、RePaint 与评估 | SemCity 负责人 |
| reproduction/semcity/ | SemCity 复现控制脚本、配置、测试、日志和精简证据 | SemCity 负责人 |
| methods/pritti/ | KITTI-360 布局生成、单次扩展和掩码调用 | PrITTI 负责人 |
| platform/ | 离线清单读取、三维展示与对照 | SemCity 负责人牵头 |
| experiments/pritti-extension/ | A/B/C 实验驱动、检查与评价记录 | PrITTI、PDD 负责人 |
| examples/ | 允许共享的小样例及索引 | 各方法负责人 |
| docs/ | 分工与平台接入契约 | 全组 |

入组先看 [仓库初始化与协作](docs/repository-setup.md)、[贡献指南](CONTRIBUTING.md)和[平台接入规范](docs/三维语义城市场景生成_平台接入规范.md)。各方法的安装和运行步骤由负责人维护在各自 README，模型环境可独立配置。

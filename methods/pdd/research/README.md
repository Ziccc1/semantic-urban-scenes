# PDD 运行与复现

## 静态三维展示

从团队仓库根目录启动静态文件服务，需要支持 WebGL2 和 `DecompressionStream` 的浏览器。

```powershell
python -m http.server 8000 --bind 127.0.0.1
```

打开 [团队主页 PDD](http://127.0.0.1:8000/docs/?method=pdd#methods)。可以切换三尺度、真实条件、F00/F11、恢复区与拼块布局，也可以打开 [4×4 连续城市](http://127.0.0.1:8000/docs/pdd-infinite.html?layout=4x4)。历史三尺度样例仍可在 [团队原始预览器](http://127.0.0.1:8000/methods/pdd/preview/) 读取。

## CPU 实际融合

从根目录运行下列命令，外层服务使用 Python 3.10 或更新版本、NumPy、SciPy、PyYAML，研究统计另需 Shapely。验收使用 Python 3.13。

```powershell
python -m pip install -r methods/pdd/research/requirements_web.txt
python -B methods/pdd/research/serve_experiments.py --port 8786
```

在 [本机 PDD 作业页](http://127.0.0.1:8786/docs/?method=pdd#methods) 展开 **运行 PDD 实验**，选择 Town10 Light 000609 的原生九块和策略。服务对随包的真实九块、S1/S2 和有效域离线运行融合，校验完整结果 SHA-256，并在页面读取本次结果、接缝、日志及 ZIP。F00、F10、F01、F11、V3-reference 共用同一输入。每作业位于 `outputs/pdd-web-jobs/<任务 ID>/`。相同物理坐标下的新增道路图层使用有效参考域。

`sample/town10-light-000609.npz` 是原生九块与该窗评价所需数组的无损小包，`sample/manifest.json` 登记来源、原生文件哈希和预计输出哈希。原生 TXT 始终可由网格和坐标回查。网页数据中的历史状态和实际作业状态各有来源说明。

## 真实粗输入细化

获取 [PDD 官方源代码及权重](https://github.com/yuhengliu02/pyramid-discrete-diffusion#datasets-and-pretrained-models)，在有 CUDA 的独立模型环境安装 [推理依赖](requirements_inference.txt)。本项目的已验证历史模型环境为 Python 3.9.25、PyTorch 2.7.1+cu118、RTX 4060 Laptop。外层作业服务仍在 Python 3.10 以上运行。内置 000609 已提供原始尺度加载器所需的一组数组。

| 环境变量 | 用途 |
| --- | --- |
| `PDD_UPSTREAM` | 官方 PDD 源树，默认 `vendor/pdd`，里面需有 `launch.py`、`configs` 和模型模块 |
| `PDD_PYTHON` | 模型环境的 Python 可执行文件。默认外层解释器 |
| `PDD_MODEL_PYTHONPATH` | 模型另有独立的依赖目录时按需设置。只向模型子进程生效 |
| `PDD_WEIGHTS` | 三份权重目录，默认 `weights/pdd` |
| `PDD_WEIGHT_S1`、`PDD_WEIGHT_S2`、`PDD_WEIGHT_S3` | 分目录存放时可分别指定模型文件。哈希与文件大小见样例 manifest |

可先运行 `python -B methods/pdd/research/serve_experiments.py --check-gpu` 核对权重和运行环境。缺失权重时，CPU 融合和静态浏览仍可使用，细化准备返回缺件名称。获准进行一次已有真实输入的推理时，以 `--gpu-input Town10_Light-000609` 启动，再在页面准备并手动启动 S2→S3。实际流程由官方 S2 和固定 S3 九块脚本执行，保存原生产物和日志。允许上传的 `.npy` 为 NumPy v1、XYZ、C 顺序、形状 `32×32×4`、`uint8` 或小端 `int64`，标签 0–10。场景原点和尺寸在表单内显示，上传数据的空间契约由用户确认。

已冻结证据参见 [个人完整研究报告](../../../experiments/pdd-final/PDD_完整研究报告.md) 和 [网页验收记录](../../../experiments/pdd-final/supplement/网页任务验收.md)。本次隔离预审只测试配置、实际 CPU 融合和浏览器回读。

## 实验复算与来源

```powershell
python -B experiments/pdd-final/test_smoke.py
python -B experiments/pdd-final/summarize.py
```

复现代码、调用协议和主要研究表均可由此仓库查阅。运行大场景及种子复验所需的完整原生状态按 [归档引用](../../../experiments/pdd-final/artifact_references.json) 向作者取得，权重和 CarlaSC 完整数据按官方渠道获取。正式五窗的 25 组融合可用独立 CPU 入口复算。该入口复用现有 000609 完整样例，四份增量包提供其余窗口的九块和道路约束区域。 [五窗复算及依赖](../../../experiments/pdd-final/replay/README.md) · [冻结协议](../../../experiments/pdd-final/provenance/PDD-3A/frozen_protocol.json) · [运行凭证](../../../experiments/pdd-final/provenance/formal_run_receipts.json) · [E2 交接](../../../experiments/pdd-final/e2/README.md)

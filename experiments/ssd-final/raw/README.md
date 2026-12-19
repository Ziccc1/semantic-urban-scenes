# 原始数据与校验

GitHub 提供评分表、逐类计数、端点记录、样本索引和复算脚本。原始数组、CarlaSC 参考和权重保留在本地。渲染时按 [样本索引](../manifest.csv) 中相对于仓库根目录的路径取数。

[校验清单](checksums.json) 覆盖 111 份运行的观测、预测、真值、有效区和 run.json，以及测试序列索引、E2 参考输入和两套映射，共 577 项。config/ssd.yaml 和 config/pdd.yaml 是映射的逻辑名称，实际位置见 [复算说明](../config/reproduce.md)。原始输入获取及推理步骤见 [SSD 说明](../../../methods/scene-scale-diffusion/README.md)。

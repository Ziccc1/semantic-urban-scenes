# Stage 0 parameter evidence

## Primary sources

- Main paper: `/mnt/sdb/yqf/semcity/papers/SemCity_CVPR2024.pdf`, Sec. 4.1.
- Supplementary material: CVPR 2024 open-access SemCity supplement.
- Upstream source at commit `5d317202a662df312a8db8f919ae436e5573e03b`.
- Project proposal: `/mnt/sdb/yqf/三维语义城市场景生成_开题报告_分章填写版(1).pdf`.

## Conflicts that must be resolved explicitly

| Parameter | Paper/supplement | Upstream default | Frozen reproduction |
|---|---:|---:|---:|
| AE MLP width | 128 | 256 | 128 |
| AE hidden layers | 4 | 4 | 4 |
| AE batch | 4 | 4 | 4 |
| AE stopping epoch | not reported | example cache script names an author-local `4_miou=81.715.pt` but does not ship it | first actual checkpoint meeting the predeclared ≥80% mIoU gate; do not claim epoch matching |
| diffusion batch | 18 | 16 | 18 global |
| diffusion LR | 1e-4 | 5e-4 | 1e-4 |
| diffusion updates | not explicit | 50,000 | 50,000, marked code-derived |
| diffusion timesteps | 100 | 100 | 100 |
| metric render resolution | 1440 × 2048 | no renderer/evaluator | 1440 high × 2048 wide |
| KID subset size | not stated | torch-fidelity default 1,000 (invalid for 815 samples) | 815, all formal samples, 100 subsets |
| PE formula | notation includes pi | official implementation omits pi | locked official implementation (changing it would alter the trained model) |

The active scope, frozen values and stop conditions are in `repro/COURSE_SCOPE.md`.

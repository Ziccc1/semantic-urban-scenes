# Reproduce SemCity on SemanticKITTI

Run commands from the locked repository root. Formal settings live in
`configs/semkitti-paper.json`; entrypoints fail closed on wrong commits,
counts, shapes, missing CUDA, non-finite caches, shortened evaluation sets and
protected-region changes.

```bash
DATA=/path/to/SemanticKITTI/dataset/sequences
python repro/scripts/check_environment.py --data-root "$DATA"
python repro/scripts/audit_datasets.py --dataset kitti --kitti-root "$DATA" \
  --output repro/reports/dataset-audit.json

python repro/scripts/train_ae.py --data-root "$DATA" --output repro/runs/ae --epochs 50
# Select a >=80 mIoU checkpoint after reviewing validation logs.
AE=repro/runs/ae/<selected>.pt

# One process per shard/GPU; shard assignment is deterministic.
python repro/scripts/encode_triplanes.py --data-root "$DATA" --checkpoint "$AE" \
  --num-shards 1 --shard-index 0 --report repro/reports/triplane-shard-0.json
python repro/scripts/validate_triplanes.py --data-root "$DATA" --report repro/reports/triplanes.json

python repro/scripts/train_diffusion.py --data-root "$DATA" --output repro/runs/diffusion
# Equivalent faster route (exact global 18 = 3 ranks × 6):
# CUDA_VISIBLE_DEVICES=4,5,7 torchrun --standalone --nproc_per_node=3 \
#   repro/scripts/train_diffusion_ddp.py --data-root "$DATA" --output repro/runs/diffusion-ddp
# Equivalent 3- or 6-GPU option (local batch 6 or 3; global batch remains 18):
# torchrun --standalone --nproc-per-node 6 repro/scripts/train_diffusion_ddp.py \
#   --data-root "$DATA" --output repro/runs/diffusion
DIFF=repro/runs/diffusion/ema_0.9999_050000.pt
python repro/scripts/generate.py --data-root "$DATA" --ae "$AE" --diffusion "$DIFF" \
  --output repro/runs/generation --first-seed 0 --last-seed 814
# Equivalent faster route: run six processes with --num-shards 6 and distinct
# --shard-index 0..5, then validate/merge all reports:
# python repro/scripts/merge_generation_shards.py \
#   --generation repro/runs/generation --num-shards 6
python repro/scripts/inpaint.py --data-root "$DATA" --ae "$AE" --diffusion "$DIFF" \
  --output repro/runs/inpainting
# Equivalent faster route: run five processes with --num-shards 5 and distinct
# --shard-index 0..4, then merge with merge_inpainting_shards.py.
```

Render all 815 generated labels and the identically filtered validation labels
with `render_voxels.py`, then run `evaluate_generation.py`. Both render folders
must carry the same `render_protocol.json` and formal rendering must use every
occupied voxel (`--max-voxels-per-class 0`, the default).
Rendering may use deterministic `--num-shards N --shard-index I`; shard zero
writes the common protocol and every image retains its global ordinal filename.
Formal images use the paper's stated 2048x1440 pixel resolution (width x
height); lower resolutions are diagnostic-only and fail the protocol gate.

Resume AE only from `last.pt`. Resume diffusion only from raw
`modelNNNNNN.pt`; the corresponding `optNNNNNN.pt` and EMA file must be in the
same directory. EMA weights are for sampling, not resuming optimization.

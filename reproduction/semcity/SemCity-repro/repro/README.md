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

## Sequence-08 local-editing study

The extended study keeps both checkpoints and all paper sampling parameters
frozen.  It first selects distance-separated sequence-08 windows, then runs
manifest-driven RePaint while saving canonical raw output before protection
restore and byte-preserved raw output after restore.

```bash
python repro/scripts/build_local_edit_protocol.py --data-root "$DATA" \
  --yaml dataset/semantic-kitti.yaml --output repro/runs/local-editing-protocol
python repro/scripts/inpaint_batch.py \
  --manifest repro/runs/local-editing-protocol/formal-manifest.json \
  --data-root "$DATA" --ae "$AE" --diffusion "$DIFF" \
  --output repro/runs/local-editing-formal --num-shards 5 --shard-index 0
python repro/scripts/evaluate_local_editing.py \
  --manifest repro/runs/local-editing-protocol/formal-manifest.json \
  --data-root "$DATA" --run-root repro/runs/local-editing-formal \
  --yaml dataset/semantic-kitti.yaml --output repro/runs/local-editing-formal-eval
```

Use shard indices `0..4` on independent GPUs.  The formal manifest contains
60 windows, two paired masks and seeds 0, 1 and 2 (360 outputs).  Never merge
outputs produced from different manifest hashes.

Apply and evaluate the frozen SC-3 rule without new diffusion calls:

```bash
python repro/scripts/apply_boundary_correction.py \
  --manifest repro/runs/local-editing-protocol/formal-manifest.json \
  --data-root "$DATA" --run-root repro/runs/local-editing-formal \
  --yaml dataset/semantic-kitti.yaml
python repro/scripts/evaluate_local_editing.py \
  --manifest repro/runs/local-editing-protocol/formal-manifest.json \
  --data-root "$DATA" --run-root repro/runs/local-editing-formal \
  --yaml dataset/semantic-kitti.yaml --prediction-name prediction-corrected.label \
  --output repro/runs/local-editing-corrected-eval
```

Build and run SC-4 using the same five-way independent-sample sharding:

```bash
python repro/scripts/build_sequential_protocol.py \
  --formal-manifest repro/runs/local-editing-protocol/formal-manifest.json \
  --output repro/runs/local-editing-protocol/sequential-manifest.json
python repro/scripts/run_sequential_edits.py \
  --manifest repro/runs/local-editing-protocol/sequential-manifest.json \
  --data-root "$DATA" --ae "$AE" --diffusion "$DIFF" \
  --output repro/runs/sequential-formal --num-shards 5 --shard-index 0
python repro/scripts/evaluate_sequential_edits.py \
  --manifest repro/runs/local-editing-protocol/sequential-manifest.json \
  --data-root "$DATA" --run-root repro/runs/sequential-formal \
  --yaml dataset/semantic-kitti.yaml --output repro/runs/sequential-formal-eval
```

The delivered formal run completed 360/360 SC-2 outputs and 72/72 SC-4 pairs
(216 diffusion calls), with zero protected-region violations. SC-3 is a
negative ablation overall; do not describe it as a quality improvement.

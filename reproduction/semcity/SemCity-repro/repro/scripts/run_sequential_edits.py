#!/usr/bin/env python3
"""Run the frozen SC-4 direct-B versus A-then-B sequential-edit experiment."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from common import ROOT, configure_paths, require_cuda, require_locked_root, seed_all
from local_editing import (learning_lut, load_label, make_mask, restore_protected,
                           sha256, to_learning, validate_bounds, write_json)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--ae", type=Path, required=True)
    parser.add_argument("--diffusion", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("shard-index must be in [0,num-shards)")
    for name in ("manifest", "data_root", "ae", "diffusion", "output"):
        setattr(args, name, getattr(args, name).resolve())
    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "semcity-sequential-edit-v1":
        raise ValueError("unsupported sequential manifest")
    tasks = [task for index, task in enumerate(payload["tasks"])
             if index % args.num_shards == args.shard_index]

    require_locked_root(); require_cuda(); configure_paths(args.data_root, args.ae, args.diffusion)
    args.output.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT); sys.path.insert(0, str(ROOT))
    from diffusion.triplane_util import build_sampling_model
    from sampling.inpainting import inpainting, sample_parser
    from sampling.outpainting import edit_scene
    from utils.utils import load_label as load_model_label, save_remap_lut

    old_argv = sys.argv[:]
    sys.argv = ["run_sequential_edits.py", "--dataset", "kitti", "--batch_size", "1",
                "--mlp_hidden_channels", "128", "--steps", "100", "--gpu_id", "0",
                "--save_path", str(args.output)]
    try:
        cfg = sample_parser()
    finally:
        sys.argv = old_argv
    cfg.overlap = "inpainting"
    (model, ae, sample_fn, coords, query, out_shape, model_learning_map, learning_map_inv,
     height, width, depth, grid_size, _, cfg) = build_sampling_model(cfg)
    cfg.grid_size = grid_size
    generator = edit_scene(cfg, ae, model, sample_fn, coords, query, out_shape,
                           (height, width, depth), cfg.overlap)
    lut = learning_lut(ROOT / "dataset/semantic-kitti.yaml")

    def generate(condition_path: Path, bounds, seed: int) -> np.ndarray:
        seed_all(seed)
        scene = load_model_label(str(condition_path), model_learning_map, grid_size)
        (x0, x1), (y0, y1), _ = bounds
        generated = inpainting(scene, y0, y1, x0, x1, generator)
        return save_remap_lut(cfg, generated, None, None,
                              learning_map_inv, training=False).reshape((256, 256, 32))

    def save_edit(folder: Path, name: str, raw_before: np.ndarray,
                  condition_raw: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, dict]:
        raw_after, pre_restore = restore_protected(raw_before, condition_raw, mask)
        before_path, after_path = folder / f"{name}-before-restore.label", folder / f"{name}.label"
        learning_path = folder / f"{name}.learning"
        raw_before.astype(np.uint16).tofile(before_path)
        raw_after.astype(np.uint16).tofile(after_path)
        to_learning(raw_after, lut).astype(np.uint16).tofile(learning_path)
        outside = int(np.count_nonzero((raw_after != condition_raw) & ~mask))
        if outside:
            raise RuntimeError(f"{name}: {outside} protected raw labels changed")
        return raw_after, {"pre_restore_outside_raw_changes": pre_restore,
                           "inside_raw_changes": int(np.count_nonzero((raw_after != condition_raw) & mask)),
                           "outside_raw_changes": outside,
                           "sha256": sha256(after_path)}

    records = []
    for task_index, task in enumerate(tasks, 1):
        condition_path = (args.data_root / task["condition"]).resolve()
        condition_raw = load_label(condition_path)
        bounds_a = validate_bounds(task["mask_a_half_open_xyz"], require_formal_shape=True)
        bounds_b = validate_bounds(task["mask_b_half_open_xyz"], require_formal_shape=True)
        mask_a, mask_b = make_mask(bounds_a), make_mask(bounds_b)
        task_root = args.output / task["sample_id"] / task["edit_relation"]
        task_root.mkdir(parents=True, exist_ok=True)
        np.save(task_root / "mask-a.npy", mask_a); np.save(task_root / "mask-b.npy", mask_b)

        original_scene = load_model_label(str(condition_path), model_learning_map, grid_size)
        original_roundtrip = generator.decode(generator.encode(original_scene))
        original_roundtrip_raw = save_remap_lut(cfg, original_roundtrip, None, None,
                                                learning_map_inv, training=False).reshape((256,256,32))
        original_roundtrip_raw.astype(np.uint16).tofile(task_root / "original-ae-roundtrip.label")

        for pair_index, (seed_a, seed_b) in enumerate(task["seed_pairs"]):
            pair_root = task_root / f"pair-{pair_index}"
            pair_root.mkdir(parents=True, exist_ok=True)
            started = time.time(); torch.cuda.reset_peak_memory_stats()
            direct_before = generate(condition_path, bounds_b, int(seed_b))
            direct, direct_record = save_edit(pair_root, "direct-b", direct_before,
                                               condition_raw, mask_b)
            a_before = generate(condition_path, bounds_a, int(seed_a))
            a_result, a_record = save_edit(pair_root, "edit-a", a_before,
                                            condition_raw, mask_a)
            a_path = pair_root / "edit-a.label"
            sequential_before = generate(a_path, bounds_b, int(seed_b))
            sequential, sequential_record = save_edit(pair_root, "a-then-b", sequential_before,
                                                       a_result, mask_b)
            a_scene = load_model_label(str(a_path), model_learning_map, grid_size)
            a_roundtrip = generator.decode(generator.encode(a_scene))
            a_roundtrip_raw = save_remap_lut(cfg, a_roundtrip, None, None,
                                             learning_map_inv, training=False).reshape((256,256,32))
            a_roundtrip_raw.astype(np.uint16).tofile(pair_root / "edit-a-ae-roundtrip.label")
            union = mask_a | mask_b
            record = {
                "sample_id": task["sample_id"], "spatial_block": task["spatial_block"],
                "scene_type": task["scene_type"], "edit_relation": task["edit_relation"],
                "pair_index": pair_index, "seed_a": int(seed_a), "seed_b": int(seed_b),
                "elapsed_seconds": time.time() - started,
                "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated()),
                "direct_b": direct_record, "edit_a": a_record, "a_then_b": sequential_record,
                "union_outside_raw_changes": int(np.count_nonzero((sequential != condition_raw) & ~union)),
                "a_minus_b_raw_changes_after_second": int(np.count_nonzero((sequential != a_result) & mask_a & ~mask_b)),
                "direct_vs_sequential_learning_changes_in_b": int(np.count_nonzero(
                    (to_learning(direct, lut) != to_learning(sequential, lut)) & mask_b)),
                "original_ae_roundtrip_learning_changes": int(np.count_nonzero(
                    to_learning(original_roundtrip_raw, lut) != to_learning(condition_raw, lut))),
                "edit_a_ae_roundtrip_learning_changes": int(np.count_nonzero(
                    to_learning(a_roundtrip_raw, lut) != to_learning(a_result, lut))),
            }
            if record["union_outside_raw_changes"] or record["a_minus_b_raw_changes_after_second"]:
                raise RuntimeError(f"{task['sample_id']} pair {pair_index}: sequential protection failed")
            write_json(pair_root / "run.json", record); records.append(record)
            print(f"[{task_index}/{len(tasks)}] {task['sample_id']} {task['edit_relation']} pair={pair_index}: succeeded", flush=True)
    write_json(args.output / f"sequential-shard-{args.shard_index:02d}.json",
               {"schema_version": "semcity-sequential-run-v1",
                "source_manifest_sha256": sha256(args.manifest),
                "num_shards": args.num_shards, "shard_index": args.shard_index,
                "pair_count": len(records), "diffusion_calls": len(records) * 3,
                "ae_sha256": sha256(args.ae), "diffusion_sha256": sha256(args.diffusion),
                "records": records})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

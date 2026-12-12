#!/usr/bin/env python3
"""Manifest-driven SemCity RePaint runner with auditable pre/post restore outputs."""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from common import ROOT, configure_paths, require_cuda, require_locked_root, seed_all
from local_editing import (FORMAL_SEEDS, learning_lut, load_label, make_mask,
                           restore_protected, sha256, to_learning, validate_bounds,
                           write_json)


def expand_tasks(payload: dict) -> list[dict]:
    tasks = []
    for spec in payload.get("tasks", []):
        seeds = spec.get("seeds")
        if seeds is None:
            seeds = [spec["seed"]]
        for seed in seeds:
            item = dict(spec)
            item.pop("seeds", None)
            item["seed"] = int(seed)
            tasks.append(item)
    if not tasks:
        raise ValueError("manifest contains no tasks")
    ids = [(item["sample_id"], item["mask_id"], item["seed"]) for item in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate sample_id/mask_id/seed task")
    return tasks


def resolve_condition(data_root: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = data_root / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def environment_payload() -> dict:
    device = torch.cuda.current_device()
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "gpu_index_visible": device,
        "gpu_name": torch.cuda.get_device_name(device),
        "gpu_total_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--ae", type=Path, required=True)
    parser.add_argument("--diffusion", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--allow-nonformal-seeds", action="store_true")
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("shard-index must be in [0,num-shards)")

    args.manifest = args.manifest.resolve()
    args.data_root = args.data_root.resolve()
    args.ae = args.ae.resolve()
    args.diffusion = args.diffusion.resolve()
    args.output = args.output.resolve()

    require_locked_root()
    require_cuda()
    configure_paths(args.data_root, args.ae, args.diffusion)
    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "semcity-local-edit-v1":
        raise ValueError("unsupported manifest schema")
    tasks = expand_tasks(payload)
    selected = [task for index, task in enumerate(tasks)
                if index % args.num_shards == args.shard_index]
    if not args.allow_nonformal_seeds:
        invalid_seeds = sorted({task["seed"] for task in selected} - set(FORMAL_SEEDS))
        if invalid_seeds:
            raise ValueError(f"formal SC-2 only permits seeds {FORMAL_SEEDS}; got {invalid_seeds}")

    args.output.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from diffusion.triplane_util import build_sampling_model
    from sampling.inpainting import inpainting, sample_parser
    from sampling.outpainting import edit_scene
    from utils.utils import load_label as load_model_label, save_remap_lut

    old_argv = sys.argv[:]
    sys.argv = ["inpaint_batch.py", "--dataset", "kitti", "--batch_size", "1",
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
    env = environment_payload()
    records = []

    for task in selected:
        condition_path = resolve_condition(args.data_root, task["condition"])
        bounds = validate_bounds(task["mask_half_open_xyz"],
                                 require_even_xy=bool(task.get("formal", True)),
                                 require_formal_shape=bool(task.get("formal", True)))
        seed = int(task["seed"])
        mask = make_mask(bounds)
        condition_raw = load_label(condition_path)
        folder = args.output / task["sample_id"] / task["mask_id"] / f"seed-{seed:04d}"
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "mask.npy", mask)
        seed_all(seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.time()
        status = "succeeded"
        error = None
        try:
            scene = load_model_label(str(condition_path), model_learning_map, grid_size)
            (x0, x1), (y0, y1), _ = bounds
            generated = inpainting(scene, y0, y1, x0, x1, generator)
            raw_before = save_remap_lut(cfg, generated, None, None,
                                        learning_map_inv, training=False).reshape(condition_raw.shape)
            raw_after, pre_restore_outside = restore_protected(raw_before, condition_raw, mask)
            learning = to_learning(raw_after, lut).astype(np.uint16)
            raw_before.astype(np.uint16).tofile(folder / "prediction-before-raw-restore.label")
            raw_after.astype(np.uint16).tofile(folder / "prediction.label")
            learning.tofile(folder / "prediction.learning")
            outside = int(np.count_nonzero((raw_after != condition_raw) & ~mask))
            inside = int(np.count_nonzero((raw_after != condition_raw) & mask))
            if outside:
                raise RuntimeError(f"protected raw-label contract failed: {outside} changes")
        except Exception as exc:
            status = "failed"
            error = f"{type(exc).__name__}: {exc}"
            outside = inside = pre_restore_outside = None
        finally:
            torch.cuda.synchronize()
        elapsed = time.time() - started
        record = {
            "sample_id": task["sample_id"], "mask_id": task["mask_id"], "seed": seed,
            "spatial_block": task.get("spatial_block"), "scene_type": task.get("scene_type"),
            "mask_role": task.get("mask_role"), "condition": str(condition_path),
            "condition_sha256": sha256(condition_path),
            "mask_half_open_xyz": [list(pair) for pair in bounds],
            "status": status, "error": error, "elapsed_seconds": elapsed,
            "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated()),
            "pre_restore_outside_raw_changes": pre_restore_outside,
            "inside_raw_changes": inside, "outside_raw_changes": outside,
            "output_dir": str(folder),
        }
        if status == "succeeded":
            record["outputs"] = {
                name: {"path": str(folder / filename), "sha256": sha256(folder / filename)}
                for name, filename in {
                    "before_raw_restore": "prediction-before-raw-restore.label",
                    "after_raw_restore": "prediction.label",
                    "learning": "prediction.learning",
                }.items()
            }
        write_json(folder / "run.json", {**record, "environment": env,
                                          "repaint": {"diffusion_steps": 100,
                                                      "jump_size": 20, "resamplings": 5},
                                          "ae_sha256": sha256(args.ae),
                                          "diffusion_sha256": sha256(args.diffusion)})
        records.append(record)
        print(f"[{len(records)}/{len(selected)}] {task['sample_id']} {task['mask_id']} seed={seed}: {status}", flush=True)

    index = {
        "schema_version": "semcity-local-edit-run-v1",
        "source_manifest": str(args.manifest.resolve()),
        "source_manifest_sha256": sha256(args.manifest),
        "num_shards": args.num_shards, "shard_index": args.shard_index,
        "task_count": len(selected),
        "succeeded": sum(record["status"] == "succeeded" for record in records),
        "failed": sum(record["status"] != "succeeded" for record in records),
        "environment": env, "records": records,
    }
    write_json(args.output / f"run-shard-{args.shard_index:02d}.json", index)
    return 0 if index["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Generate five padded border tiles with the official 128^2 fine model.

The four original tiles and every previously covered voxel (including free
space) are immutable. New tiles use exact global-coordinate coarse crops and
8-cell context overlaps. Predictions outside the 256^2 domain are discarded.
This is an explicitly recorded inference repair, not the paper's 136^2 setup.
"""
import argparse
import json
from pathlib import Path
import random
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np
import yaml

from run_pdd import sha256, UPSTREAM
from verify_chain import dense, SOURCE_OFFSETS

ROOT = Path(__file__).resolve().parent
BORDER_OFFSETS = ((240, 128), (240, 8), (0, -112), (120, -112), (240, -112))


def crop_padded(array, x, y, width):
    result = np.zeros((width, width, array.shape[2]), dtype=array.dtype)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(array.shape[0], x + width), min(array.shape[1], y + width)
    if x1 > x0 and y1 > y0:
        result[x0-x:x1-x, y0-y:y1-y] = array[x0:x1, y0:y1]
    return result


def save_native(path, grid):
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = np.argwhere(grid != 0)
    rows = np.column_stack((grid[tuple(xyz.T)], xyz))
    np.savetxt(path, rows, fmt="%d")


def merge_owned(canvas, covered, tile, offset):
    x, y = offset
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(256, x+128), min(256, y+128)
    target = canvas[x0:x1, y0:y1]
    own = ~covered[x0:x1, y0:y1]
    target[own] = tile[x0-x:x1-x, y0-y:y1-y][own]
    covered[x0:x1, y0:y1] = True
    return int(own.sum())


def geometry_test():
    # Distinguish uncovered cells from already generated empty labels.
    grid = np.zeros((256, 256, 16), dtype=np.uint8)
    covered = np.zeros((256, 256), dtype=bool)
    for x, y in SOURCE_OFFSETS:
        covered[x:x+128, y:y+128] = True
    old = covered.copy()
    for offset in BORDER_OFFSETS:
        merge_owned(grid, covered, np.ones((128, 128, 16), dtype=np.uint8), offset)
    assert covered.all() and np.count_nonzero(grid[old]) == 0
    assert np.all(grid[~old] == 1)
    source = np.arange(64*64*8).reshape(64, 64, 8)
    lower = crop_padded(source, 0, -28, 32)
    assert np.array_equal(lower[:, 28:], source[:32, :4])
    assert not lower[:, :28].any()
    return {"complete_xy_coverage": True, "preserve_previously_generated_empty_space": True,
            "negative_origin_crop_maps_exactly": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--medium", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    geometry = geometry_test()
    baseline = args.baseline.resolve()
    metrics = json.loads((baseline / "metrics.json").read_text(encoding="utf-8"))
    if metrics["exit_code"] or metrics["missing_outputs"] or metrics["seed"] != args.seed:
        raise ValueError("A successful matching-seed baseline is required")
    if metrics["condition_sha256"] != sha256(args.medium):
        raise ValueError("Medium condition differs from the actual baseline condition")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "condition").mkdir()
    shutil.copyfile(args.medium, output / "condition/medium.txt")
    config = yaml.safe_load((baseline / "config.yaml").read_text(encoding="utf-8"))
    checkpoint_path = Path(config["resume_path"])
    if sha256(checkpoint_path) != metrics["checkpoint_sha256"]:
        raise ValueError("Fine checkpoint differs from baseline")
    config.update(coverage_repair="five-padded-border-tiles-v1", prev_scene_path=str(output / "condition"),
                  full_scene_shape=[256, 256, 16], source_offsets_xy=[list(x) for x in SOURCE_OFFSETS],
                  border_offsets_xy=[list(x) for x in BORDER_OFFSETS],
                  native_to_scene_index_offset_xyz=[0, 0, 0], baseline_run=str(baseline),
                  border_seed=args.seed+1000000,
                  deterministic_algorithms=args.deterministic,
                  ownership="First-covered XY columns, including zero labels, remain unchanged")
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    fine = dense(baseline / "generated/sample/GeneratedFusion/merged_0.txt", (256, 256, 16))
    canvas = np.zeros_like(fine)
    canvas[:, 8:] = fine[:, :248]
    initial = canvas.copy()
    covered = np.zeros((256, 256), dtype=bool)
    for x, y in SOURCE_OFFSETS:
        covered[x:x+128, y:y+128] = True
    original_coverage = covered.copy()
    medium = dense(args.medium, (64, 64, 8))
    samples = output / "generated/sample"
    for folder in ("Generated", "PrevSceneContext", "MaskedSceneContext"):
        (samples / folder).mkdir(parents=True)
        for source in (baseline / "generated/sample" / folder).glob("*.txt"):
            shutil.copyfile(source, samples / folder / source.name)
    sys.path.insert(0, str(UPSTREAM))
    if args.deterministic:
        import os
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    import torch.nn.functional as F
    from models.conditional_diffusion.con_diffusion import Con_Diffusion
    if args.deterministic:
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False
    random.seed(config["border_seed"])
    np.random.seed(config["border_seed"])
    torch.manual_seed(config["border_seed"])
    torch.cuda.manual_seed_all(config["border_seed"])
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(0)
    namespace = SimpleNamespace(**dict(config, num_classes=11, next_data_size=(128, 128, 16)))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    criterion = torch.nn.CrossEntropyLoss(weight=checkpoint["model"]["multi_criterion.weight"].clone())
    model = Con_Diffusion(namespace, criterion).cuda()
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    model.eval()
    tile_reports = []
    with torch.no_grad():
        for tile_index, offset in enumerate(BORDER_OFFSETS, start=4):
            x, y = offset
            coarse = crop_padded(medium, x//4, y//4, 32)
            mask = crop_padded(canvas, x, y, 128)
            onehot = F.one_hot(torch.from_numpy(coarse.astype(np.int64)).unsqueeze(0).cuda(), num_classes=11)
            context = F.interpolate(onehot.permute(0, 4, 1, 2, 3).float(), size=(128, 128, 16),
                                    mode="trilinear").argmax(dim=1).unsqueeze(1)
            mask_tensor = torch.from_numpy(mask.astype(np.int64)).unsqueeze(0).unsqueeze(1).cuda()
            context = torch.cat((context, mask_tensor), dim=1)
            sampled = model.sample(context)[0].cpu().numpy().astype(np.uint8)
            save_native(samples / f"Generated/result_0_{tile_index}.txt", sampled)
            save_native(samples / f"PrevSceneContext/prev_0_{tile_index}.txt", coarse)
            save_native(samples / f"MaskedSceneContext/masked_0_{tile_index}.txt", mask)
            added = merge_owned(canvas, covered, sampled, offset)
            tile_reports.append({"index": tile_index, "source_min_xy": list(offset),
                                 "newly_covered_xy_cells": added,
                                 "condition_vehicle_voxels": int((coarse == 10).sum()),
                                 "raw_vehicle_voxels": int((sampled == 10).sum())})
            print(f"BORDER_TILE {tile_index} {offset} new_xy={added}", flush=True)
    torch.cuda.synchronize()
    assert covered.all()
    assert np.array_equal(canvas[original_coverage], initial[original_coverage])
    save_native(samples / "GeneratedFusion/merged_0.txt", canvas)
    np.savez_compressed(output / "coverage.npz", original=original_coverage, final=covered)
    report = {"stage": "s3", "seed": args.seed, "exit_code": 0, "missing_outputs": [],
              "variant": config["coverage_repair"], "baseline_run": str(baseline),
              "deterministic_algorithms":args.deterministic,
              "condition_sha256": metrics["condition_sha256"],
              "checkpoint_sha256": metrics["checkpoint_sha256"],
              "baseline_fine_sha256": sha256(baseline / "generated/sample/GeneratedFusion/merged_0.txt"),
              "wall_time_seconds": round(time.perf_counter()-start, 2),
              "torch_cuda_peak_allocated_mib": round(torch.cuda.max_memory_allocated()/2**20, 2),
              "generated_xy_cells": int(covered.sum()), "uncovered_xy_cells": int((~covered).sum()),
              "unchanged_previously_covered_voxels": True,
              "occupied_voxels": int(np.count_nonzero(canvas)),
              "vehicle_voxels": int((canvas == 10).sum()),
              "border_added_vehicle_voxels": int(((canvas == 10) & ~original_coverage[..., None]).sum()),
              "tiles": tile_reports, "geometry_checks": geometry,
              "output_sha256": sha256(samples / "GeneratedFusion/merged_0.txt")}
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "run.log").write_text(
        f"Python {sys.version.split()[0]}, PyTorch {torch.__version__}, CUDA {torch.version.cuda}\n"
        f"Device {torch.cuda.get_device_name(0)}\nStrict original checkpoint load; 100 official diffusion steps per tile.\n"
        + json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

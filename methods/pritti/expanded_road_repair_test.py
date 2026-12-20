"""Export and evaluate an expanded, spatially grouped road repair test set."""

import argparse
from collections import Counter, defaultdict, deque
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from export_road_repair_pairs import SPLITS, load_frame, make_pair, read_template
from road_repair_geometry import PIXEL_M, SEAM

QUOTAS = {
    "curve_gap": 300, "full_gap": 300, "gap": 275, "narrow": 275, "shift": 275,
    "termination": 200, "building": 200, "intact": 175,
}
BLOCK_M = 128
MIN_TRAIN_DISTANCE_M = 36
NEGATIVE_KINDS = ("intact", "building", "termination")
STRESS_QUOTAS = {"long_oblique_gap": 100, "long_gap": 100}
CUT_KINDS = ("full_gap", "curve_gap", *STRESS_QUOTAS)


def read_poses(path):
    poses = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        _, sequence, frame, split, *matrix = line.split()
        poses[f"{sequence}/{split}/{int(float(frame))}"] = np.array(matrix, dtype=float).reshape(3, 4)
    return poses


def world_center(pose, origin):
    row, col = origin
    return (pose @ (64 - (row + SEAM) * PIXEL_M, -32 + (col + 64) * PIXEL_M, 0, 1))[:2]


def spatial_key(xy, scale):
    return tuple(map(int, np.floor(xy / scale)))


def spread_frames(frames, poses, rng):
    blocks = defaultdict(list)
    for frame in sorted(frames):
        blocks[spatial_key(world_center(poses[frame], (96, 64)), BLOCK_M)].append(frame)
    bins = deque()
    for values in blocks.values():
        rng.shuffle(values)
        bins.append(values)
    while bins:
        values = bins.popleft()
        yield values.pop()
        if values:
            bins.append(values)


def export(args):
    rng = np.random.default_rng(args.seed)
    before = json.loads(args.exclude_manifest.read_text(encoding="utf-8"))["splits"]
    poses = read_poses(args.poses)
    train_centers = [world_center(poses[row["frame"]], row["origin_row_col"])
                     for split in ("train", "val") for row in before[split]]
    protected = cKDTree(train_centers)
    prior_rows = {row["frame"] for group in before.values() for row in group}
    if args.exclude_test_manifest:
        before_test = json.loads(args.exclude_test_manifest.read_text(encoding="utf-8"))
        prior_rows.update(row["frame"] for row in before_test["splits"]["test"])
    template = read_template(args.annotations)
    bounds = json.loads((args.cache / "min_max_values.json").read_text())
    test_sequences = [f"2013_05_28_drive_{drive:04d}_sync" for drive in SPLITS["test"]]
    targets = STRESS_QUOTAS if args.stress else QUOTAS
    quotas = {key: [round(value * .65), value - round(value * .65)] for key, value in targets.items()}
    rows, pairs, used_cells = [], [], set()
    for number, sequence in enumerate(test_sequences):
        quotas_for_drive = {key: values[number] for key, values in quotas.items()}
        found = Counter()
        next_progress = 200
        frames = [key for key in poses if key.startswith(f"{sequence}/train/") and key not in prior_rows]
        for frame in spread_frames(frames, poses, rng):
            path = args.cache / frame
            if not all((path / name).is_file() for name in ("ground_raster.gz", "objects_vector.gz")):
                continue
            layers, buildings, _ = load_frame(path, template, bounds)
            kinds = sorted(targets, key=lambda key: found[key] / quotas_for_drive[key])
            for kind in kinds:
                if found[kind] >= quotas_for_drive[kind]:
                    continue
                sample = make_pair(layers, buildings, kind, rng)
                if sample is None:
                    continue
                pair, origin = sample
                xy = world_center(poses[frame], origin)
                cell = spatial_key(xy, 2)
                distance = float(protected.query(xy)[0])
                if distance < MIN_TRAIN_DISTANCE_M or cell in used_cells:
                    continue
                used_cells.add(cell)
                rows.append({"frame": frame, "kind": kind, "origin_row_col": origin,
                             "world_center_m": xy.tolist(), "block_128_m": spatial_key(xy, BLOCK_M),
                             "train_val_distance_m": distance})
                pairs.append({key: array.copy() for key, array in pair.items()})
                found[kind] += 1
                break
            total = sum(found.values())
            if total == sum(quotas_for_drive.values()):
                break
            if total >= next_progress:
                print(f"{sequence}: {total} windows", flush=True)
                next_progress += 200
        if dict(found) != quotas_for_drive:
            raise RuntimeError(f"{sequence}: requested {quotas_for_drive}, got {dict(found)}")
        print(f"{sequence}: {dict(found)}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "test.npz", **{
        key: np.stack([case[key] for case in pairs]) for key in pairs[0]
    })
    manifest = {"selection_seed": args.seed, "source_manifest": args.exclude_manifest.as_posix(),
                "spatial_block_m": BLOCK_M, "minimum_train_validation_center_distance_m": MIN_TRAIN_DISTANCE_M,
                "quotas": targets, "splits": {"test": rows}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def measure(predicted, data, records):
    from train_road_repair import error_merges, reconnectable_components

    truth, damaged, edit = (data[key] for key in ("complete", "damaged", "edit"))
    expected = truth[:, SEAM - 1] & truth[:, SEAM]
    actual = predicted[:, SEAM - 1] & predicted[:, SEAM]
    introduced = predicted & ~damaged
    edited_road = truth & edit
    true_width = edited_road.sum(axis=-1)
    row_coverage = np.divide((predicted & edited_road).sum(axis=-1), true_width,
                             out=np.full(true_width.shape, np.inf), where=true_width > 0)
    bottleneck = row_coverage.min(axis=1)
    bottleneck[~np.isin([r["kind"] for r in records], CUT_KINDS)] = np.nan
    links = [reconnectable_components(value, target, initial, mask)
             for value, target, initial, mask in zip(predicted, truth, damaged, edit)]
    return {
        "edit_intersection": ((predicted & truth) & edit).sum(axis=(1, 2)),
        "edit_union": ((predicted | truth) & edit).sum(axis=(1, 2)),
        "seam_intersection": (actual & expected & edit[:, SEAM - 1]).sum(axis=1),
        "seam_union": ((actual | expected) & edit[:, SEAM - 1]).sum(axis=1),
        "missing_truth": (truth & ~damaged).sum(axis=(1, 2)),
        "restored": (truth & introduced).sum(axis=(1, 2)),
        "false_added": (introduced & ~truth).sum(axis=(1, 2)),
        "negative_with_additions": introduced.any(axis=(1, 2))
            & np.isin([r["kind"] for r in records], NEGATIVE_KINDS),
        "protected_changes": ((predicted != damaged) & ~edit).sum(axis=(1, 2)),
        "new_building_overlap": (introduced & data["building"]).sum(axis=(1, 2)),
        "reconnectable": np.array([before for before, _ in links]),
        "reconnected": np.array([after for _, after in links]),
        "false_merges": np.array([error_merges(row, goal, mask) for row, goal, mask in zip(predicted, truth, edit)]),
        "bottleneck_width_coverage": bottleneck,
    }


def summarise(counts, selected):
    sums = {key: int(values[selected].sum()) for key, values in counts.items()
            if key != "bottleneck_width_coverage"}
    bottleneck = counts["bottleneck_width_coverage"][selected]
    measured = bottleneck[np.isfinite(bottleneck)]
    sums["median_bottleneck_width_coverage"] = float(np.median(measured)) if measured.size else None
    sums["samples"] = int(np.count_nonzero(selected))
    for name, numerator, denominator in (("edit_iou", "edit_intersection", "edit_union"),
                                          ("seam_iou", "seam_intersection", "seam_union"),
                                          ("reconnection_rate", "reconnected", "reconnectable")):
        sums[name] = sums[numerator] / sums[denominator] if sums[denominator] else None
    return sums


def paired_interval(first, second, blocks, numerator, denominator, selected, repeats=4000):
    ids = np.unique(blocks[selected], axis=0, return_inverse=True)[1].reshape(-1)
    grouped = [np.bincount(ids, weights=side[key][selected])
               for side in (first, second) for key in (numerator, denominator)]
    draw = np.random.default_rng(608).integers(len(grouped[0]), size=(repeats, len(grouped[0])))
    a, b, c, d = [values[draw].sum(axis=1) for values in grouped]
    valid = (b > 0) & (d > 0)
    delta = a[valid] / b[valid] - c[valid] / d[valid]
    point = grouped[0].sum() / grouped[1].sum() - grouped[2].sum() / grouped[3].sum()
    return {"delta": float(point), "ci95": np.quantile(delta, (.025, .975)).tolist(),
            "blocks": len(grouped[0]), "replicates": int(valid.sum())}


def evaluate(args):
    import torch

    from road_repair_model import load_model, rule_repair
    from train_road_repair import apply_prediction, predict, read_pairs, tensors

    torch.set_num_threads(min(4, torch.get_num_threads()))
    manifest = json.loads((args.pairs / "manifest.json").read_text(encoding="utf-8"))
    records = manifest["splits"]["test"]
    data = read_pairs(args.pairs, "test")
    frames = [row["frame"] for row in records]
    if len(set(frames)) != len(records) or len(records) != len(data["complete"]):
        raise ValueError("Each test window must have exactly one unique source frame")
    if ((data["damaged"] != data["complete"]) & ~data["edit"]).any():
        raise ValueError("The synthetic corruption extends beyond the edit region")
    all_windows = np.ones(len(records), dtype=bool)
    kinds = np.array([row["kind"] for row in records])
    blocks = np.array([row["block_128_m"] for row in records])
    coarse_blocks = np.array([spatial_key(np.array(row["world_center_m"]), 256) for row in records])
    cuts = np.isin(kinds, CUT_KINDS)
    dataset = tensors(data)
    results = {"none": measure(data["damaged"], data, records)}
    rule = np.stack([rule_repair(*case) for case in zip(data["damaged"], data["edit"], data["building"])])
    results["rule"] = measure(rule, data, records)
    if np.any(results["none"]["reconnectable"][cuts] < 1):
        raise ValueError("The full-cut subset includes a window without a verified disconnection")
    device = torch.device(args.device)
    for seed in (51, 52, 53):
        for loss in ("bce-dice", "soft-cldice"):
            location = args.ablation if seed == 51 else args.ablation / f"seed-{seed}"
            model, threshold = load_model(location / loss / "road_unet.pt", device)
            predicted = apply_prediction(predict(model, dataset, 24, device), data, threshold)
            name = f"{loss}-{seed}"
            results[name] = measure(predicted, data, records)
            print(f"{name}: scored {len(records)} windows", flush=True)
    estimates = {}
    for endpoint, numer, denom, selected in (
        ("edit_iou", "edit_intersection", "edit_union", all_windows),
        ("full_cut_reconnection", "reconnected", "reconnectable", cuts),
    ):
        estimates[endpoint] = {
            "unet_vs_rule": paired_interval(results["bce-dice-51"], results["rule"], blocks,
                                             numer, denom, selected),
            "soft_cldice_vs_base_by_seed": {
                seed: paired_interval(results[f"soft-cldice-{seed}"], results[f"bce-dice-{seed}"],
                                      blocks, numer, denom, selected) for seed in (51, 52, 53)
            },
        }
    report = {"windows": len(records), "blocks": len(np.unique(blocks, axis=0)),
              "by_sequence": dict(Counter(frame.split("/")[0] for frame in frames)),
              "minimum_train_validation_center_distance_m": min(r["train_val_distance_m"] for r in records),
              "summary": {name: summarise(scores, all_windows) for name, scores in results.items()},
              "by_kind": {kind: {name: summarise(scores, kinds == kind) for name, scores in results.items()}
                          for kind in manifest["quotas"]},
              "paired_128m_block_bootstrap": estimates,
              "paired_256m_block_sensitivity": {
                  "edit_iou": paired_interval(results["bce-dice-51"], results["rule"], coarse_blocks,
                                              "edit_intersection", "edit_union", all_windows),
                  "full_cut_reconnection": paired_interval(results["bce-dice-51"], results["rule"], coarse_blocks,
                                                          "reconnected", "reconnectable", cuts),
              }}
    (args.pairs / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.pairs / "per_window.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "source_frame", "kind", "block_128m_x", "block_128m_y", *results["none"]])
        for name, scores in results.items():
            for index, row in enumerate(records):
                writer.writerow([name, row["frame"], row["kind"], *row["block_128_m"],
                                 *(column[index] for column in scores.values())])
    print(f"Scored {len(records)} windows in {report['blocks']} spatial blocks", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="phase")
    build = sub.add_parser("export")
    build.add_argument("--cache", type=Path, required=True)
    build.add_argument("--annotations", type=Path, required=True)
    build.add_argument("--poses", type=Path, required=True)
    build.add_argument("--exclude-manifest", type=Path, required=True)
    build.add_argument("--exclude-test-manifest", type=Path)
    build.add_argument("--stress", action="store_true", help="Sample 4–6 m connected cutouts")
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--seed", type=int, default=170)
    score = sub.add_parser("evaluate")
    score.add_argument("--pairs", type=Path, required=True)
    score.add_argument("--ablation", type=Path, required=True)
    score.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.phase == "export":
        export(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()

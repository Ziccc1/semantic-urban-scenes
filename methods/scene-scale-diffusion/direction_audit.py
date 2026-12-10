"""Compare fixed-seed SSD predictions across four rotated occlusion directions."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from statistics import mean

import numpy as np

from evaluate_structure import CLASS_IDS, road_path
from route_audit import frame_key, write_json
from seed_audit import BASE, EVIDENCE, PAIRED_PERCENTS, ROAD_ENDPOINTS, read_windows


OFFSETS = (0, 90, 180, 270)
SEED = 42
THINNING_SEED = 0


def run(args):
    for window in read_windows(args.evidence):
        key = frame_key(window)
        for offset in OFFSETS[1:]:
            for percent in PAIRED_PERCENTS:
                target = args.runs / key / f"offset-{offset}" / f"sector-{percent}"
                if (target / "run.json").is_file():
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                command = [
                    sys.executable, "-B", str(Path(__file__).with_name("complete_scene.py")),
                    "--upstream", str(args.upstream), "--checkpoint", str(args.checkpoint),
                    "--frame-dir", str(args.data / key), "--output", str(target), "--seed", str(SEED),
                    "--observation-percent", str(percent), "--observation-pattern", "sector",
                    "--sector-offset-deg", str(offset), "--thinning-seed", str(THINNING_SEED),
                ]
                with target.with_suffix(".log").open("wb") as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                print(f"Completed {key}, offset {offset}°, retain {percent}%", flush=True)


def read_prediction(path):
    record = json.loads((path / "run.json").read_text(encoding="utf-8"))
    observation, predicted, target, valid = (
        np.load(path / (name + ".npy"), allow_pickle=False)
        for name in ("observation", "prediction", "ground_truth", "valid_mask")
    )
    return record, observation.astype(bool), predicted, target, valid


def endpoint_states(volume, valid, pairs):
    road = ((volume == CLASS_IDS["road"]) & valid).any(axis=2)
    return {label: road_path(road, a, b, bounds) for label, (a, b, bounds, _) in pairs.items()}


def check_pair(reference, variant, original_hits, percent, pattern, offset=0):
    record, observed, _, target, valid = variant
    base_run, _, _, base_target, base_valid = reference
    if (record["seed"] != SEED or record["thinning_seed"] != THINNING_SEED
            or record["observation_percent"] != percent or record["observation_pattern"] != pattern
            or (pattern == "sector" and record.get("sector_offset_deg", 0) != offset)
            or any(record[key] != base_run[key] for key in ("frame", "checkpoint", "diffusion_steps"))
            or observed.sum() != max(1, original_hits.sum() * percent // 100)
            or (observed & ~original_hits).any()
            or not np.array_equal(target, base_target) or not np.array_equal(valid, base_valid)):
        raise ValueError(f"Inconsistent run: {record['frame']} / {pattern} {percent}% offset {offset}")


def direction_case(record, observed, volume, valid, input_bounds, pairs, offset):
    lower, upper = input_bounds
    voxel_size = (upper - lower) / np.array(observed.shape)
    seeded_start = np.random.default_rng(THINNING_SEED).uniform(0, 2 * np.pi)
    start = seeded_start + np.deg2rad(offset)

    def angle(xy_indices):
        xy = lower[:2] + (np.asarray(xy_indices) + .5) * voxel_size[:2]
        return (np.arctan2(xy[..., 1], xy[..., 0]) - start) % (2 * np.pi)

    # The retained hits follow the removed interval in this angular ordering.
    removed_width = angle(np.argwhere(observed)[:, :2]).min()
    statuses = endpoint_states(volume, valid, pairs)
    for label, (a, b, _, _) in pairs.items():
        statuses[label]["endpoints_inside_removed_sector"] = (angle((a, b)) < removed_width).tolist()
    return {
        "occupancy_iou": record["occupancy_iou"],
        "road_iou": next(row["iou"] for row in record["per_class_iou"] if row["id"] == CLASS_IDS["road"]),
        "retained_hits": int(observed.sum()),
        "removed_sector_width_deg": float(np.rad2deg(removed_width)),
        "endpoints": statuses,
    }


def summarize(args):
    results, window_count = {}, 0
    for window in read_windows(args.evidence):
        key = frame_key(window)
        original_path = args.reference / key
        reference = read_prediction(original_path / "original-100")
        bounds = json.loads((args.data / key / "params.json").read_text(encoding="utf-8"))
        bounds = np.asarray(bounds["min_bound"]), np.asarray(bounds["max_bound"])
        original_hits = reference[1]
        pairs = {label: value for label, value in ROAD_ENDPOINTS[key].items() if value[3] == "connected"}
        per_level, half_masks = {}, {}
        for percent in PAIRED_PERCENTS:
            random = read_prediction(original_path / f"random-{percent}")
            check_pair(reference, random, original_hits, percent, "random")
            by_offset, retained_masks = {}, []
            for offset in OFFSETS:
                path = original_path if offset == 0 else args.runs / key / f"offset-{offset}"
                try:
                    sector = read_prediction(path / f"sector-{percent}")
                except FileNotFoundError as error:
                    raise ValueError(f"Incomplete direction experiment: {path / f'sector-{percent}'}") from error
                check_pair(reference, sector, original_hits, percent, "sector", offset)
                if percent == 50:
                    half_masks[offset] = sector[1]
                elif (sector[1] & ~half_masks[offset]).any():
                    raise ValueError(f"The 25% mask is not a subset of the 50% mask: {key} / {offset}")
                retained_masks.append(sector[1].tobytes())
                entry = direction_case(sector[0], sector[1], sector[2], sector[4], bounds, pairs, offset)
                entry["sector_minus_random_iou"] = entry["occupancy_iou"] - random[0]["occupancy_iou"]
                by_offset[offset] = entry
            if len(set(retained_masks)) != len(OFFSETS):
                raise ValueError(f"Duplicate masks for distinct offsets: {key} / {percent}")
            per_level[percent] = {
                "random_occupancy_iou": random[0]["occupancy_iou"],
                "random_endpoints": endpoint_states(random[2], random[4], pairs),
                "sector_by_offset": by_offset,
            }
        results[key] = per_level
        window_count += 1

    aggregate = {}
    for percent in PAIRED_PERCENTS:
        per_window = [values[percent] for values in results.values()]
        cases = [case for row in per_window for case in row["sector_by_offset"].values()]
        statuses = [entry for case in cases for entry in case["endpoints"].values()]
        status_counts = {name: sum(entry["status"] == name for entry in statuses)
                         for name in ("connected", "disconnected", "unmatched")}
        exposure = {}
        for exposed in (False, True):
            scope = [row for row in statuses if any(row["endpoints_inside_removed_sector"]) == exposed]
            exposure[str(exposed).lower()] = {
                "total": len(scope), "unmatched": sum(row["status"] == "unmatched" for row in scope),
                "connected": sum(row["status"] == "connected" for row in scope),
            }
        recovery_differences = []
        for row in per_window:
            random_count = sum(entry["status"] == "connected" for entry in row["random_endpoints"].values())
            recovery_differences.extend(
                sum(entry["status"] == "connected" for entry in case["endpoints"].values()) - random_count
                for case in row["sector_by_offset"].values()
            )
        aggregate[percent] = {
            "window_direction_comparisons": len(cases),
            "sector_iou_below_random": sum(case["sector_minus_random_iou"] < 0 for case in cases),
            "mean_sector_minus_random_iou": mean(case["sector_minus_random_iou"] for case in cases),
            "sector_endpoint_status_counts": status_counts,
            "random_connected": sum(pair["status"] == "connected"
                                    for row in per_window for pair in row["random_endpoints"].values()),
            "random_pair_count": sum(len(row["random_endpoints"]) for row in per_window),
            "connected_pair_count_vs_random": {
                "fewer": sum(delta < 0 for delta in recovery_differences),
                "same": sum(delta == 0 for delta in recovery_differences),
                "more": sum(delta > 0 for delta in recovery_differences),
            },
            "by_offset": {
                offset: {name: sum(entry["status"] == name for row in per_window
                                   for entry in row["sector_by_offset"][offset]["endpoints"].values())
                         for name in status_counts} for offset in OFFSETS
            },
            "at_least_one_end_in_removed_sector": exposure,
        }
    return {
        "model_seed": SEED,
        "thinning_seed": THINNING_SEED,
        "window_count": window_count,
        "offsets_deg": OFFSETS,
        "completed_new_runs": window_count * len(PAIRED_PERCENTS) * (len(OFFSETS) - 1),
        "per_window": results,
        "aggregate": aggregate,
    }


def save_figure(path, report, args):
    from PIL import Image, ImageDraw

    key = "Town10_Medium-000670"
    width, height = 1170, 560
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((12, 10), "Town10 Medium / 000670   |   Same window, seed, and LiDAR hit count per row", fill="black")
    pair_locations = {label: pair[:2] for label, pair in ROAD_ENDPOINTS[key].items()}
    for row, percent in enumerate(PAIRED_PERCENTS):
        stats = report["per_window"][key][percent]
        for column, offset in enumerate((None, *OFFSETS)):
            if offset is None:
                source = args.reference / key / f"random-{percent}"
                statuses = stats["random_endpoints"]
            else:
                parent = args.reference / key if offset == 0 else args.runs / key / f"offset-{offset}"
                source = parent / f"sector-{percent}"
                statuses = stats["sector_by_offset"][offset]["endpoints"]
            _, _, prediction, target, valid = read_prediction(source)
            target_road = ((target == CLASS_IDS["road"]) & valid).any(axis=2)
            predicted_road = ((prediction == CLASS_IDS["road"]) & valid).any(axis=2)
            pixels = np.full((*target_road.shape, 3), (241, 244, 246), dtype=np.uint8)
            pixels[~valid.any(axis=2)] = (184, 190, 199)
            pixels[target_road & predicted_road] = (35, 121, 73)
            pixels[target_road & ~predicted_road] = (50, 109, 194)
            pixels[~target_road & predicted_road] = (222, 112, 47)
            x, y = 12 + column * 232, 37 + row * 250
            title = "Random" if offset is None else f"Sector +{offset} deg"
            count = sum(entry["status"] == "connected" for entry in statuses.values())
            draw.text((x, y), f"{percent}% · {title} · {count}/{len(statuses)} connected", fill="black")
            display = Image.fromarray(pixels.swapaxes(0, 1)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            image.paste(display.resize((220, 220), Image.Resampling.NEAREST), (x, y + 19))
            for label, status in statuses.items():
                color = "#0b3b21" if status["status"] == "connected" else "#8d185f"
                for px, py in pair_locations[label]:
                    xx, yy = x + (px + .5) * 220 / 128, y + 19 + (127.5 - py) * 220 / 128
                    draw.ellipse((xx - 4, yy - 4, xx + 4, yy + 4), outline=color, fill="white", width=2)
    draw.text((12, 538), "Green: reference road recovered   Blue: reference road missed   Orange: extra predicted road"
              "   Circles: reference endpoints", fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "summarize"))
    parser.add_argument("--reference", type=Path, default=BASE / "town10-confirmation")
    parser.add_argument("--runs", type=Path, default=BASE / "town10-sector-directions")
    parser.add_argument("--data", type=Path, default=Path("data/carlasc-town10-confirmation"))
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.stage == "run":
        if not args.upstream or not args.checkpoint:
            parser.error("Run requires --upstream and --checkpoint.")
        run(args)
        return
    if not args.report:
        parser.error("Summarize requires --report.")
    result = summarize(args)
    write_json(args.report, result)
    if args.figure:
        save_figure(args.figure, result, args)


if __name__ == "__main__":
    main()

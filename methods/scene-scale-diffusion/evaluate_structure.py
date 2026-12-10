"""Evaluate matched CarlaSC predictions by observation pattern and constraint."""

import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


STATES = ("original", "random-50", "sector-50", "random-25", "sector-25")
CLASS_IDS = {"building": 1, "road": 6, "vehicle": 10}
DISTANCE_BANDS = ((0, 10), (10, 20), (20, float("inf")))
# Development pairs annotated on reference roads. Bounds are inclusive XY cells.
ROAD_PAIRS = {
    "town10-heavy-000000": {
        "upper-road": ((12, 35), (80, 35), None, True),
        "lower-road": ((12, 69), (80, 69), None, True),
        "local-parallel-roads": ((30, 40), (30, 64), (10, 55, 30, 76), False),
    },
    "town10-heavy-000600": {
        "crossing": ((10, 58), (113, 56), None, True),
        "junction": ((85, 8), (76, 66), None, True),
    },
    "town10-light-000300": {"curve": ((12, 55), (111, 61), None, True)},
    "town10-light-001200": {
        "turn": ((15, 104), (75, 42), None, True),
        "local-separated-legs": ((12, 110), (116, 107), (0, 127, 85, 127), False),
    },
    "town10-medium-000900": {"straight": ((10, 50), (117, 58), None, True)},
}


def read_run(directory):
    load = lambda name: np.load(directory / (name + ".npy"), allow_pickle=False)
    return {
        "observation": load("observation").astype(bool),
        "prediction": load("prediction"),
        "target": load("ground_truth"),
        "valid": load("valid_mask").astype(bool),
        "run": json.loads((directory / "run.json").read_text(encoding="utf-8")),
    }


def counts(prediction, target, region):
    return {
        "tp": int((prediction & target & region).sum()),
        "fp": int((prediction & ~target & region).sum()),
        "fn": int((~prediction & target & region).sum()),
        "tn": int((~prediction & ~target & region).sum()),
    }


def rates(row):
    tp, fp, fn, tn = (row[key] for key in ("tp", "fp", "fn", "tn"))
    return {
        **row,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
    }


def ray_free_mask(points, observation, lower, upper):
    """Conservatively sample verified ego-sensor rays before retained returns."""
    shape = np.array(observation.shape)
    voxel_size = (upper - lower) / shape
    margin = np.linalg.norm(voxel_size)
    step = voxel_size.min() / 2
    points = points[((points >= lower) & (points < upper)).all(axis=1)]
    indices = np.floor((points - lower) / voxel_size).astype(int).clip(0, shape - 1)
    points = points[observation[tuple(indices.T)]]
    free = np.zeros_like(observation)
    for start in range(0, len(points), 256):
        endpoints = points[start:start + 256]
        lengths = np.linalg.norm(endpoints, axis=1)
        distance = np.arange(margin, lengths.max(), step)
        usable = (distance[None, :] <= lengths[:, None] - margin) & (lengths[:, None] > 0)
        point_ids, sample_ids = np.nonzero(usable)
        if not point_ids.size:
            continue
        fraction = distance[sample_ids] / lengths[point_ids]
        samples = endpoints[point_ids] * fraction[:, None]
        hits = np.floor((samples - lower) / voxel_size).astype(int).clip(0, shape - 1)
        free[tuple(hits.T)] = True
    return free & ~observation


def evaluate(sample, shared_unknown, distance, ray_free):
    observation, prediction, target, valid = (
        sample[key] for key in ("observation", "prediction", "target", "valid")
    )
    occupied = prediction != 0
    target_occupied = target != 0
    seen = valid & observation
    unknown = valid & ~observation
    forced = occupied | observation
    known_free = valid & ray_free
    unconstrained = unknown & ~known_free
    forced_with_rays = forced & ~ray_free
    class_masks = {"all": valid}
    for low, high in DISTANCE_BANDS:
        class_masks[f"{low}-{high}m"] = valid & (distance >= low) & (distance < high)
    return {
        "observed_hits": int(observation.sum()),
        "valid_observed_hits": int(seen.sum()),
        "observed_empty_conflicts": int((seen & ~occupied).sum()),
        "forced_observed_empty_conflicts": int((seen & ~forced).sum()),
        "original_occupancy": rates(counts(occupied, target_occupied, valid)),
        "forced_occupancy": rates(counts(forced, target_occupied, valid)),
        "forced_with_rays_occupancy": rates(counts(forced_with_rays, target_occupied, valid)),
        "ray_free_valid_voxels": int(known_free.sum()),
        "ray_free_target_occupied": int((known_free & target_occupied).sum()),
        "ray_free_predicted_occupied": int((known_free & occupied).sum()),
        "unknown": rates(counts(occupied, target_occupied, unknown)),
        "forced_unknown": rates(counts(forced, target_occupied, unknown)),
        "forced_with_rays_unknown": rates(counts(forced_with_rays, target_occupied, unknown)),
        "unconstrained": rates(counts(occupied, target_occupied, unconstrained)),
        "forced_with_rays_unconstrained": rates(counts(forced_with_rays, target_occupied, unconstrained)),
        "shared_unknown": rates(counts(occupied, target_occupied, shared_unknown)),
        "classes": {
            name: {band: rates(counts(prediction == label, target == label, region))
                   for band, region in class_masks.items()}
            for name, label in CLASS_IDS.items()
        },
        "unknown_classes": {
            name: {band: rates(counts(prediction == label, target == label, region & unknown))
                   for band, region in class_masks.items()}
            for name, label in CLASS_IDS.items()
        },
    }


def pooled(rows):
    if isinstance(rows[0], dict):
        if "tp" in rows[0]:
            return rates({key: sum(row[key] for row in rows) for key in ("tp", "fp", "fn", "tn")})
        return {key: pooled([row[key] for row in rows]) for key in rows[0]}
    return sum(rows)


def road_path(road, start, end, bounds, *, radius_cells=2):
    x0, x1, y0, y1 = bounds or (0, road.shape[0] - 1, 0, road.shape[1] - 1)
    road = road[x0:x1 + 1, y0:y1 + 1]
    cells = np.argwhere(road)

    def nearest(point):
        offset = cells - np.array(point) + np.array([x0, y0])
        distances = (offset ** 2).sum(axis=1)
        if not len(distances) or distances.min() > radius_cells ** 2:
            return None
        return tuple(cells[distances.argmin()])

    origin, goal = nearest(start), nearest(end)
    if origin is None or goal is None:
        return {"status": "unmatched", "length_m": None}
    pending = deque([(origin, 0)])
    visited = {origin}
    while pending:
        (x, y), steps = pending.popleft()
        if (x, y) == goal:
            return {"status": "connected", "length_m": round(steps * 0.4, 2)}
        for neighbor in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            a, b = neighbor
            if (0 <= a < road.shape[0] and 0 <= b < road.shape[1]
                    and road[neighbor] and neighbor not in visited):
                visited.add(neighbor)
                pending.append((neighbor, steps + 1))
    return {"status": "disconnected", "length_m": None}


def evaluate_roads(name, samples):
    reference = samples["original"]
    road = ((reference["target"] == CLASS_IDS["road"]) & reference["valid"]).any(axis=2)
    predictions = {
        state: ((sample["prediction"] == CLASS_IDS["road"]) & sample["valid"]).any(axis=2)
        for state, sample in samples.items()
    }
    rows = {}
    for label, (start, end, bounds, expected) in ROAD_PAIRS[name].items():
        actual = road_path(road, start, end, bounds)
        if actual["status"] != ("connected" if expected else "disconnected"):
            raise ValueError(f"Reference road topology does not match annotation: {name}/{label}: {actual}")
        outcomes = {state: road_path(pred, start, end, bounds) for state, pred in predictions.items()}
        for outcome in outcomes.values():
            if actual["length_m"] is not None and outcome["length_m"] is not None:
                outcome["length_delta_m"] = round(outcome["length_m"] - actual["length_m"], 2)
        rows[label] = {
            "start_xy": start,
            "end_xy": end,
            "bounds_xyxy": bounds,
            "expected_connected": expected,
            "reference": actual,
            "predictions": outcomes,
        }
    return rows


def save_preview(samples, output):
    """Render road voxels in bird's-eye view with a common color key."""
    target = samples["original"]["target"]
    valid = samples["original"]["valid"]
    road = ((target == CLASS_IDS["road"]) & valid).any(axis=2)
    preview = Image.new("RGB", (800, 620), "white")
    draw = ImageDraw.Draw(preview)
    draw.text((14, 10), "Town10 Heavy / 000000   |   Road occupancy, identical viewpoint", fill="black")
    for index, state in enumerate(("reference", *STATES)):
        x, y = 12 + index % 3 * 263, 38 + index // 3 * 275
        predicted = road if state == "reference" else (
            (samples[state]["prediction"] == CLASS_IDS["road"]) & valid
        ).any(axis=2)
        canvas = np.full((*road.shape, 3), (239, 241, 244), dtype=np.uint8)
        canvas[road & predicted] = (35, 121, 73)
        canvas[road & ~predicted] = (52, 113, 206)
        canvas[~road & predicted] = (218, 108, 46)
        canvas[~valid.any(axis=2)] = (190, 194, 200)
        draw.text((x, y), state, fill="black")
        tile = Image.fromarray(canvas.swapaxes(0, 1)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        preview.paste(tile.resize((256, 256), Image.Resampling.NEAREST), (x, y + 16))
    draw.text((14, 597), "Green: matched   Blue: missed reference road   Orange: extra road   Gray: outside valid area",
              fill="black")
    preview.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    params = json.loads(args.params.read_text(encoding="utf-8"))
    shape = np.array(params["grid_size"], dtype=int)
    lower, upper = np.array(params["min_bound"]), np.array(params["max_bound"])
    centers = [left + (np.arange(size) + 0.5) * (right - left) / size
               for left, right, size in zip(lower[:2], upper[:2], shape[:2])]
    distance = np.hypot(centers[0][:, None], centers[1][None, :])[:, :, None]

    per_frame = {}
    road_pairs = {}
    args.report.mkdir(parents=True, exist_ok=True)
    for sector_path in sorted((args.runs / "structure-consistency/sector").iterdir()):
        name = sector_path.name
        samples = {"original": read_run(args.runs / ("completion-" + name))}
        for percent in (50, 25):
            samples[f"random-{percent}"] = read_run(args.runs / "completion-density" / name / str(percent))
            samples[f"sector-{percent}"] = read_run(sector_path / str(percent))
        original = samples["original"]
        scene = original["run"]["frame"]["scene"].split("/")[-2]
        frame_id = original["run"]["frame"]["frame"]
        frame_path = (args.data / "carlasc-completion-test-frame" if name == "town10-heavy-000000"
                      else args.data / "carlasc-completion-five" / f"{scene}-{frame_id}")
        points = np.fromfile(frame_path / "velodyne.bin", dtype="<f4").reshape(-1, 4)[:, :3]
        for sample in samples.values():
            if (sample["run"]["frame"] != original["run"]["frame"]
                    or sample["run"]["seed"] != original["run"]["seed"]
                    or sample["run"]["checkpoint"] != original["run"]["checkpoint"]
                    or any(not np.array_equal(sample[key], original[key]) for key in ("target", "valid"))
                    or (sample["observation"] & ~original["observation"]).any()):
                raise ValueError(f"Mismatched run inputs for {name}")
        shared_unknown = {}
        for percent in (50, 25):
            random_hits = samples[f"random-{percent}"]["observation"]
            sector_hits = samples[f"sector-{percent}"]["observation"]
            if random_hits.sum() != sector_hits.sum():
                raise ValueError(f"Unmatched hit counts for {name}/{percent}")
            shared_unknown[percent] = original["valid"] & ~(random_hits | sector_hits)
        per_frame[name] = {
            state: evaluate(sample, shared_unknown[int(state.split("-")[-1])] if "-" in state
                            else original["valid"] & ~original["observation"], distance,
                            ray_free_mask(points, sample["observation"], lower, upper))
            for state, sample in samples.items()
        }
        road_pairs[name] = evaluate_roads(name, samples)
        if name == "town10-heavy-000000":
            save_preview(samples, args.report / "road-pattern-comparison.png")
    if len(per_frame) != 5:
        raise ValueError(f"Expected five fixed Town10 development frames, found {len(per_frame)}")
    summary = {
        "definitions": {
            "unknown": "Valid voxels without a retained hit in this observation.",
            "shared_unknown": "Valid voxels hit by neither matched pattern, or original unknown for original.",
            "false_positive_rate": "False occupied predictions divided by reference-empty voxels in region.",
            "constraint": "Force occupancy at each retained hit. No semantic class is assigned.",
            "ray_free": "Sample ego-sensor rays ending at retained hits, omitting one voxel diagonal "
                        "around each endpoint and the origin, and exclude retained hit voxels. Audit "
                        "disagreement with reference occupancy separately.",
        },
        "per_frame": per_frame,
        "pooled": {state: pooled([frame[state] for frame in per_frame.values()]) for state in STATES},
        "road_pairs": road_pairs,
    }
    base = args.runs / "structure-consistency"
    recheck = base / "recheck/town10-heavy-000000"
    if (recheck / "run.json").is_file():
        original = read_run(args.runs / "completion-town10-heavy-000000")
        repeated = read_run(recheck)
        summary["recheck"] = {
            "arrays_equal": {key: bool(np.array_equal(original[key], repeated[key]))
                             for key in ("observation", "prediction", "target", "valid")},
            "run": repeated["run"],
        }
    pilot = base / "pilot"
    if pilot.is_dir():
        summary["pilot"] = {}
        pairs = [(state, state if state != "original" else "original-100") for state in STATES]
        for window in sorted(pilot.iterdir()):
            summary["pilot"][window.name] = {
                state: json.loads((window / folder / "run.json").read_text(encoding="utf-8"))
                for state, folder in pairs
            }
    index = args.data / "carlasc-cartesian-index"
    if index.is_dir():
        summary["paired_frames_by_sequence"] = {}
        for file in sorted(index.glob("*-frames.json")):
            contents = json.loads(file.read_text(encoding="utf-8"))
            summary["paired_frames_by_sequence"][contents["scene"]] = len(contents["frames"])
    (args.report / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

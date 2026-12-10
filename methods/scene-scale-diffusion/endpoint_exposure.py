"""Plan and evaluate matched LiDAR occlusion by road endpoint exposure."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from direction_audit import SEED, THINNING_SEED, check_pair, direction_case, endpoint_states, read_prediction
from evaluate_structure import CLASS_IDS
from route_audit import frame_key, write_json
from seed_audit import BASE, EVIDENCE, ROAD_ENDPOINTS, read_windows


PERCENT = 50
MIN_BOUNDARY_MARGIN_DEG = 3.0


def bearings(indices, lower, voxel_size):
    xy = lower[:2] + (np.asarray(indices) + .5) * voxel_size[:2]
    return np.rad2deg(np.arctan2(xy[..., 1], xy[..., 0])) % 360


def geometry(hits, bounds):
    lower, upper = bounds
    voxel_size = (upper - lower) / np.array(hits.shape)
    occupied = np.flatnonzero(hits)
    xy = np.column_stack(np.unravel_index(occupied, hits.shape))[:, :2]
    return lower, voxel_size, occupied, bearings(xy, lower, voxel_size)


def candidates(hits, bounds, pairs):
    lower, size, indices, hit_angles = geometry(hits, bounds)
    count = len(indices) - max(1, len(indices) * PERCENT // 100)
    origin = np.rad2deg(np.random.default_rng(THINNING_SEED).uniform(0, 2 * np.pi))
    pair_angles = {label: bearings(value[:2], lower, size) for label, value in pairs.items()}
    result = {label: {0: [], 1: [], 2: []} for label in pairs}
    for offset in range(360):
        start = origin + offset
        from_start = (hit_angles - start) % 360
        width = float(np.partition(from_start, count)[count])
        for label, angles in pair_angles.items():
            relative = (angles - start) % 360
            edges = np.abs(((relative[:, None] - np.array([0, width]) + 180) % 360) - 180)
            margin = float(edges.min())
            if margin < MIN_BOUNDARY_MARGIN_DEG:
                continue
            exposed = (relative < width).tolist()
            result[label][sum(exposed)].append({
                "offset_deg": offset, "width_deg": width, "endpoints_in_sector": exposed,
                "boundary_margin_deg": margin,
            })
    return result


def plan(args):
    comparisons, unavailable = [], []
    if args.annotations:
        annotated = json.loads(args.annotations.read_text(encoding="utf-8"))
    else:
        annotated = {frame_key(window): ROAD_ENDPOINTS[frame_key(window)] for window in read_windows(EVIDENCE)}
    for key, annotations in annotated.items():
        if not annotations:
            unavailable.append({"window": key, "reason": "No connected reference pair met the selection criteria."})
            continue
        root = args.reference / key / "original-100"
        observation_path = root / "observation.npy"
        # Direction selection reads only observations and the previous reference annotations.
        hits = np.load(observation_path, allow_pickle=False)
        cfg = json.loads((args.data / key / "params.json").read_text(encoding="utf-8"))
        bounds = np.array(cfg["min_bound"]), np.array(cfg["max_bound"])
        pairs = {name: value for name, value in annotations.items() if value[3] == "connected"}
        for label, candidate in candidates(hits, bounds, pairs).items():
            if not candidate[0] or not candidate[1]:
                unavailable.append({"window": key, "pair": label,
                                    "eligible_by_exposed_endpoints": {k: len(v) for k, v in candidate.items()}})
                continue
            both_visible, one_blocked = min(
                ((visible, blocked) for visible in candidate[0] for blocked in candidate[1]),
                key=lambda pair: (
                    abs(pair[0]["width_deg"] - pair[1]["width_deg"]),
                    -min(pair[0]["boundary_margin_deg"], pair[1]["boundary_margin_deg"]),
                    pair[0]["offset_deg"], pair[1]["offset_deg"],
                ),
            )
            comparisons.append({
                "window": key, "pair": label, "both_visible": both_visible, "one_blocked": one_blocked,
                "endpoints": pairs[label],
                "input_sha256": hashlib.sha256(observation_path.read_bytes()).hexdigest(),
            })
    return {
        "percent": PERCENT, "model_seed": SEED, "thinning_seed": THINNING_SEED,
        "boundary_margin_deg": MIN_BOUNDARY_MARGIN_DEG,
        "selection": "Choose the smallest sector-width difference; break ties by boundary margin and offset.",
        "comparisons": comparisons, "unavailable": unavailable,
    }


def run(args, manifest, arms=("both_visible", "one_blocked")):
    seen = set()
    for pair in manifest["comparisons"]:
        window = pair["window"]
        for arm in arms:
            offset = pair[arm]["offset_deg"]
            if (window, offset) in seen:
                continue
            seen.add((window, offset))
            destination = args.runs / window / f"offset-{offset}"
            if (destination / "run.json").is_file():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable, "-B", str(Path(__file__).with_name("complete_scene.py")),
                "--upstream", str(args.upstream), "--checkpoint", str(args.checkpoint),
                "--frame-dir", str(args.data / window), "--output", str(destination),
                "--seed", str(SEED), "--observation-percent", str(PERCENT), "--observation-pattern", "sector",
                "--sector-offset-deg", str(offset), "--thinning-seed", str(THINNING_SEED),
            ]
            with destination.with_suffix(".log").open("wb") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(f"Completed {window} / offset {offset}°", flush=True)


def near_endpoints(mask, pair):
    counts = []
    occupied = np.argwhere(mask)[:, :2]
    for endpoint in pair[:2]:
        distance_squared = ((occupied - np.asarray(endpoint)) ** 2).sum(axis=1)
        counts.append(int((distance_squared <= 4).sum()))
    return counts


def measure_case(original, sample, bounds, label, pair, arm, offset=0):
    pattern = "random" if arm == "random" else "sector"
    check_pair(original, sample, original[1], PERCENT, pattern, offset)
    record, observed, volume, _, valid = sample
    if pattern == "sector":
        direction = direction_case(record, observed, volume, valid, bounds, {label: pair}, offset)
        endpoint = direction["endpoints"][label]
        if (endpoint["endpoints_inside_removed_sector"] != arm["endpoints_in_sector"]
                or abs(direction["removed_sector_width_deg"] - arm["width_deg"]) > 0.001):
            raise ValueError(f"Observed exposure does not match the frozen plan: {record['frame']}/{label}/{offset}")
    else:
        endpoint = endpoint_states(volume, valid, {label: pair})[label]
    road_cells = np.argwhere(((volume == CLASS_IDS["road"]) & valid).any(axis=2))
    lower, upper = bounds
    cell_xy = (upper - lower)[:2] / np.asarray(volume.shape[:2])
    nearest = [float(np.linalg.norm((road_cells - point) * cell_xy, axis=1).min())
               if len(road_cells) else None for point in pair[:2]]
    return {
        **endpoint,
        "retained_hits": int(observed.sum()),
        "local_retained_hits_by_endpoint": near_endpoints(observed, pair),
        "nearest_predicted_road_m_by_endpoint": nearest,
        "occupancy_iou": record["occupancy_iou"],
        "elapsed_s": record["elapsed_s"],
    }


def summarize(args, manifest):
    rows = []
    unique_runs = set()
    for design in manifest["comparisons"]:
        window, label = design["window"], design["pair"]
        pair = design["endpoints"] if "endpoints" in design else ROAD_ENDPOINTS[window][label]
        root = args.reference / window
        original = read_prediction(root / "original-100")
        if endpoint_states(original[3], original[4], {label: pair})[label]["status"] != "connected":
            raise ValueError(f"Annotated reference road does not connect: {window}/{label}")
        if hashlib.sha256((root / "original-100/observation.npy").read_bytes()).hexdigest() != design["input_sha256"]:
            raise ValueError(f"Original observation changed after angle selection: {window}")
        cfg = json.loads((args.data / window / "params.json").read_text(encoding="utf-8"))
        bounds = np.asarray(cfg["min_bound"]), np.asarray(cfg["max_bound"])
        conditions = {"random": measure_case(original, read_prediction(root / "random-50"),
                                             bounds, label, pair, "random")}
        masks = []
        for arm in ("both_visible", "one_blocked"):
            offset = design[arm]["offset_deg"]
            sample = read_prediction(args.runs / window / f"offset-{offset}")
            conditions[arm] = measure_case(original, sample, bounds, label, pair, design[arm], offset)
            masks.append(sample[1])
            unique_runs.add((window, offset))
        if np.array_equal(*masks):
            raise ValueError(f"The two exposure conditions share an identical mask: {window}/{label}")
        original_endpoint = endpoint_states(original[2], original[4], {label: pair})[label]
        rows.append({**design, "original_local_hits_by_endpoint": near_endpoints(original[1], pair),
                     "original_prediction_endpoint": original_endpoint,
                     "conditions": conditions})
    aggregate = {}
    for arm in ("random", "both_visible", "one_blocked"):
        cases = [row["conditions"][arm] for row in rows]
        aggregate[arm] = {name: sum(case["status"] == name for case in cases)
                          for name in ("connected", "disconnected", "unmatched")}
    window_counts = {}
    for row in rows:
        totals = window_counts.setdefault(row["window"], {"pairs": 0, "random": 0, "both_visible": 0,
                                                          "one_blocked": 0})
        totals["pairs"] += 1
        for arm, result in row["conditions"].items():
            totals[arm] += result["status"] == "connected"
    originally_connected = [row for row in rows if row["original_prediction_endpoint"]["status"] == "connected"]
    losses = {arm: {state: sum(row["conditions"][arm]["status"] == state for row in originally_connected)
                    for state in ("connected", "disconnected", "unmatched")}
              for arm in ("random", "both_visible", "one_blocked")}
    return {
        "retained_percent": PERCENT,
        "window_count": len({row["window"] for row in rows}),
        "compared_endpoint_pairs": len(rows),
        "completed_new_runs": len(unique_runs),
        "by_condition": aggregate,
        "originally_connected_pairs": len(originally_connected),
        "originally_connected_by_condition": losses,
        "connected_counts_by_window": window_counts,
        "unavailable": manifest["unavailable"],
        "paired_results": rows,
    }


def save_figure(path, results, args):
    from PIL import Image, ImageDraw

    rows = results["paired_results"]
    figure = Image.new("RGB", (720, 56 + len(rows) * 240), "white")
    draw = ImageDraw.Draw(figure)
    draw.text((12, 9), "Road recovery at 50% LiDAR hits", fill="black")
    for index, row in enumerate(rows):
        window, label = row["window"], row["pair"]
        endpoints = (row["endpoints"] if "endpoints" in row else ROAD_ENDPOINTS[window][label])[:2]
        y = 30 + index * 240
        draw.text((12, y), f"{window} / {label}", fill="black")
        for column, arm in enumerate(("random", "both_visible", "one_blocked")):
            source = (args.reference / window / "random-50" if arm == "random" else
                      args.runs / window / f"offset-{row[arm]['offset_deg']}")
            _, _, prediction, target, valid = read_prediction(source)
            truth = ((target == CLASS_IDS["road"]) & valid).any(axis=2)
            pred = ((prediction == CLASS_IDS["road"]) & valid).any(axis=2)
            pixels = np.full((*truth.shape, 3), (239, 242, 245), dtype=np.uint8)
            pixels[~valid.any(axis=2)] = (184, 190, 198)
            pixels[truth & pred], pixels[truth & ~pred], pixels[~truth & pred] = (
                (35, 121, 73), (50, 109, 194), (222, 112, 47)
            )
            x = 12 + column * 236
            case = row["conditions"][arm]
            heading = {"random": "Random", "both_visible": "Sector misses both ends",
                       "one_blocked": "Sector covers one end"}[arm]
            draw.text((x, y + 15), f"{heading} · {case['status']}", fill="black")
            tile = Image.fromarray(pixels.swapaxes(0, 1)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            figure.paste(tile.resize((198, 198), Image.Resampling.NEAREST), (x, y + 32))
            for (px, py), covered in zip(endpoints,
                                          case.get("endpoints_inside_removed_sector", [False, False]), strict=True):
                xx, yy = x + (px + .5) * 198 / 128, y + 32 + (127.5 - py) * 198 / 128
                fill = "#662653" if covered else "white"
                draw.ellipse((xx - 4, yy - 4, xx + 4, yy + 4), outline="#30263a", fill=fill, width=2)
    draw.text((12, 36 + len(rows) * 240),
              "Green: recovered road   Blue: missing road   Orange: extra road   Filled circle: covered end",
              fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run", "summarize"))
    parser.add_argument("--data", type=Path, default=Path("data/carlasc-town10-confirmation"))
    parser.add_argument("--reference", type=Path, default=BASE / "town10-confirmation")
    parser.add_argument("--runs", type=Path, default=BASE / "town10-endpoint-exposure")
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, help="Reference endpoint annotations grouped by frame key")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    if args.stage != "plan":
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        if args.stage == "run":
            if not args.upstream or not args.checkpoint:
                parser.error("Run requires --upstream and --checkpoint.")
            run(args, manifest)
        else:
            if not args.report:
                parser.error("Summarize requires --report.")
            results = summarize(args, manifest)
            write_json(args.report, results)
            if args.figure:
                save_figure(args.figure, results, args)
        return
    if args.manifest.exists():
        parser.error("The angle selection is already frozen.")
    write_json(args.manifest, plan(args))


if __name__ == "__main__":
    main()

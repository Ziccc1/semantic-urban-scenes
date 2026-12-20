"""Offline evaluation for fixed candidate pools and road graph controls."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from feedback_geometry import paths, score_endpoints


BUDGETS = (1, 3, 5, 9)


def official_rank(item):
    return (item["seam"]["missing_columns"], item["seam"]["road_height_p95_m"],
            item["retention"]["protected_class_change_rate"])


def external_accept(item):
    seam, retained = item["seam"], item["retention"]
    return (seam["longest_missing_run_m"] < 1 and seam["crossing_columns"] >= 4
            and seam["road_height_p95_m"] is not None and seam["road_height_p95_m"] <= .35
            and retained["protected_class_change_rate"] is not None
            and retained["protected_class_change_rate"] <= .02
            and retained["protected_height_p95_m"] is not None and retained["protected_height_p95_m"] <= .15)


def replay(sample, candidates):
    rows = []
    for budget in BUDGETS:
        if len(candidates) < budget:
            continue
        prefix = candidates[:budget]
        eligible = [item for item in prefix if item["eligible"]]
        good = [item for item in prefix if external_accept(item)]
        chosen = min(eligible, key=official_rank, default=None)
        best = min(good, key=lambda item: (item["seam"]["longest_missing_run_m"],
                                          -item["seam"]["crossing_columns"],
                                          item["seam"]["road_height_p95_m"]), default=None)
        rows.append({"sample_id": sample, "extra_budget": budget,
                     "first_qualified": eligible[0]["id"] if eligible else None,
                     "first_qualified_calls": prefix.index(eligible[0]) + 1 if eligible else budget,
                     "first_qualified_passes_review": bool(eligible and external_accept(eligible[0])),
                     "current_choice": chosen["id"] if chosen else None,
                     "current_choice_passes_review": bool(chosen and external_accept(chosen)),
                     "best_reviewed": best["id"] if best else None,
                     "pool_has_reviewed_candidate": bool(good),
                     "missed_reviewed_candidate": bool(good and not (chosen and external_accept(chosen)))})
    return rows


def write_csv(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def pool(args):
    if args.archive.is_dir():
        cases = [(item["sample_id"], item["candidates"]) for p in sorted(args.archive.glob("*/screen.json"))
                 if (item := json.loads(p.read_text()))["triggered"]]
    else:
        raw = json.loads(args.archive.read_text(encoding="utf-8"))["samples"]
        cases = [(sample, step["candidates"]) for sample, item in raw.items()
                 for step in item["repair"].get("steps", [])[:1] if step.get("candidates")]
    rows = [row for sample, candidates in cases for row in replay(sample, candidates)]
    summary = {}
    for budget in BUDGETS:
        current = [row for row in rows if row["extra_budget"] == budget]
        summary[budget] = {"count": len(current), **{
            field: sum(row[field] for row in current)
            for field in ("first_qualified_passes_review", "current_choice_passes_review",
                          "pool_has_reviewed_candidate", "missed_reviewed_candidate")}}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    write_csv(args.output / "per_budget.csv", rows)
    print(json.dumps(summary))


def screen(args):
    cases = [json.loads(p.read_text()) for p in sorted(args.runs.glob("*/screen.json"))]
    triggered = [case for case in cases if case["triggered"]]
    matched = [case for case in triggered if len(case["candidates"]) == 9]
    rows = []
    for case in matched:
        candidates = case["candidates"]
        diffusion = next((item for item in candidates if item["selected"]), None)
        diffusion_pass = diffusion is not None and external_accept(diffusion)
        unet = case["unet"]
        unet_pass = unet["adopted"] and not unet["protected_changes"] and not unet["new_building_overlap"]
        unet_pass = unet_pass and external_accept({"seam": unet["after"], "retention": {
            "protected_class_change_rate": 0., "protected_height_p95_m": 0.,
        }})
        seconds = sum(item["seconds"] for item in candidates)
        reused = sum(item.get("new_diffusion_call") is False for item in candidates)
        rows.append({"sample_id": case["sample_id"], "space_block": case["space_block"],
                     "rule_adopted": case["rule"]["adopted"], "unet_adopted": unet["adopted"],
                     "diffusion_pass": diffusion_pass, "unet_pass": unet_pass,
                     "hybrid_pass": unet_pass or diffusion_pass, "diffusion_extra_calls": len(candidates),
                     "hybrid_extra_calls": 0 if unet_pass else len(candidates),
                     "cached_candidates": reused,
                     "diffusion_seconds": seconds, "hybrid_seconds": unet["seconds"] + (0 if unet_pass else seconds)})
    summary = {"screened": len(cases), "triggered": len(triggered),
               "trigger_rate": len(triggered) / len(cases) if cases else None,
               "paired_fixed_nine": len(rows), "space_blocks_in_pairs": len({tuple(r["space_block"]) for r in rows}),
               **{key: sum(row[key] for row in rows) for key in (
                   "rule_adopted", "unet_adopted", "diffusion_pass", "unet_pass", "hybrid_pass",
                   "diffusion_extra_calls", "hybrid_extra_calls", "cached_candidates", "diffusion_seconds", "hybrid_seconds")}}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    write_csv(args.output / "paired.csv", rows)
    print(json.dumps(summary))


def control_pairs(truth, edit):
    rows, cols = np.nonzero(edit)
    if not len(rows):
        return []
    endpoints = []
    for row in (max(0, min(rows) - 1), min(truth.shape[0] - 1, max(rows) + 1)):
        road_cols = np.flatnonzero(np.isfinite(truth[row]))
        groups = np.split(road_cols, np.flatnonzero(np.diff(road_cols) > 1) + 1)
        endpoints.append([(row, int(group[len(group) // 2])) for group in groups if len(group)])
    pairs = []
    for start in endpoints[0]:
        distances, _ = paths(truth, start)
        for end in endpoints[1]:
            length = distances.get(end)
            pairs.append({"start": start, "end": end, "connected": length is not None,
                          "reference_length_m": length})
    return pairs


def graph(args):
    with np.load(args.reference) as data:
        truth, damaged, edit = (data[key] for key in ("complete_road_m", "damaged_road_m", "edit"))
    predictions = {"damaged": damaged}
    if args.weights:
        import torch
        from road_repair_model import load_model, rule_repair
        from train_road_repair import apply_prediction, predict, tensors

        torch.set_num_threads(min(4, torch.get_num_threads()))
        with np.load(args.reference) as data:
            dataset = {key: data[key] for key in data.files}
        model, threshold = load_model(args.weights, args.device)
        rule = np.stack([rule_repair(*case) for case in zip(dataset["damaged"], edit, dataset["building"])])
        unet = apply_prediction(predict(model, tensors(dataset), 24, args.device), dataset, threshold)
        nearest = dataset["nearest_road_m"]
        for name, occupancy in (("rule", rule), ("unet", unet)):
            predictions[name] = np.where(np.isfinite(damaged), damaged, np.where(occupancy, nearest, np.nan))
    if args.predictions:
        with np.load(args.predictions) as data:
            for name in data.files:
                if data[name].shape != truth.shape:
                    raise ValueError("Predicted masks must match the reference windows")
                values = data[name]
                if values.dtype.kind != "f":
                    raise ValueError("Graph evaluation requires predicted road heights in meters, with NaN off-road")
                predictions[name] = values
    rows = []
    for index in range(len(truth)):
        pairs = control_pairs(truth[index], edit[index])
        observed = np.isfinite(truth[index])
        for variant, values in predictions.items():
            road = values[index]
            occupied = np.isfinite(road)
            union = np.count_nonzero(observed | occupied)
            rows.extend({"index": index, "variant": variant,
                         "iou": np.count_nonzero(observed & occupied) / max(1, union), **result}
                        for result in score_endpoints(road, pairs))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "endpoints.csv", rows)
    summary = {}
    for variant in predictions:
        group = [row for row in rows if row["variant"] == variant]
        summary[variant] = {"pairs": len(group), "windows": len({r["index"] for r in group}),
                            **{key: sum(row["status"] == key for row in group)
                               for key in ("correct", "broken", "unmatched", "false_connection")}}
        summary[variant]["expected_connections"] = sum(row["connected"] for row in group)
        summary[variant]["expected_separations"] = sum(not row["connected"] for row in group)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


def summarize(args):
    rows = []
    branches = []
    for path in sorted(args.runs.glob("*/*/summary.json")):
        branch = json.loads(path.read_text())
        branches.append(branch)
        for step in branch["steps"]:
            seam = step.get("seam", {})
            rows.append({"sample_id": branch["sample_id"], "strategy": branch["strategy"], "seed": branch["seed"],
                         "step": step["step"], "status": step["status"], "branch_status": branch["status"],
                         "reachable_x_m": step.get("reachable_x_m"),
                         "missing_columns": seam.get("missing_columns"),
                         "height_p95_m": seam.get("road_height_p95_m"),
                         "calls": step["diffusion_calls"],
                         "new_calls": sum(item["new_diffusion_call"] for item in step["attempts"]),
                         "written_back": step.get("feedback", {}).get("accepted"),
                         "elapsed_s": step["elapsed_s"], "summary_path": str(path)})
    if not rows:
        raise ValueError("No completed rollout reports were found")
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "steps.csv", rows)
    results = {}
    for strategy in sorted({branch["strategy"] for branch in branches}):
        group = [branch for branch in branches if branch["strategy"] == strategy]
        last_steps = [next((s for s in reversed(branch["steps"]) if s["status"] == "complete"), {})
                      for branch in group]
        final_road = [step["reachable_x_m"] for step in last_steps if step.get("reachable_x_m") is not None]
        results[strategy] = {"starts": len({branch["sample_id"] for branch in group}), "branches": len(group),
                             "complete": sum(branch["status"] == "complete" for branch in group),
                             "stopped": sum(branch["status"] == "stopped" for branch in group),
                             "cross_block_triangles": sum(sum(branch["cross_block_triangles"]) for branch in group),
                             "diffusion_calls": sum(s["diffusion_calls"] for branch in group for s in branch["steps"]),
                             "median_reachable_x_m": float(np.median(final_road)) if final_road else None}
    (args.output / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"{len(rows)} steps across {len({r['summary_path'] for r in rows})} branches")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("pool")
    command.add_argument("archive", type=Path)
    command.add_argument("output", type=Path)
    command.set_defaults(run=pool)
    command = commands.add_parser("screen")
    command.add_argument("runs", type=Path)
    command.add_argument("output", type=Path)
    command.set_defaults(run=screen)
    command = commands.add_parser("graph")
    command.add_argument("reference", type=Path)
    command.add_argument("output", type=Path)
    command.add_argument("--predictions", type=Path)
    command.add_argument("--weights", type=Path)
    command.add_argument("--device", default="cpu")
    command.set_defaults(run=graph)
    command = commands.add_parser("rollouts")
    command.add_argument("runs", type=Path)
    command.add_argument("output", type=Path)
    command.set_defaults(run=summarize)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

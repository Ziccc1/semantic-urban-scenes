"""Repeat the CarlaOcc endpoint contrast using new, geometry-selected directions."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from direction_audit import read_prediction
from endpoint_exposure import candidates, measure_case, run
from route_audit import write_json


COHORTS = {
    "Town10HD": ("carlaocc-endpoint", "carlaocc-ssd-pilot", "carlaocc-ssd-pilot", "carlaocc-endpoint-exposure"),
    "Town02": ("carlaocc-town02-endpoint", "carlaocc-town02-adapted", "carlaocc-town02-reference", "carlaocc-town02-endpoint"),
}
ARMS = ("both_visible", "one_blocked")
STATES = ("connected", "disconnected", "unmatched")
PREFERRED_SEPARATIONS = (15, 10)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def angle_gap(a, b):
    return abs((a - b + 180) % 360 - 180)


def inputs(args, cohort):
    name, dataset, reference, prior = COHORTS[cohort]
    return args.results / f"{name}-results.json", args.data / dataset, args.outputs / reference, args.outputs / prior


def bounds(dataset, window):
    params = read_json(dataset / window / "params.json")
    return np.array(params["min_bound"]), np.array(params["max_bound"])


def first_choices(geometry, prior, gap):
    available = {arm: [option for option in geometry[exposure]
                       if angle_gap(option["offset_deg"], prior[arm]["offset_deg"]) >= gap]
                 for exposure, arm in enumerate(ARMS)}
    return {arm: [option for option in choices
                  if any(angle_gap(option["offset_deg"], other["offset_deg"]) >= gap for other in choices)]
            for arm, choices in available.items()}


def rank_pair(pair):
    visible, blocked = pair
    return (abs(visible["width_deg"] - blocked["width_deg"]),
            angle_gap(visible["offset_deg"], blocked["offset_deg"]),
            -min(arm["boundary_margin_deg"] for arm in pair), visible["offset_deg"], blocked["offset_deg"])


def select_directions(geometry, previous):
    prior = {"stage": "prior", **{arm: previous[arm] for arm in ARMS}}
    for gap in PREFERRED_SEPARATIONS:
        first = first_choices(geometry, prior, gap)
        if not all(first.values()):
            continue
        visible, blocked = min(((a, b) for a in first[ARMS[0]] for b in first[ARMS[1]]), key=rank_pair)
        pair_one = {"stage": "new", "both_visible": visible, "one_blocked": blocked}
        second = {arm: [option for option in first[arm]
                        if angle_gap(option["offset_deg"], pair_one[arm]["offset_deg"]) >= gap]
                  for arm in ARMS}
        visible, blocked = min(((a, b) for a in second[ARMS[0]] for b in second[ARMS[1]]), key=rank_pair)
        return gap, [prior, pair_one, {"stage": "new", "both_visible": visible, "one_blocked": blocked}]
    gap = PREFERRED_SEPARATIONS[0]
    blocked = first_choices(geometry, prior, gap)["one_blocked"]
    if not blocked:
        raise ValueError(f"No separated blocked directions: {previous['window']}")
    visible = prior["both_visible"]
    first = min(blocked, key=lambda option: rank_pair((visible, option)))
    second = min((option for option in blocked if angle_gap(option["offset_deg"], first["offset_deg"]) >= gap),
                 key=lambda option: rank_pair((visible, option)))
    return gap, [prior, *[{"stage": "new", "both_visible": visible, "one_blocked": option,
                           "reused_visible": True} for option in (first, second)]]


def plan(args):
    selected = []
    for cohort in COHORTS:
        report, dataset, reference, _ = inputs(args, cohort)
        for row in read_json(report)["paired_results"]:
            if row["original_prediction_endpoint"]["status"] != "connected":
                continue
            window, label, endpoints = row["window"], row["pair"], row["endpoints"]
            scan = reference / window / "original-100/observation.npy"
            scan_digest = hashlib.sha256(scan.read_bytes()).hexdigest()
            if scan_digest != row["input_sha256"]:
                raise ValueError(f"The original scan changed: {window}")
            geometry = candidates(np.load(scan, allow_pickle=False), bounds(dataset, window), {label: endpoints})[label]
            gap, pairs = select_directions(geometry, row)
            selected.append({"cohort": cohort, "window": window, "pair": label, "endpoints": endpoints,
                             "input_sha256": scan_digest, "direction_pairs": pairs, "min_angular_separation_deg": gap})
    if len(selected) != 5:
        raise ValueError("Expected five previously connected endpoint pairs")
    return {"direction_selection": "Prefer offsets at least 15 degrees apart within each arm, or 10 if needed. "
            "If the visible arm cannot support two new directions, retain its prior output and vary only the blocked arm. "
            "Minimize paired width difference, then rotation, then maximize boundary margin.",
            "endpoints": selected}


def run_new(args, manifest):
    for cohort in COHORTS:
        _, dataset, _, _ = inputs(args, cohort)
        subset = [{"window": entry["window"], **pair} for entry in manifest["endpoints"]
                  if entry["cohort"] == cohort for pair in entry["direction_pairs"] if pair["stage"] == "new"]
        runner = SimpleNamespace(data=dataset, runs=args.runs, upstream=args.upstream, checkpoint=args.checkpoint)
        run(runner, {"comparisons": [row for row in subset if not row.get("reused_visible")]})
        run(runner, {"comparisons": [row for row in subset if row.get("reused_visible")]}, arms=("one_blocked",))


def summarize(args, manifest):
    endpoints = []
    for entry in manifest["endpoints"]:
        _, dataset, reference, prior = inputs(args, entry["cohort"])
        window, label, pair = entry["window"], entry["pair"], entry["endpoints"]
        original_folder = reference / window / "original-100"
        if hashlib.sha256((original_folder / "observation.npy").read_bytes()).hexdigest() != entry["input_sha256"]:
            raise ValueError(f"The original scan changed: {window}")
        original = read_prediction(original_folder)
        region = bounds(dataset, window)
        designs = []
        masks = {}
        for design in entry["direction_pairs"]:
            outcomes = {}
            for arm in ARMS:
                reused = design["stage"] == "prior" or (arm == "both_visible" and design.get("reused_visible"))
                source = prior if reused else args.runs
                offset = design[arm]["offset_deg"]
                variant = read_prediction(source / window / f"offset-{offset}")
                digest = hashlib.sha256(variant[1].tobytes()).hexdigest()
                if digest in masks and masks[digest] != offset:
                    raise ValueError(f"Different directions share an observation mask: {window}")
                masks[digest] = offset
                outcomes[arm] = measure_case(original, variant, region, label, pair, design[arm], offset)
            width_gap = abs(design["both_visible"]["width_deg"] - design["one_blocked"]["width_deg"])
            designs.append({**design, "width_difference_deg": width_gap, "outcomes": outcomes})
        counts = {}
        for stage in ("new", "all"):
            subset = [design for design in designs if stage == "all" or design["stage"] == stage]
            counts[stage] = {}
            for arm in ARMS:
                unique = {design[arm]["offset_deg"]: design["outcomes"][arm]["status"] for design in subset
                          if stage == "all" or arm != "both_visible" or not design.get("reused_visible")}
                statuses = list(unique.values())
                counts[stage][arm] = {state: statuses.count(state) for state in STATES}
        endpoints.append({**entry, "direction_pairs": designs, "counts": counts})
    contrasts = {}
    for stage in ("new", "all"):
        differences = [row["counts"][stage]["both_visible"]["connected"] -
                       row["counts"][stage]["one_blocked"]["connected"] for row in endpoints
                       if not any(pair.get("reused_visible") for pair in row["direction_pairs"])]
        contrasts[stage] = {"less_connected_when_one_blocked": sum(delta > 0 for delta in differences),
                            "tied": differences.count(0),
                            "more_connected_when_one_blocked": sum(delta < 0 for delta in differences)}
    new_runs = sum(sum(row["counts"]["new"][arm].values()) for row in endpoints for arm in ARMS)
    return {"endpoint_pairs": len(endpoints), "new_runs": new_runs, "contrasts_by_endpoint": contrasts,
            "results": endpoints}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run", "summarize"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("methods/scene-scale-diffusion/results/structure-consistency"))
    parser.add_argument("--outputs", type=Path, default=Path("outputs/scene-scale-diffusion/structure-consistency"))
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.stage == "plan":
        if args.manifest.exists():
            parser.error("The direction selections are already frozen.")
        write_json(args.manifest, plan(args))
    elif args.stage == "run":
        if not args.upstream or not args.checkpoint:
            parser.error("Run requires --upstream and --checkpoint.")
        run_new(args, read_json(args.manifest))
    else:
        if not args.report:
            parser.error("Summarize requires --report.")
        write_json(args.report, summarize(args, read_json(args.manifest)))


if __name__ == "__main__":
    main()

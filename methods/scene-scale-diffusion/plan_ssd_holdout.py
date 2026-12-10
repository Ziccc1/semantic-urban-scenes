"""Audit remaining CarlaSC holdout coverage after all evaluated SSD windows."""

import argparse
import json
from pathlib import Path

import numpy as np

from register_carlasc_routes import rigid
from route_audit import write_json
from screen_town10_footprints import footprint_gaps, maximum_separated_set, screen


def town07_clearance(index, registration):
    pairs = registration["towns"]["Town07"]["pairs"]

    def transform(source, target, check=False):
        pair = pairs[f"Town07_{source}_to_Town07_{target}"]
        if check:
            pair = pair["independent_heldout_refit"]
        return rigid(pair["yaw_degrees"], pair["translation_m"])

    def poses(density, matrix):
        table = np.loadtxt(index / f"Town07_{density}-poses.txt").reshape(-1, 3, 4)
        centers = table[:, :2, 3] @ matrix[:2, :2].T + matrix[:2, 2]
        forward = table[:, :2, 0] @ matrix[:2, :2].T
        forward /= np.linalg.norm(forward, axis=1)[:, None]
        left = np.stack((-forward[:, 1], forward[:, 0]), axis=1)
        return centers, np.stack((forward, left), axis=1)

    light = transform("Light", "Heavy")
    registered = {"Heavy": poses("Heavy", np.eye(3)), "Light": poses("Light", light)}
    if not np.allclose(light, transform("Light", "Heavy", True)):
        raise ValueError("The Town07 Heavy–Light fit has changed")
    known = {"Heavy": [0, 419, 1750], "Light": [1248, 1651]}
    possible_medium = [poses("Medium", matrix) for matrix in (
        transform("Medium", "Heavy"),
        light @ transform("Medium", "Light"),
        light @ transform("Medium", "Light", True),
    )]
    prior = tuple(np.concatenate([registered[name][axis][frames] for name, frames in known.items()]
                                 + [route[axis][[773]] for route in possible_medium])
                  for axis in (0, 1))
    return registered, {name: footprint_gaps(*route, *prior).min(axis=1)
                        for name, route in registered.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("data/carlasc-cartesian-index"))
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    registration = json.loads(args.registration.read_text(encoding="utf-8"))
    registered, town07 = town07_clearance(args.index, registration)
    town10 = screen(args.index, registration, {"Medium": [670], "Light": [190, 449]})
    levels = (0, 1, 2, 5)
    report = {
        "Town07": {route: {str(level): int((gap > level).sum()) for level in levels}
                   for route, gap in town07.items()},
        "Town10": {route: {str(level): sum(frame["worst_axis_separation_m"] > level
                                          for frame in row["candidate_frames"]) for level in levels}
                   for route, row in town10["by_density"].items()},
        "Town07_Medium": "Common map registration unresolved; excluded from the candidate inventory.",
        "Town07_exclusion": "Independent Heavy/Light transform plus three alternative Medium footprint projections.",
    }
    # These candidates can estimate settings within route, without counting nearby
    # frames as new independent areas.
    (centers, axes), gaps = registered["Light"], town07["Light"]
    choices = np.flatnonzero(gaps > 5)
    candidates = {route: {"candidate_frames": [
        {"frame": f"{frame:06d}", "worst_axis_separation_m": float(town07[route][frame])}
        for frame in np.flatnonzero(town07[route] > 5)] if route in town07 else []}
        for route in ("Heavy", "Medium", "Light")}
    report["Town07_maximum_separated_set"] = maximum_separated_set([registered], candidates)
    if not len(choices):
        write_json(args.report, report)
        parser.error("No additional Town07 Light windows with more than 5 m clearance")
    between = footprint_gaps(centers[choices], axes[choices], centers[choices], axes[choices])
    separation = np.minimum(between, np.minimum(gaps[choices, None], gaps[choices]))
    best = np.unravel_index(separation.argmax(), separation.shape)
    selected = list(choices[list(best)]) if separation[best] > 5 else [int(gaps.argmax())]
    rows = [{"sequence": "Town07_Light", "frame": f"{frame:06d}", "split": "val",
             "candidate_prior_gap_m": round(float(gaps[frame]), 3)} for frame in selected]
    report["Town07_Light_selected"] = rows
    report["Town07_Light_best_two_window_clearance_m"] = round(float(separation[best]), 3)
    write_json(args.report, report)
    write_json(args.manifest, {"scope": "Additional Town07 Light holdout check; other strata lack coverage.",
                               "model_seed": 42, "thinning_seed": 0, "windows": rows})


if __name__ == "__main__":
    main()

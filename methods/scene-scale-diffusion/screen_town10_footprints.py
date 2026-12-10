"""Screen Town10 windows for overlap with prior SSD experiment footprints."""

import argparse
import json
from pathlib import Path

import numpy as np

from register_carlasc_routes import rigid


HALF_WINDOW_M = 25.6
DENSITIES = ("Heavy", "Medium", "Light")
EXPERIMENT_ANCHORS = {
    "Heavy": [0, 600, 846],
    "Medium": [0, 900, 1679],
    "Light": [300, 609, 1200],
}


def coordinates(index, density, matrix):
    sequence = f"Town10_{density}"
    poses = np.loadtxt(index / f"{sequence}-poses.txt").reshape(-1, 3, 4)
    centers = poses[:, :2, 3] @ matrix[:2, :2].T + matrix[:2, 2]
    heading = poses[:, :2, 0] @ matrix[:2, :2].T
    angles = np.arctan2(heading[:, 1], heading[:, 0])
    forward = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    left = np.stack((-np.sin(angles), np.cos(angles)), axis=1)
    return centers, np.stack((forward, left), axis=1)


def footprint_gaps(centers, axes, previous_centers, previous_axes):
    """Largest separating-axis gap for each pair of oriented square footprints."""
    offsets = centers[:, None] - previous_centers[None]
    candidate_projections = np.abs(np.einsum("nki,nmi->nmk", axes, offsets))
    previous_projections = np.abs(np.einsum("mki,nmi->nmk", previous_axes, offsets))
    radii = np.abs(np.einsum("nki,mji->nmkj", axes, previous_axes))
    candidate_axis_gaps = candidate_projections - HALF_WINDOW_M * (1 + radii.sum(axis=-1))
    previous_axis_gaps = previous_projections - HALF_WINDOW_M * (1 + radii.sum(axis=-2))
    return np.maximum(candidate_axis_gaps.max(axis=-1), previous_axis_gaps.max(axis=-1))


def maximum_separated_set(projections, results, threshold=5.0):
    keys = [(density, int(row["frame"])) for density in DENSITIES
            for row in results[density]["candidate_frames"] if row["worst_axis_separation_m"] > threshold]
    if not keys:
        return {"gap_threshold_m": threshold, "candidate_frames": 0, "maximum_windows": 0}
    compatible = np.ones((len(keys), len(keys)), dtype=bool)
    for poses in projections:
        centers, axes = (np.array([poses[density][axis][frame] for density, frame in keys])
                         for axis in (0, 1))
        compatible &= footprint_gaps(centers, axes, centers, axes) > threshold
    neighbors = [sum(1 << int(i) for i in np.flatnonzero(row)) for row in compatible]
    best = []

    def search(remaining, selected):
        nonlocal best
        if len(selected) > len(best):
            best = selected
        while remaining and len(selected) + remaining.bit_count() > len(best):
            bit = remaining & -remaining
            remaining ^= bit
            vertex = bit.bit_length() - 1
            search(remaining & neighbors[vertex], selected + [vertex])

    search((1 << len(keys)) - 1, [])
    return {"gap_threshold_m": threshold, "candidate_frames": len(keys), "maximum_windows": len(best),
            "example": [{"density": keys[i][0], "frame": f"{keys[i][1]:06d}"} for i in best]}


def save_figure(path, coordinates_by_density, report, additional=()):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Polygon

    colors = {"Heavy": "#006b7d", "Medium": "#96541a", "Light": "#6547ad"}
    figure, axis = plt.subplots(figsize=(8.4, 7.2), layout="constrained")
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * HALF_WINDOW_M
    for density, (centers, axes) in coordinates_by_density.items():
        axis.plot(*centers.T, color=colors[density], linewidth=1.2, alpha=.9)
        for frame in report["known_experiment_frames"][density]:
            corners = centers[frame] + square @ axes[frame]
            axis.add_patch(Polygon(corners, facecolor="#b25a50", edgecolor="#9b3229",
                                   linewidth=.8, alpha=.20))
        candidates = [int(row["frame"]) for row in report["by_density"][density]["candidate_frames"]
                      if row["worst_axis_separation_m"] > 5]
        if candidates:
            axis.scatter(*centers[candidates].T, color=colors[density], s=9, linewidths=0)
    displayed = [*report.get("windows_for_confirmation", {}).get("windows", []), *additional]
    for window in displayed:
        density = window["sequence"].split("_")[-1]
        frame = int(window["frame"])
        centers, axes = coordinates_by_density[density]
        corners = centers[frame] + square @ axes[frame]
        axis.add_patch(Polygon(corners, facecolor="none", edgecolor="#216740", linewidth=1.9))
        axis.annotate(f"{density} {window['frame']}", centers[frame], xytext=(5, 5),
                      textcoords="offset points", weight="bold", color="#174d2f")
    axis.set_aspect("equal", adjustable="datalim")
    axis.set(title="Town10 experiment footprints", xlabel="Heavy-route map X (m)", ylabel="Heavy-route map Y (m)")
    axis.grid(alpha=.23)
    legend = [Line2D([0], [0], color=color, label=f"{name} route") for name, color in colors.items()]
    legend.extend([Patch(facecolor="#b25a50", alpha=.25, label="Previously evaluated window"),
                   Patch(facecolor="none", edgecolor="#216740", label="Confirmation window")])
    axis.legend(handles=legend, loc="best", fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)


def screen(index, registration, extra_anchors=None, figure=None, additional=()):
    records = registration["towns"]["Town10"]["pairs"]

    def transform(source, target, refit=False):
        pair = records[f"Town10_{source}_to_Town10_{target}"]
        if refit:
            pair = pair["independent_heldout_refit"]
        return rigid(pair["yaw_degrees"], pair["translation_m"])

    primary_medium = transform("Medium", "Heavy")
    variants = {
        "stable_spanning_tree": (primary_medium, primary_medium @ np.linalg.inv(transform("Medium", "Light"))),
        "independent_refit_tree": (transform("Medium", "Heavy", True),
                                   transform("Medium", "Heavy", True) @ np.linalg.inv(transform("Medium", "Light", True))),
        "direct_fit": (primary_medium, transform("Light", "Heavy")),
    }
    anchors = {density: sorted(set(EXPERIMENT_ANCHORS[density]) | set((extra_anchors or {}).get(density, [])))
               for density in DENSITIES}
    combined_gaps = {}
    projections = []
    for medium, light in variants.values():
        by_density = {name: coordinates(index, name, transform)
                      for name, transform in zip(DENSITIES, (np.eye(3), medium, light), strict=True)}
        projections.append(by_density)
        previous_centers, previous_axes = (
            np.concatenate([by_density[name][axis][anchors[name]] for name in DENSITIES]) for axis in (0, 1)
        )
        for name, (centers, axes) in by_density.items():
            worst = footprint_gaps(centers, axes, previous_centers, previous_axes).min(axis=1)
            combined_gaps[name] = np.minimum(combined_gaps.get(name, worst), worst)

    results = {}
    for density, gap in combined_gaps.items():
        inv = json.loads((index / f"Town10_{density}-frames.json").read_text(encoding="utf-8"))
        frames = np.array(sorted(map(int, inv["frames"])))
        scoped = gap[frames]
        results[density] = {
            "paired_frames": int(len(frames)),
            "outside_prior_footprints": int((scoped > 0).sum()),
            "more_than_2m_gap": int((scoped > 2).sum()),
            "more_than_5m_gap": int((scoped > 5).sum()),
            "largest_separation_m": round(float(scoped.max()), 3),
            "candidate_frames": [{"frame": f"{frame:06d}", "worst_axis_separation_m": round(float(value), 3)}
                                 for frame, value in zip(frames, scoped, strict=True) if value > 0],
        }
    report = {
        "scope": "Town10 only; candidate frames may overlap one another.",
        "footprint": "51.2 m square projected using the native pose heading.",
        "registration_hypotheses": list(variants),
        "known_experiment_frames": anchors,
        "by_density": results,
        "independent_window_capacity": maximum_separated_set(projections, results),
    }
    primary, secondary = ("Medium", "Light")
    frames = {
        name: np.array([int(row["frame"]) for row in results[name]["candidate_frames"]
                        if row["worst_axis_separation_m"] > 5], dtype=int)
        for name in (primary, secondary)
    }
    if all(len(frame_ids) for frame_ids in frames.values()):
        pairwise = np.minimum.reduce([
            footprint_gaps(*(arrays[name][axis][frames[name]]
                             for name in (primary, secondary) for axis in (0, 1)))
            for arrays in projections
        ])
        gaps_a, gaps_b = (combined_gaps[name][frames[name]] for name in (primary, secondary))
        scores = np.minimum(pairwise, np.minimum(gaps_a[:, None], gaps_b[None]))
        pick = np.unravel_index(scores.argmax(), scores.shape)
        if scores[pick] > 0:
            report["windows_for_confirmation"] = {
                "selection": "Maximize the smallest prior-window or between-window separating gap.",
                "between_window_gap_m": round(float(pairwise[pick]), 3),
                "windows": [
                    {"sequence": f"Town10_{name}", "frame": f"{frames[name][i]:06d}", "split": "test",
                     "minimum_prior_footprint_gap_m": round(float(combined_gaps[name][frames[name][i]]), 3)}
                    for name, i in zip((primary, secondary), pick, strict=True)
                ],
            }
    if figure:
        save_figure(figure, projections[0], report, additional)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("data/carlasc-cartesian-index"))
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="Write the two selected windows for SSD inference")
    parser.add_argument("--figure", type=Path, help="Plot the routes and footprints in the primary map frame")
    parser.add_argument("--additional", type=Path, help="Also label windows from this later manifest in the figure")
    args = parser.parse_args()
    registration = json.loads(args.registration.read_text(encoding="utf-8"))
    additional = json.loads(args.additional.read_text(encoding="utf-8"))["windows"] if args.additional else ()
    result = screen(args.index, registration, figure=args.figure, additional=additional)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.manifest:
        selected = result.get("windows_for_confirmation")
        if not selected:
            parser.error("No mutually separated medium and light windows.")
        manifest = {
            "scope": "Town10 confirmation: two windows screened across three registration hypotheses.",
            "model_seed": 42,
            "thinning_seed": 0,
            **selected,
        }
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Render aligned road masks for visual verification of paired samples."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from road_repair_geometry import SEAM


def draw_pairs(data, records, indices, path, predicted=None):
    titles = ["Complete road", "Damaged road", "Editable area over target"]
    if predicted is not None:
        titles.append("U-Net output vs. target")
    fig, axes = plt.subplots(len(indices), len(titles), figsize=(3.5 * len(titles), 1.8 * len(indices)),
                             squeeze=False, layout="constrained")
    for axes_row, idx in zip(axes, indices):
        road, damaged, edit, building = (data[k][idx] for k in ("complete", "damaged", "edit", "building"))
        layers = [road, damaged, road]
        if predicted is not None:
            layers.append(predicted[idx])
        for col, (ax, mask) in enumerate(zip(axes_row, layers)):
            rgb = np.full((*road.shape, 3), (28, 36, 47), dtype=np.uint8)
            rgb[building] = (79, 86, 99)
            rgb[mask] = (239, 239, 230)
            if col == 2:
                rgb[edit] = (rgb[edit] // 2) + np.array([1, 94, 103], dtype=np.uint8)
                rgb[road & ~damaged] = (244, 171, 65)
                rgb[damaged & ~road] = (235, 84, 99)
            if col == 3:
                rgb[road & ~mask] = (244, 171, 65)
                rgb[mask & ~road] = (235, 84, 99)
                rgb[mask & road & ~damaged] = (67, 193, 161)
            ax.imshow(rgb, interpolation="nearest")
            ax.axhline(SEAM - .5, color="white", alpha=.55, ls="--", lw=.6)
            ax.set_xticks([])
            ax.set_yticks([])
        record = records[idx]
        axes_row[0].set_ylabel(f"{record['kind']}\n#{record['frame'].rsplit('/', 1)[-1]}", fontsize=9)
    for ax, title in zip(axes[0], titles):
        ax.set_title(title)
    fig.supxlabel("Gray building footprint   ·   Orange missed road   ·   Red extra road   ·   Teal edit or recovery")
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    args = parser.parse_args()
    records = json.loads((args.pairs / "manifest.json").read_text())["splits"]["train"]
    with np.load(args.pairs / "train.npz") as data:
        kinds = list(dict.fromkeys(row["kind"] for row in records))
        indices = [next(i for i, row in enumerate(records) if row["kind"] == k) for k in kinds]
        draw_pairs(data, records, indices, args.pairs / "preflight.png")

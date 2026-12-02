"""Run a raster-space height correction on the first +X PrITTI seam."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def surface(layers):
    finite = np.isfinite(layers)
    heights = np.where(finite, layers, np.inf)
    return np.where(finite.any(axis=0), heights.min(axis=0), np.nan), heights.argmin(axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with np.load(args.archive) as archive:
        old = archive["initial"][:, ::-1]
        new = archive["expanded"][:, ::-1]
    _, rows, cols = old.shape
    dx = 64 / rows
    seam = rows // 2
    band = round(2 / dx)
    old_z, old_class = surface(old)
    new_z, new_class = surface(new)
    valid_pair = np.isfinite(old_z[-1]) & np.isfinite(new_z[seam])
    paired = valid_pair & (old_class[-1] == new_class[seam])
    if not paired.any():
        raise SystemExit("No valid same-class cells along the seam")

    repaired = new.copy()
    for col in np.flatnonzero(paired):
        kind = new_class[seam, col]
        length = 0
        for row in range(seam, seam + band):
            if not np.isfinite(new_z[row, col]) or new_class[row, col] != kind:
                break
            length += 1
        # Apply a common offset to valid layers so the composite class is preserved.
        correction = old_z[-1, col] - new_z[seam, col]
        transition = np.linspace(1, 0, length + 1)[:-1]
        repaired[:, seam:seam + length, col] += correction * transition

    repaired_z, repaired_class = surface(repaired)
    assert np.array_equal(np.isfinite(repaired), np.isfinite(new))
    assert np.array_equal(repaired_class, new_class)
    assert np.array_equal(repaired[:, :seam], new[:, :seam], equal_nan=True)
    assert np.array_equal(repaired[:, seam + band:], new[:, seam + band:], equal_nan=True)
    before = new_z[seam] - old_z[-1]
    after = repaired_z[seam] - old_z[-1]
    out = args.archive.parent / "height-repair"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "repaired_rasters.npz", initial=old[:, ::-1], expanded=repaired[:, ::-1])

    names = ("ground", "terrain", "sidewalk", "parking", "road")
    with (out / "metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "paired_columns", "seam_p95_before_m", "seam_p95_after_m",
                         "new_side_step_p95_before_m", "new_side_step_p95_after_m"])
        for kind, name in enumerate(names):
            columns = paired & (old_class[-1] == kind)
            if not columns.any():
                continue
            strip = slice(seam, seam + band + 1)
            strip_valid = np.isfinite(new_z[strip])
            strip_class = new_class[strip]
            edges = (strip_valid[:-1] & strip_valid[1:] &
                     (strip_class[:-1] == kind) & (strip_class[1:] == kind)) & columns
            slopes = [np.percentile(np.abs(np.diff(z[strip], axis=0)[edges]), 95)
                      if edges.any() else "" for z in (new_z, repaired_z)]
            writer.writerow([name, columns.sum(), np.percentile(np.abs(before[columns]), 95),
                             np.percentile(np.abs(after[columns]), 95), *slopes])

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), constrained_layout=True)
    y = -32 + (np.arange(cols) + 0.5) * 64 / cols
    patches = [np.vstack([old_z[-band:], z[seam:seam + band]]) for z in (new_z, repaired_z)]
    low, high = np.nanpercentile(patches, [2, 98])
    for ax, patch, title in zip(axes, patches, ["Before height correction", "After height correction"]):
        image = ax.imshow(patch, extent=[-32, 32, 62, 66], origin="lower", aspect="auto",
                          cmap="viridis", vmin=low, vmax=high, interpolation="nearest")
        ax.axhline(64, color="red", linewidth=0.8)
        ax.set(title=title, ylabel="X (m)")
    fig.colorbar(image, ax=axes[:2], label="Ground height (m)")
    axes[2].plot(y, np.where(paired, before, np.nan), label="Before")
    axes[2].plot(y, np.where(paired, after, np.nan), label="After")
    axes[2].set(xlabel="Y along seam (m)", ylabel="Signed height difference (m)")
    axes[2].legend()
    fig.savefig(out / "height_repair_review.png", dpi=150)
    print(out)


if __name__ == "__main__":
    main()

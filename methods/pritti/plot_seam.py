"""Compare the first +X PrITTI seam in the original raster coordinates."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np


def composite(layers):
    finite = np.isfinite(layers)
    heights = np.where(finite, layers, np.inf)
    valid = finite.any(axis=0)
    return np.where(valid, heights.min(axis=0), np.nan), np.where(
        valid, heights.argmin(axis=0) + 1, 0
    )


source = Path(sys.argv[1])
with np.load(source) as data:
    old = data["initial"][:, ::-1]
    new = data["expanded"][:, ::-1]

if not np.isfinite(old).any() or not np.isfinite(new).any():
    raise SystemExit("The diagnostic archive contains an empty raster. Regenerate it before interpreting the seam.")

_, rows, cols = old.shape
dx = 64 / rows
middle = rows // 2
band = round(2 / dx)
old_height, old_label = composite(old)
new_height, new_label = composite(new)
left = old_label[-band:]
right = new_label[middle : middle + band]
before = np.vstack([left, np.zeros_like(right)])
after = np.vstack([left, right])
palette = ListedColormap(["#ffffff", "#aaaaaa", "#72a45f", "#da69a7", "#efc29e", "#795694"])
z_old = old_height[-1]
z_new = new_height[middle]
same_class = (old_label[-1] == new_label[middle]) & (old_label[-1] != 0)
delta = np.where(same_class, z_new - z_old, np.nan)
y = -32 + (np.arange(cols) + 0.5) * 64 / cols

fig, axes = plt.subplots(3, 1, figsize=(12, 7), constrained_layout=True)
for ax, labels, title in zip(axes[:2], [before, after], ["Initial street block", "Assembled extension"]):
    im = ax.imshow(labels, origin="lower", extent=[-32, 32, 62, 66], aspect="auto",
                   cmap=palette, vmin=-0.5, vmax=5.5, interpolation="nearest")
    ax.axhline(64, color="red", linewidth=0.8)
    ax.set_title(title)
    ax.set_ylabel("X (m)")
bar = fig.colorbar(im, ax=axes[:2], ticks=range(6))
bar.ax.set_yticklabels(["Invalid / outside", "Ground", "Terrain", "Sidewalk", "Parking", "Road"])
axes[2].plot(y, delta)
axes[2].axhline(0, color="gray", linewidth=0.8)
axes[2].set(xlim=(-32, 32), xlabel="Y along seam (m)", ylabel="Height change (m)",
            title="New minus old · valid cells of the same class")
fig.savefig(source.with_name("seam_review.png"), dpi=150)

valid_old, valid_new = np.isfinite(z_old), np.isfinite(z_new)
table = np.column_stack([y, old_label[-1], new_label[middle], valid_old, valid_new, z_old, z_new, delta])
np.savetxt(source.with_name("seam_profile.csv"), table, delimiter=",", comments="",
           header="y_m,old_class,new_class,old_valid,new_valid,old_z_m,new_z_m,same_class_delta_m")
print(f"old valid / new valid / both valid: {valid_old.sum()} / {valid_new.sum()} / {(valid_old & valid_new).sum()} of {cols}")
if same_class.any():
    print(f"Same-class absolute height change p95: {np.nanpercentile(np.abs(delta), 95):.3f} m")

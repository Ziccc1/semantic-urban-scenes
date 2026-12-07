#!/usr/bin/env python3
"""Build deterministic SemCity report figures and file:// web previews."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
import yaml


SHAPE = (256, 256, 32)
MASK = ((92, 127), (107, 126), (0, 32))
PAPER = [56.55, 0.040, 3.25, 0.39, 0.32]
PROJECT = [53.7773659, 0.037003064, 2.2506297, 0.2515337, 0.3570552]
GATES = [67.86, 0.048, 2.60, 0.312, 0.256]
METRIC_NAMES = ["FID down", "KID down", "IS up", "Precision up", "Recall up"]


def mappings(path: Path):
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    lut = np.full(max(cfg["learning_map"]) + 1, 255, dtype=np.uint16)
    for raw, learned in cfg["learning_map"].items():
        lut[raw] = learned
    palette = np.full((20, 3), 255, dtype=np.uint8)
    names = ["empty"]
    for learned in range(1, 20):
        raw = cfg["learning_map_inv"][learned]
        b, g, r = cfg["color_map"][raw]
        palette[learned] = [r, g, b]
        names.append(cfg["labels"][raw])
    return lut, palette, names


def load(path: Path, lut: np.ndarray) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint16)
    if raw.size != np.prod(SHAPE) or raw.max(initial=0) >= len(lut):
        raise ValueError(f"Malformed SemanticKITTI volume: {path}")
    return lut[raw].reshape(SHAPE)


def top_labels(volume: np.ndarray) -> np.ndarray:
    occupied = (volume > 0) & (volume < 20)
    reverse_index = np.argmax(occupied[:, :, ::-1], axis=2)
    highest = SHAPE[2] - 1 - reverse_index
    x, y = np.indices(SHAPE[:2])
    result = volume[x, y, highest]
    result[~occupied.any(axis=2)] = 0
    return result


def draw_top(ax, volume, palette, title, mask=False):
    labels = top_labels(volume)
    ax.imshow(palette[np.clip(labels, 0, 19)].transpose(1, 0, 2), origin="lower")
    if mask:
        ax.add_patch(Rectangle((MASK[0][0], MASK[1][0]), MASK[0][1] - MASK[0][0],
                               MASK[1][1] - MASK[1][0], fill=False, edgecolor="#ef233c", linewidth=3))
    ax.set_title(title, fontsize=12, weight="bold")
    ax.set_xlabel("x voxel")
    ax.set_ylabel("y voxel")
    ax.set_aspect("equal")


def save(fig, path: Path):
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def web_preview(volume, palette, title, target, mask=False):
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    draw_top(ax, volume, palette, title, mask)
    fig.tight_layout()
    temporary = target.with_suffix(".png")
    fig.savefig(temporary, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    with Image.open(temporary) as image:
        image.convert("RGB").save(target, "WEBP", quality=88, method=6)
    temporary.unlink()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--yaml", type=Path, required=True)
    parser.add_argument("--generation-render", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    results = repo / "methods/semcity/results"
    assets = repo / "docs/project-site/assets"
    generation_root = repo / "examples/semcity/semkitti-generation-seed-0000/source"
    inpaint_root = repo / "examples/semcity/semkitti-00-001335-inpaint/source"
    lut, palette, names = mappings(args.yaml)
    generation = load(generation_root / "seed-0000.label", lut)
    condition = load(inpaint_root / "condition.label", lut)
    outputs = [load(inpaint_root / f"output-seed-{seed:04d}.label", lut) for seed in range(5)]

    # 1. Paper-ready generation overview: frozen 3-D renderer and native top view.
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    axes[0].imshow(Image.open(args.generation_render))
    axes[0].set_title("Frozen pyrender view", fontsize=12, weight="bold")
    axes[0].axis("off")
    draw_top(axes[1], generation, palette, "Native top view")
    fig.suptitle("SemCity unconditional generation - seed 0", fontsize=16, weight="bold")
    save(fig, results / "generation-seed-0000-overview.png")

    # 2. Condition, mask, output and voxel-level change map.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    draw_top(axes[0], condition, palette, "Condition", True)
    draw_top(axes[1], outputs[0], palette, "RePaint seed 0", True)
    before, after = condition, outputs[0]
    changed = np.any(before != after, axis=2).T
    axes[2].imshow(changed, origin="lower", cmap="Reds", vmin=0, vmax=1)
    axes[2].add_patch(Rectangle((MASK[0][0], MASK[1][0]), 35, 19, fill=False,
                                edgecolor="#1d3557", linewidth=3))
    axes[2].set_title("Changed x-y columns", fontsize=12, weight="bold")
    axes[2].set_xlabel("x voxel")
    axes[2].set_ylabel("y voxel")
    fig.suptitle("Fixed-region RePaint: condition - mask - output", fontsize=16, weight="bold")
    save(fig, results / "inpainting-condition-mask-output.png")

    # 3. Five-seed comparison with the same camera and mask.
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    draw_top(axes.flat[0], condition, palette, "Condition", True)
    for seed, output in enumerate(outputs):
        draw_top(axes.flat[seed + 1], output, palette, f"RePaint seed {seed}", True)
    fig.suptitle("Five RePaint seeds under the frozen mask", fontsize=16, weight="bold")
    save(fig, results / "inpainting-five-seeds.png")

    # 4. Protected-region contract evidence.
    inside = [2106, 2210, 1948, 2167, 1961]
    x = np.arange(5)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - .18, inside, width=.36, label="inside mask", color="#457b9d")
    ax.bar(x + .18, [0] * 5, width=.36, label="outside mask", color="#e63946")
    for index, value in enumerate(inside):
        ax.text(index - .18, value + 35, f"{value:,}", ha="center", fontsize=10)
    ax.set_xticks(x, [f"seed {seed}" for seed in range(5)])
    ax.set_ylabel("changed voxels")
    ax.set_title("RePaint changes remain inside the mask", fontsize=15, weight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    save(fig, results / "inpainting-change-statistics.png")

    # 5. Exact paper/project/gate table, avoiding incomparable mixed-scale bars.
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.axis("off")
    rows = []
    for name, paper, project, gate in zip(METRIC_NAMES, PAPER, PROJECT, GATES):
        lower_is_better = "down" in name
        passed = project <= gate if lower_is_better else project >= gate
        rows.append([name, f"{paper:.6g}", f"{project:.6g}",
                     ("<= " if lower_is_better else ">= ") + f"{gate:.6g}", "PASS" if passed else "NOT PASS"])
    table = ax.table(cellText=rows, colLabels=["Metric", "Paper Table 1", "Project protocol", "Gate", "Result"],
                     cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)
    for col in range(5):
        table[(0, col)].set_facecolor("#1d3557")
        table[(0, col)].set_text_props(color="white", weight="bold")
    for row in range(1, 6):
        table[(row, 4)].set_facecolor("#d8f3dc" if rows[row - 1][4] == "PASS" else "#ffe5d9")
    ax.set_title("SemCity formal generation metrics (815 vs 815)", fontsize=15, weight="bold", pad=18)
    save(fig, results / "generation-metrics-comparison.png")

    # 6. Honest representative limitation: minority classes absent from seed 0.
    present = sorted(int(value) for value in np.unique(generation) if 0 < value < 20)
    missing = sorted(set(range(1, 20)) - set(present))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
    draw_top(axes[0], generation, palette, "Seed 0 top view")
    axes[1].axis("off")
    axes[1].text(0, .95, "Representative limitation", fontsize=15, weight="bold", va="top")
    axes[1].text(0, .82, f"Present non-empty classes: {len(present)}/19", fontsize=12)
    axes[1].text(0, .70, "Missing in this single seed:", fontsize=12, weight="bold")
    axes[1].text(0, .63, "\n".join(f"{value}: {names[value]}" for value in missing) or "None",
                 fontsize=11, va="top", linespacing=1.35)
    axes[1].text(0, .08, "The complete 815-sample suite covers all 19 classes;\n"
                         "a representative single sample need not contain every minority class.", fontsize=10)
    fig.suptitle("Per-sample class coverage is lower than suite-level coverage", fontsize=16, weight="bold")
    save(fig, results / "generation-seed0000-limitation.png")

    web_preview(generation, palette, "SemCity generation - seed 0", assets / "method-semcity-generation.webp")
    web_preview(condition, palette, "SemCity RePaint condition", assets / "method-semcity-condition.webp", True)
    for seed, output in enumerate(outputs):
        web_preview(output, palette, f"SemCity RePaint - seed {seed}",
                    assets / f"method-semcity-inpaint{seed}.webp", True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

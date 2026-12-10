#!/usr/bin/env python3
"""Build the frozen SC-2/SC-3/SC-4 report figures from machine-readable results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def mean(summary, group, metric):
    value = summary[group]["metrics"][metric]
    return value["mean"] if isinstance(value, dict) else value


def grouped_bars(path: Path, base: dict) -> None:
    groups = [f"{scene}/{role}" for scene in ("road", "building", "mixed")
              for role in ("boundary", "control")]
    x = np.arange(len(groups)); width = .36
    occ = [mean(base, group, "occupancy_iou_inside") for group in groups]
    sem = [mean(base, group, "semantic_miou_inside") for group in groups]
    fig, ax = plt.subplots(figsize=(11, 5.4))
    ax.bar(x - width / 2, occ, width, label="Occupancy IoU", color="#2364aa")
    ax.bar(x + width / 2, sem, width, label="Semantic mIoU", color="#f28e2b")
    ax.set_xticks(x, [g.replace("/", "\n") for g in groups]); ax.set_ylim(0, 1)
    ax.set_ylabel("Score inside edit mask"); ax.set_title("SC-2: frozen multi-scene local editing")
    ax.grid(axis="y", alpha=.25); ax.legend(frameon=False, ncol=2)
    fig.tight_layout(); fig.savefig(path, dpi=220); plt.close(fig)


def correction_delta(path: Path, base: dict, corrected: dict) -> None:
    groups = [f"{scene}/{role}" for scene in ("road", "building", "mixed")
              for role in ("boundary", "control")]
    metrics = [("occupancy_iou_inside", "Occupancy IoU"),
               ("semantic_miou_inside", "Semantic mIoU")]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.2), sharex=True)
    for ax, (metric, label) in zip(axes, metrics):
        values = [mean(corrected, g, metric) - mean(base, g, metric) for g in groups]
        colors = ["#2a9d8f" if value >= 0 else "#d1495b" for value in values]
        ax.bar(np.arange(len(groups)), values, color=colors)
        ax.axhline(0, color="#222", linewidth=.8); ax.set_ylabel(f"Delta {label}")
        ax.grid(axis="y", alpha=.25)
        for index, value in enumerate(values):
            ax.text(index, value + (.004 if value >= 0 else -.004), f"{value:+.3f}",
                    ha="center", va="bottom" if value >= 0 else "top", fontsize=8)
    axes[0].set_title("SC-3: boundary correction minus original (negative result overall)")
    axes[-1].set_xticks(np.arange(len(groups)), [g.replace("/", "\n") for g in groups])
    fig.tight_layout(); fig.savefig(path, dpi=220); plt.close(fig)


def sequential(path: Path, summary: dict) -> None:
    groups = ["disjoint", "overlap"]; x = np.arange(2); width = .34
    direct = [summary[g]["metrics"]["direct_semantic_miou_in_b"] for g in groups]
    seq = [summary[g]["metrics"]["sequential_semantic_miou_in_b"] for g in groups]
    change = [summary[g]["metrics"]["direct_vs_sequential_change_rate_in_b"] for g in groups]
    overwrite = [summary[g]["metrics"]["overlap_first_edit_overwrite_rate"] or 0 for g in groups]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8))
    axes[0].bar(x - width / 2, direct, width, label="Direct B", color="#2364aa")
    axes[0].bar(x + width / 2, seq, width, label="A then B", color="#f28e2b")
    axes[0].set_xticks(x, groups); axes[0].set_ylim(0, .65); axes[0].set_ylabel("Semantic mIoU in B")
    axes[0].legend(frameon=False); axes[0].grid(axis="y", alpha=.25)
    axes[1].bar(x - width / 2, change, width, label="Direct vs sequential in B", color="#7b2cbf")
    axes[1].bar(x + width / 2, overwrite, width, label="First edit overwritten in overlap", color="#d1495b")
    axes[1].set_xticks(x, groups); axes[1].set_ylabel("Changed-learning-label rate")
    axes[1].legend(frameon=False, fontsize=8); axes[1].grid(axis="y", alpha=.25)
    fig.suptitle("SC-4: sequential editing and order effects")
    fig.tight_layout(); fig.savefig(path, dpi=220); plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "local-editing")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    base = read(args.results / "sc2-block-bootstrap-summary.json")
    corrected = read(args.results / "sc3-block-bootstrap-summary.json")
    sc4 = read(args.results / "sc4-summary.json")
    grouped_bars(args.output / "local-editing-sc2-strata.png", base)
    correction_delta(args.output / "local-editing-sc3-correction-delta.png", base, corrected)
    sequential(args.output / "local-editing-sc4-sequential.png", sc4)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

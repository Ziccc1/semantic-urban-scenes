#!/usr/bin/env python3
"""Freeze selected-AE TensorBoard metrics and checkpoint provenance as JSON."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from common import sha256, write_json


def scalar_at_epoch(events: EventAccumulator, tag: str, epoch: int) -> float:
    matches = [event.value for event in events.Scalars(tag) if event.step == epoch]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {tag!r} value at epoch {epoch}, found {len(matches)}")
    return float(matches[0])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    match = re.fullmatch(r"(\d+)_miou=([0-9.]+)", args.checkpoint.stem)
    if not match:
        raise RuntimeError("Selected checkpoint must use the upstream <epoch>_miou=<value>.pt name")
    epoch = int(match.group(1))
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    if checkpoint.get("epoch") != epoch or "model" not in checkpoint:
        raise RuntimeError("Checkpoint epoch/model payload does not match its filename")

    events = EventAccumulator(str(args.events))
    events.Reload()
    prefix = "Val_ClassPerformance_epochwise/"
    class_tags = sorted(tag for tag in events.Tags().get("scalars", []) if tag.startswith(prefix))
    if len(class_tags) != 19:
        raise RuntimeError(f"Expected 19 SemanticKITTI foreground class metrics, found {len(class_tags)}")
    class_iou = {tag[len(prefix):]: scalar_at_epoch(events, tag, epoch) for tag in class_tags}
    miou = scalar_at_epoch(events, "Val_Performance_epochwise/mIoU", epoch)
    if miou < 80.0:
        raise RuntimeError(f"Selected AE fails the 80% validation mIoU gate: {miou}")
    if min(class_iou.values()) <= 0.0:
        raise RuntimeError("At least one foreground class collapsed to zero IoU")

    write_json(args.output, {
        "schema_version": 1,
        "selected_checkpoint": str(args.checkpoint.resolve()),
        "selected_checkpoint_sha256": sha256(args.checkpoint),
        "epoch": epoch,
        "validation_iou": scalar_at_epoch(events, "Val_Performance_epochwise/IoU", epoch),
        "validation_miou_percent": miou,
        "validation_losses": {
            "cross_entropy": scalar_at_epoch(events, "Val_Loss_epochwise/loss_ce", epoch),
            "lovasz": scalar_at_epoch(events, "Val_Loss_epochwise/loss_lovasz", epoch),
        },
        "class_iou": class_iou,
        "minimum_foreground_class_iou": min(class_iou.values()),
        "quality_gates": {
            "validation_miou_at_least_80_percent": True,
            "no_zero_iou_foreground_class": True,
            "actual_metrics_recorded": True,
        },
        "selection_note": "The paper does not report an AE epoch count; select the first actual validation checkpoint meeting the frozen >=80% mIoU gate.",
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

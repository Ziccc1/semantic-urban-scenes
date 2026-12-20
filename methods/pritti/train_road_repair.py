"""Train a compact masked road U-Net and evaluate the held-out paired split."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import label
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from road_repair_geometry import SEAM, input_channels
from road_repair_model import RoadUNet, rule_repair


def read_pairs(root, split):
    with np.load(root / f"{split}.npz") as source:
        return dict(source)


def tensors(data):
    inputs = input_channels(data["damaged"], data["edit"], data["visible_m"],
                            data["nearest_road_m"], data["building"]).transpose(1, 0, 2, 3)
    return TensorDataset(torch.from_numpy(inputs), torch.from_numpy(data["complete"]))


def apply_prediction(logits, data, threshold):
    predicted = logits >= np.log(threshold / (1 - threshold))
    return np.where(data["edit"], predicted & (~data["building"] | data["damaged"]), data["damaged"])


def masked_loss(logits, truth, edit):
    target = truth.float()
    masked_bce = F.binary_cross_entropy_with_logits(logits[edit], target[edit])
    prediction = logits.sigmoid() * edit
    target = target * edit
    intersection = (prediction * target).sum()
    dice = (2 * intersection + 1) / (prediction.sum() + target.sum() + 1)
    return masked_bce + 1 - dice


def soft_skeleton(mask, iterations):
    def erode(image):
        vertical = -F.max_pool2d(-image, (3, 1), stride=1, padding=(1, 0))
        horizontal = -F.max_pool2d(-image, (1, 3), stride=1, padding=(0, 1))
        return torch.minimum(vertical, horizontal)

    def residual(image):
        opened = F.max_pool2d(erode(image), 3, stride=1, padding=1)
        return (image - opened).relu()

    skeleton = residual(mask)
    for _ in range(iterations):
        mask = erode(mask)
        skeleton = skeleton + (residual(mask) * (1 - skeleton)).relu()
    return skeleton


def masked_soft_cldice(logits, truth, edit, observed, iterations):
    prediction = torch.where(edit, logits.sigmoid(), observed)[:, None]
    target = truth.float()[:, None]
    # Skeletonize with both sides of the seam intact, then score only edited cells.
    # Cutting at the mask before thinning would introduce artificial endpoints.
    edit = edit[:, None]
    prediction_skeleton = soft_skeleton(prediction, iterations) * edit
    target_skeleton = soft_skeleton(target, iterations) * edit
    dims = (1, 2, 3)
    precision = ((prediction_skeleton * target).sum(dims) + 1) / (prediction_skeleton.sum(dims) + 1)
    sensitivity = ((target_skeleton * prediction).sum(dims) + 1) / (target_skeleton.sum(dims) + 1)
    return (1 - 2 * precision * sensitivity / (precision + sensitivity)).mean()


@torch.inference_mode()
def predict(model, dataset, batch, device):
    return np.concatenate([model(x.to(device)).cpu().numpy()
                           for x, _ in DataLoader(dataset, batch_size=batch)])


def error_merges(predicted, complete, edit):
    target_labels, _ = label(complete)
    output_labels, _ = label(predicted)
    sizes = np.bincount(target_labels.ravel())
    affected = np.unique(output_labels[predicted & ~complete])
    count = 0
    for component in affected:
        ids = np.unique(target_labels[(output_labels == component) & ~edit])
        count += int(np.count_nonzero((ids > 0) & (sizes[ids] >= 4)) > 1)
    return count


def reconnectable_components(predicted, complete, damaged, edit):
    rows, cols = np.where(edit)
    endpoints = np.ix_([rows.min() - 1, SEAM], np.arange(cols.min(), cols.max() + 1))
    truth_ends = label(complete)[0][endpoints]
    damaged_ends = label(damaged)[0][endpoints]
    result_ends = label(predicted)[0][endpoints]

    def joined(components, anchors):
        shared = np.intersect1d(components[0, anchors[0]], components[1, anchors[1]])
        return np.any(shared > 0)

    eligible = recovered = 0
    for component in np.intersect1d(truth_ends[0], truth_ends[1]):
        if component == 0:
            continue
        anchors = truth_ends == component
        if not joined(damaged_ends, anchors):
            eligible += 1
            recovered += int(joined(result_ends, anchors))
    return eligible, recovered


def metrics(predicted, data, kinds):
    truth, damaged, edit = (data[key] for key in ("complete", "damaged", "edit"))
    fixed = truth & ~damaged
    false_add = predicted & ~truth & ~damaged
    added = predicted & ~damaged
    cross = lambda mask: mask[:, SEAM - 1] & mask[:, SEAM]
    target_cross, output_cross = cross(truth), cross(predicted)
    selected_cols = edit[:, SEAM - 1]

    def iou(first, second, region=True):
        union = np.count_nonzero((first | second) & region)
        return float(np.count_nonzero(first & second & region) / union) if union else None

    errors = [error_merges(row, target, mask) for row, target, mask in zip(predicted, truth, edit)]
    links = [reconnectable_components(row, target, initial, mask)
             for row, target, initial, mask in zip(predicted, truth, damaged, edit)]
    link_total, link_restored = map(sum, zip(*links))
    return {
        "samples": len(predicted), "full_iou": iou(predicted, truth), "edit_iou": iou(predicted, truth, edit),
        "seam_crossing_iou": iou(output_cross, target_cross, selected_cols),
        "missing_truth_cells": int(fixed.sum()), "restored_cells": int((fixed & predicted).sum()),
        "reconnectable_components": link_total, "reconnected_components": link_restored,
        "false_added_cells": int(false_add.sum()), "false_merges": sum(errors),
        "negative_samples_with_additions": int(added[kinds >= 3].any(axis=(1, 2)).sum()),
        "protected_changes": int(((predicted != damaged) & ~edit).sum()),
        "new_building_overlap": int((added & data["building"]).sum()),
    }


def train(args):
    from export_road_repair_pairs import KINDS
    from road_repair_review import draw_pairs

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.pairs / "manifest.json").read_text(encoding="utf-8"))
    records = manifest["splits"]
    sequence_sets = [{r["frame"].split("/")[0] for r in records[part]} for part in ("train", "val", "test")]
    if any(sequence_sets[i] & sequence_sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Sequence leakage across pair splits")
    training = tensors(read_pairs(args.pairs, "train"))
    validation = read_pairs(args.pairs, "val")
    val_tensors = tensors(validation)
    model = RoadUNet(args.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loader = DataLoader(training, batch_size=args.batch, shuffle=True)
    best, elapsed, history = -1, time.perf_counter(), []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    checkpoint_path = args.output / "road_unet.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for inputs, truth in loader:
            inputs, truth = inputs.to(device), truth.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            edit = inputs[:, 1].bool()
            loss = masked_loss(logits, truth, edit)
            if args.cldice_weight:
                loss = loss + args.cldice_weight * masked_soft_cldice(
                    logits, truth, edit, inputs[:, 0], args.cldice_iterations,
                )
            loss.backward()
            optimizer.step()
            total += loss.item() * len(inputs)
        val_logits = predict(model.eval(), val_tensors, args.batch, device)
        target = validation["complete"] & validation["edit"]
        scores = {}
        for threshold in (.40, .50, .60, .70, .80):
            prediction = apply_prediction(val_logits, validation, threshold) & validation["edit"]
            scores[threshold] = float((prediction & target).sum() / (prediction | target).sum())
        threshold = max(scores, key=scores.get)
        history.append({"epoch": epoch, "loss": total / len(training), "val_edit_iou": scores[threshold],
                        "threshold": threshold, "seconds": time.perf_counter() - elapsed})
        print(json.dumps(history[-1]), flush=True)
        if scores[threshold] > best:
            best = scores[threshold]
            torch.save({"weights": model.state_dict(), "width": args.width, "threshold": threshold,
                        "epoch": epoch}, checkpoint_path)
    training_seconds = time.perf_counter() - elapsed
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["weights"])
    test = read_pairs(args.pairs, "test")
    kinds = np.array([KINDS.index(row["kind"]) for row in records["test"]])
    logits = predict(model.eval(), tensors(test), args.batch, device)
    predictions = {
        "none": test["damaged"],
        "rule": np.stack([rule_repair(*case) for case in zip(test["damaged"], test["edit"], test["building"])]),
        "unet": apply_prediction(logits, test, checkpoint["threshold"]),
    }
    report = {
        "config": {"width": args.width, "batch": args.batch, "epochs": args.epochs, "seed": args.seed,
                   "learning_rate": args.lr, "loss": "masked BCE + Dice", "device": str(device),
                   "cldice_weight": args.cldice_weight, "cldice_iterations": args.cldice_iterations},
        "parameter_count": sum(p.numel() for p in model.parameters()), "training_seconds": training_seconds,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "peak_cuda_allocated_bytes": peak, "selected_epoch": checkpoint["epoch"],
        "selected_threshold": checkpoint["threshold"], "history": history,
        "split_sizes": {key: dict(Counter(row["kind"] for row in items)) for key, items in records.items()},
        "results": {name: metrics(value, test, kinds) for name, value in predictions.items()},
        "by_kind": {kind: {name: metrics(value[kinds == i], {k: v[kinds == i] for k, v in test.items()},
                                             kinds[kinds == i]) for name, value in predictions.items()}
                    for i, kind in enumerate(KINDS)},
    }
    (args.output / "synthetic_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(args.output / "test_predictions.npz", **predictions)
    recovered = ((predictions["unet"] & test["complete"]) & ~test["damaged"]).sum(axis=(1, 2))
    altered = (predictions["unet"] ^ test["complete"]).sum(axis=(1, 2))
    order = np.flatnonzero(kinds < 3)
    success = int(order[np.argmax(recovered[order] - altered[order])])
    failure = int(order[np.argmax(altered[order])])
    draw_pairs(test, records["test"], [success, failure], args.output / "synthetic_cases.png",
               predictions["unet"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--width", type=int, default=12)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--seed", type=int, default=51)
    parser.add_argument("--cldice-weight", type=float, default=0.0)
    parser.add_argument("--cldice-iterations", type=int, default=24)
    args = parser.parse_args()
    if args.cldice_weight < 0 or args.cldice_iterations < 1:
        parser.error("clDice weight must be nonnegative and iterations must be positive")
    train(args)

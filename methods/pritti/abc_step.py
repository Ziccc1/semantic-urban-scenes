"""Shared seam check and sampling policies for the +X PrITTI experiment."""
import time

import numpy as np
import torch

MIN_MISSING_RUN_COLUMNS = 4


def road(raster):
    return np.asarray(raster.road.data)


def check(previous, candidate):
    return check_roads(road(previous), road(candidate))


def check_roads(previous, candidate):
    old, new = previous[0], candidate[127]
    old_valid, new_valid = np.isfinite(old), np.isfinite(new)
    missing = old_valid & ~new_valid
    indices = np.flatnonzero(missing)
    missing_runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    runs = [run for run in missing_runs if len(run) >= MIN_MISSING_RUN_COLUMNS]
    both = old_valid & new_valid
    metrics = {
        "crossing_columns": int(both.sum()),
        "missing_columns": int(missing.sum()),
        "longest_missing_run_m": max(len(run) for run in missing_runs) * 0.25,
        "road_height_p95_m": float(np.percentile(np.abs(new[both] - old[both]), 95)) if both.any() else None,
    }
    return metrics, runs


def run_step(pipeline, condition, keep, labels, config, cfg, previous, strategy, seed, save_candidate=None):
    def sample(latent, mask, chosen_seed):
        generator = torch.Generator(device=latent.device).manual_seed(chosen_seed)
        return pipeline.inpaint(
            gt_latents=latent, gt_masks=mask, gt_labels=labels, scheduler_config=config,
            num_inference_timesteps=cfg.num_inference_timesteps,
            guidance_scale=cfg.guidance_scale, generator=generator,
        )

    def decode(result):
        return result[1][0].torch_to_numpy(apply_sigmoid=True).denormalize(denormalize_minmax=True)

    torch.cuda.synchronize()
    start = time.perf_counter()
    first = sample(condition, keep, seed)
    initial = decode(first)
    before, runs = check(previous, initial)
    result = first
    calls = 1
    adopted = False
    kept_delta = None
    repair_mask = None
    candidates = []
    if save_candidate:
        save_candidate("first", first, initial, None)
    lightweight = None
    checked_raster = None
    if runs and strategy == "F":
        from road_repair_inference import repair_raster
        checked_raster, lightweight = repair_raster(previous, initial, first[2][0], pipeline.decoder.config)
    if runs and strategy in ("D", "E", "F") and checked_raster is None:
        from candidate_selection import evaluate_candidates
        result, candidates, repair_mask = evaluate_candidates(
            first, initial, before, runs, keep, seed, strategy,
            pipeline.decoder.config, sample, decode, previous, check, save_candidate,
        )
        calls += len(candidates)
        adopted = result is not first
    if runs and strategy in ("B", "C"):
        latent, mask = condition, keep
        if strategy == "C":
            latent = first[0][0].unsqueeze(0)
            mask = torch.ones_like(keep)
            factor = road(initial).shape[1] // mask.shape[-1]
            for run in runs:
                left = max(0, int(run[0]) // factor - 1)
                right = min(mask.shape[-1], int(run[-1]) // factor + 2)
                mask[..., 12:16, left:right] = 0
            mask = torch.maximum(mask, keep)
            repair_mask = mask.detach().cpu().numpy()
        candidate = sample(latent, mask, seed + 10000)
        calls += 1
        after, _ = check(previous, decode(candidate))
        if after["missing_columns"] < before["missing_columns"]:
            result, adopted = candidate, True
        if strategy == "C":
            kept_delta = float((candidate[0][0] - latent[0]).abs()[mask[0].bool()].max().item())
    final = checked_raster if checked_raster is not None else decode(result)
    after, _ = check(previous, final)
    torch.cuda.synchronize()
    record = {
        "strategy": strategy, "first_seed": seed, "retry_seed": seed + 10000 if calls > 1 else None,
        "calls": calls, "adopted_retry": adopted, "first": before, "final": after,
        "seconds": time.perf_counter() - start, "repair_kept_latent_max_delta": kept_delta,
    }
    if strategy in ("D", "E", "F"):
        record["candidates"] = candidates
        record["selected"] = next((item["id"] for item in candidates if item["selected"]), "first")
        record["retry_seed"] = None
    if strategy == "F":
        record["lightweight"] = lightweight
        record["road_repair_reencoded"] = False
        if checked_raster is not None:
            record["selected"] = "unet"
    return result, final, record, repair_mask

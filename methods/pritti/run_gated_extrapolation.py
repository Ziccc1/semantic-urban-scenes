"""Resume +X generation from a saved PrITTI block with a through-road acceptance test."""

import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from pritti.diffusion.experiments.iterative_outpainting import (
    build_accelerator, build_autoencoder_model, build_autoencoder_torch_module_wrapper,
    build_pipeline_from_checkpoint,
)
from pritti.diffusion.experiments.outpainting import get_conditioning_latent, get_outpainted_scenes, shift_and_encode
from pritti.script import run_diffusion

from abc_step import check_roads


SEAM_ROW = 127
MIN_RUN_CELLS = 4  # 1 m on the 25 cm grid.
MIN_INCOMING_COVERAGE = .8


def longest_run(mask):
    columns = np.flatnonzero(mask)
    return max(map(len, np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)))


def assess(previous, candidate):
    seam, _ = check_roads(previous, candidate)
    incoming = np.isfinite(previous[0])
    new_road = np.isfinite(candidate[:SEAM_ROW + 1])
    components, _ = ndimage.label(new_road)
    entry_labels = components[-1]
    shared = (set(entry_labels[incoming]) & set(components[0])) - {0}
    through_entry = np.isin(entry_labels, list(shared)) & incoming
    through_exit = np.isin(components[0], list(shared))
    coverage = int(through_entry.sum()) / max(int(incoming.sum()), 1)
    entry_run = longest_run(through_entry)
    exit_run = longest_run(through_exit)
    return {**seam, "incoming_columns": int(incoming.sum()), "forward_columns": int(new_road[0].sum()),
            "through_entry_columns": int(through_entry.sum()), "through_exit_columns": int(through_exit.sum()),
            "through_entry_run_m": entry_run * .25, "through_exit_run_m": exit_run * .25,
            "incoming_coverage": coverage, "accepted": bool(entry_run >= MIN_RUN_CELLS
                and exit_run >= MIN_RUN_CELLS and coverage >= MIN_INCOMING_COVERAGE)}


@torch.no_grad()
def run(cfg):
    prefix = Path(os.environ["PRITTI_GATED_PREFIX"])
    previous_step = prefix / "scene_0_step_2"
    out = Path(cfg.output_dir)
    layout = np.load(previous_step / "layout.npy", allow_pickle=True).item()
    with np.load(previous_step / "road.npz") as roads:
        previous_road = roads["adopted"]
    with np.load(prefix / "scene_0_step_3/road.npz") as roads:
        baseline = assess(roads["previous"], roads["adopted"])
    print(f"Baseline step 3: {json.dumps(baseline)}", flush=True)
    (out / "baseline-step-3.json").write_text(json.dumps(baseline, indent=2))

    build_accelerator(cfg)
    pipeline = build_pipeline_from_checkpoint(cfg)
    pipeline.to("cuda")
    scheduler_config = pipeline.scheduler.config
    autoencoder = build_autoencoder_torch_module_wrapper(cfg, build_autoencoder_model(cfg)).to("cuda")
    decoder = pipeline.decoder
    object_encoder = autoencoder._encoder._object_encoder
    latent = torch.load(previous_step / "adopted_latent.pt", map_location="cuda", weights_only=True)
    target = out / "layout_cache"
    target.mkdir(exist_ok=True)
    initial_dir = out / "visualizations/seed_0"
    initial_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(prefix / "initial_0.ply", initial_dir / "initial_0.ply")

    accepted_steps = []
    count = int(os.environ.get("PRITTI_GATED_CANDIDATES", "3"))
    stopped_at = None
    for step in range(3, cfg.outpainting.progressive.target_blocks + 1):
        step_dir = out / f"step-{step}"
        step_dir.mkdir(exist_ok=True)
        raster_half, _ = latent.chunk(2)
        objects = shift_and_encode(latent, decoder, object_encoder, decoder.config, "up")
        condition, mask = get_conditioning_latent("up", raster_half, objects)
        for attempt in range(count):
            seed = seed_for(step, attempt)
            cached = step_dir / f"candidate-{seed}.pt"
            print(f"Step {step}, candidate seed {seed}", flush=True)
            if cached.exists():
                candidate = torch.load(cached, map_location="cuda", weights_only=True)
                raster, vector = decoder.decode(candidate[None])
                result = ([candidate], raster.unpack(), vector.unpack())
            else:
                result = pipeline.inpaint(gt_latents=condition[None], gt_masks=mask[None],
                    gt_labels=[cfg.outpainting.label], scheduler_config=scheduler_config,
                    num_inference_timesteps=cfg.num_inference_timesteps, guidance_scale=cfg.guidance_scale,
                    generator=torch.Generator(device="cuda").manual_seed(seed))
                pending = cached.with_suffix(".tmp")
                torch.save(result[0][0].detach().cpu(), pending)
                pending.replace(cached)
            raster = result[1][0].torch_to_numpy(apply_sigmoid=True).denormalize(denormalize_minmax=True)
            candidate_road = np.asarray(raster.road.data)
            record = {"step": step, "seed": seed, **assess(previous_road, candidate_road)}
            (step_dir / f"candidate-{seed}.json").write_text(json.dumps(record, indent=2))
            print(json.dumps(record), flush=True)
            if record["accepted"]:
                _, _, extension = get_outpainted_scenes(*result, ["up"], decoder.config,
                                                        offset_multiplier=step, extrude=True)
                layout["objs"].extend(extension[0])
                latent = result[0][0]
                previous_road = candidate_road
                accepted_steps.append(record)
                np.save(target / "layout_0.npy", layout)
                np.save(step_dir / "accepted-layout.npy", layout)
                np.save(step_dir / "accepted-road.npy", candidate_road)
                break
        else:
            stopped_at = step
            break

    summary = {"baseline_step_3": baseline, "accepted_steps": accepted_steps, "stopped_at": stopped_at}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


def seed_for(step, attempt):
    return 100 + 10 * step + attempt


if __name__ == "__main__":
    run_diffusion.run_iterative_outpainting = run
    run_diffusion.main()

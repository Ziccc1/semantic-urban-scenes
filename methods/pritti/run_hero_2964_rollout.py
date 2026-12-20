"""Run a 5-step (224 m) paired hero rollout from verified pilot 2964 (direct vs. U-Net feedback).

Step 0: 2964 original KITTI-360 block (0..64 m).
Step 1: Verified 2964 first outpaint (28 m road gap) vs. U-Net repaired (+611 cells) & written-back latent.
Steps 2..N:
  - `direct`: continues un-repaired +X rollout (1 call/step, same base seed).
  - `feedback`: continues from the written-back repaired latent with road-exit gating + U-Net repair + write-back.
Exports full 3D meshes (`scene.ply`), layouts (`layout.npy`), trajectories (`trajectory.npz`), and step metrics.
"""
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from pritti.diffusion.experiments.iterative_outpainting import (
    build_accelerator, build_autoencoder_model, build_autoencoder_torch_module_wrapper,
    build_pipeline_from_checkpoint,
)
from pritti.diffusion.experiments.layouts_caching import make_3D_scene
from pritti.diffusion.experiments.outpainting import get_outpainted_scenes
from pritti.script import run_diffusion

from abc_step import check_roads
from feedback_geometry import export_mesh, joined_road, route
from road_feedback import decode_ground, write_back
from road_repair_inference import building_mask, repair_raster
from run_feedback import get_candidate, next_condition, read_latent, save_json, save_latent, tensor_id, workspace_path
from run_gated_extrapolation import assess


def run_hero_branch(cfg, pipeline, encoder, initial_latent, step1_latent, strategy, target_steps, seed, out):
    out.mkdir(parents=True, exist_ok=True)
    decoder = pipeline.decoder

    # Step 0: Original 2964 block
    prev_ground = decode_ground(decoder._ground_decoder, initial_latent)
    _, init_vecs = decoder.decode(initial_latent[None])
    init_vec = init_vecs.unpack()[0].torch_to_numpy().denormalize(decoder.config)
    _, layout = make_3D_scene(prev_ground, init_vec, extrude=True, lvae_config=decoder.config)
    roads = [prev_ground.road.data]
    records = []

    # Step 1: Verified pilot 2964 step 1 (before repair vs. after U-Net repair + write-back)
    t0 = time.perf_counter()
    step1_dir = out / "step-01"
    step1_dir.mkdir(parents=True, exist_ok=True)
    s1_ground_t, s1_vec_t = decoder.decode(step1_latent[None])
    s1_result = ([step1_latent], s1_ground_t.unpack(), s1_vec_t.unpack())
    s1_initial = s1_result[1][0].torch_to_numpy().denormalize(decoder.config)
    s1_adopted = s1_initial
    s1_latent = step1_latent
    rec1 = {
        "step": 1,
        "source": "verified_pilot_2964",
        "before_seam": check_roads(prev_ground.road.data, s1_initial.road.data)[0],
        "diffusion_calls": 0,
    }
    if strategy == "feedback":
        repaired, repair_report = repair_raster(prev_ground, s1_initial, s1_result[2][0], decoder.config)
        rec1["repair"] = repair_report
        if repaired is not None:
            s1_adopted = repaired
            # Reuse verified feedback latent if cached in pilot-confirmation/2964, else compute write_back
            cached_fb = workspace_path("outputs/pritti-feedback/pilot-confirmation/2964/feedback-latent.pt")
            if cached_fb.is_file():
                s1_latent = read_latent(cached_fb)
                decoded = decode_ground(decoder._ground_decoder, s1_latent)
                rec1["feedback"] = {"accepted": True, "source": "pilot_confirmation_cache"}
            else:
                s1_latent, decoded, fb_report = write_back(
                    encoder._ground_encoder, decoder._ground_decoder, step1_latent, prev_ground.road.data,
                    s1_initial, repaired, building_mask(s1_result[2][0], decoder.config),
                )
                rec1["feedback"] = fb_report
            np.save(step1_dir / "feedback-road.npy", decoded.road.data)

    _, _, ext1 = get_outpainted_scenes(
        *s1_result, ["up"], decoder.config, offset_multiplier=1, extrude=True, decoded_raster=s1_adopted
    )
    layout["objs"].extend(ext1[0])
    roads.append(s1_adopted.road.data)
    np.savez_compressed(step1_dir / "roads.npz", previous=prev_ground.road.data, original=s1_initial.road.data,
                        adopted=s1_adopted.road.data)
    save_latent(step1_dir / "next-latent.pt", s1_latent)
    _, dist1 = route(joined_road(roads))
    rec1.update(status="complete", elapsed_s=time.perf_counter() - t0,
                adopted_latent=tensor_id(s1_latent), reachable_x_m=dist1,
                seam=check_roads(prev_ground.road.data, s1_adopted.road.data)[0])
    records.append(rec1)
    save_json(step1_dir / "record.json", rec1)
    print(f"[{strategy}] step 1: reach={dist1:.2f}m, miss={rec1['seam']['missing_columns']}, "
          f"longest_gap={rec1['seam']['longest_missing_run_m']:.2f}m", flush=True)

    latent, previous = s1_latent, s1_adopted

    # Steps 2..target_steps
    for step in range(2, target_steps + 1):
        start = time.perf_counter()
        step_dir = out / f"step-{step:02d}"
        condition, keep = next_condition(latent, pipeline, encoder)
        chosen = None
        best_fallback = None
        attempts = []
        max_attempts = 1 if strategy == "direct" else 4
        for attempt in range(max_attempts):
            candidate_seed = seed + step - 1 + 10_000 * attempt
            result, generated = get_candidate(
                step_dir / f"attempt-{attempt}", pipeline, condition, keep,
                cfg, candidate_seed, out.parent / "shared-candidates"
            )
            raster = result[1][0].torch_to_numpy().denormalize(denormalize_minmax=True)
            metrics = assess(previous.road.data, raster.road.data)
            attempts.append({"seed": candidate_seed, "new_diffusion_call": generated, **metrics})
            if strategy == "direct" or metrics["accepted"] or not np.isfinite(previous.road.data[0]).any():
                chosen = (result, raster)
                break
            # Track best partial candidate in case all 4 miss strict 0.8 coverage slightly
            score = (metrics["through_exit_columns"] > 0, metrics["incoming_coverage"], -metrics["missing_columns"])
            if best_fallback is None or score > best_fallback[0]:
                best_fallback = (score, result, raster)

        record = {"step": step, "condition": tensor_id(condition), "parent_latent": tensor_id(latent),
                  "attempts": attempts, "diffusion_calls": len(attempts)}
        if chosen is None:
            if strategy == "feedback" and best_fallback is not None and best_fallback[0][0]:
                # Accept best forward-exiting candidate and let U-Net repair close seam gaps
                chosen = (best_fallback[1], best_fallback[2])
                record["selected_best_forward_fallback"] = True
            else:
                records.append({**record, "status": "stopped_no_candidate", "elapsed_s": time.perf_counter() - start})
                print(f"[{strategy}] step {step}: stopped_no_candidate", flush=True)
                break

        result, initial = chosen
        model_latent = result[0][0]
        adopted = initial
        if strategy == "feedback":
            repaired, repair_report = repair_raster(previous, initial, result[2][0], decoder.config)
            record["repair"] = repair_report
            if repaired is not None:
                adopted = repaired
                model_latent, decoded, fb_report = write_back(
                    encoder._ground_encoder, decoder._ground_decoder, model_latent, previous.road.data,
                    initial, repaired, building_mask(result[2][0], decoder.config),
                )
                record["feedback"] = fb_report
                np.save(step_dir / "feedback-road.npy", decoded.road.data)

        _, _, extension = get_outpainted_scenes(
            *result, ["up"], decoder.config, offset_multiplier=step, extrude=True, decoded_raster=adopted
        )
        layout["objs"].extend(extension[0])
        roads.append(adopted.road.data)
        np.savez_compressed(step_dir / "roads.npz", previous=previous.road.data, original=initial.road.data,
                            adopted=adopted.road.data)
        save_latent(step_dir / "next-latent.pt", model_latent)
        _, distance = route(joined_road(roads))
        record.update(status="complete", elapsed_s=time.perf_counter() - start,
                      adopted_latent=tensor_id(model_latent), reachable_x_m=distance,
                      seam=check_roads(previous.road.data, adopted.road.data)[0])
        records.append(record)
        save_json(step_dir / "record.json", record)
        print(f"[{strategy}] step {step}: reach={distance:.2f}m, miss={record['seam']['missing_columns']}, "
              f"calls={len(attempts)}, repair={record.get('repair', {}).get('adopted')}", flush=True)
        latent, previous = model_latent, adopted

    np.save(out / "layout.npy", layout)
    path, final_dist = route(joined_road(roads))
    np.savez_compressed(out / "trajectory.npz", route=path, road=joined_road(roads))
    bridges = export_mesh(out / "scene.ply", layout, roads if strategy == "feedback" else ())
    status = "complete" if len(roads) == target_steps + 1 else "stopped"
    summary = {
        "sample_id": "2964",
        "strategy": strategy,
        "seed": seed,
        "target_steps": target_steps,
        "completed_steps": len(roads) - 1,
        "final_reachable_x_m": final_dist,
        "cross_block_triangles": bridges,
        "status": status,
        "steps": records,
    }
    save_json(out / "summary.json", summary)
    print(f"=== [{strategy}] DONE: steps={len(roads)-1}/{target_steps}, reach={final_dist:.2f}m, bridges={bridges} ===", flush=True)


@torch.no_grad()
def run(cfg):
    build_accelerator(cfg)
    pipeline = build_pipeline_from_checkpoint(cfg).to("cuda")
    pipeline.decoder.eval()
    autoencoder = build_autoencoder_torch_module_wrapper(cfg, build_autoencoder_model(cfg)).to("cuda").eval()
    encoder = autoencoder._encoder

    pilots = json.loads(workspace_path("methods/pritti/feedback_pilots.json").read_text(encoding="utf-8"))
    case = next(c for c in pilots["cases"] if c["id"] == "2964")
    initial_latent = read_latent(workspace_path(case["latent"]))
    step1_latent = read_latent(workspace_path(case["first"]))
    target_steps = int(os.environ.get("PRITTI_HERO_STEPS", "5"))
    seed = int(cfg.seed)
    base_out = Path(cfg.output_dir)

    for strategy in ("direct", "feedback"):
        if (base_out / strategy / "summary.json").is_file():
            print(f"[{strategy}] already complete, skipping.", flush=True)
            continue
        run_hero_branch(cfg, pipeline, encoder, initial_latent, step1_latent, strategy, target_steps, seed, base_out / strategy)


if __name__ == "__main__":
    run_diffusion.run_iterative_outpainting = run
    run_diffusion.main()

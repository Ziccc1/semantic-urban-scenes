"""Pilot and paired rollout entry point for PrITTI road feedback."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from pritti.common.features.latent_feature import Latent
from pritti.common.features.primitive_vector_feature import PrimitiveVector
from pritti.common.features.raster_feature import Raster
from pritti.diffusion.experiments.iterative_outpainting import (
    build_accelerator, build_autoencoder_model, build_autoencoder_torch_module_wrapper,
    build_pipeline_from_checkpoint,
)
from pritti.diffusion.experiments.layouts_caching import make_3D_scene
from pritti.diffusion.experiments.outpainting import get_conditioning_latent, get_outpainted_scenes, shift_and_encode
from pritti.preprocessing.feature_storing import FeatureCachePickle
from pritti.preprocessing.raw_feature_processing import raw_feature_processing
from pritti.script import run_diffusion

from abc_step import check_roads
from candidate_selection import evaluate_candidates
from feedback_geometry import export_mesh, joined_road, route
from road_feedback import decode_ground, write_back
from road_repair_inference import building_mask, repair_arrays, repair_raster
from road_repair_geometry import GROUND
from run_gated_extrapolation import assess


STRATEGIES = ("direct", "gated", "display_only", "feedback")


def save_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def tensor_id(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def read_latent(path, device="cuda"):
    path = Path(path)
    if path.suffix == ".pt":
        return torch.load(path, map_location=device, weights_only=True)
    if path.suffix == ".gz":
        path = path.with_suffix("")
    feature = FeatureCachePickle().load_computed_feature_from_folder(path, Latent)
    return torch.as_tensor(feature.mu, device=device)


def workspace_path(path):
    return Path(os.environ["PRITTI_WORKSPACE"]) / path


def next_condition(latent, pipeline, encoder):
    decoder = pipeline.decoder
    objects = shift_and_encode(latent, decoder, encoder._object_encoder, decoder.config, "up")
    return get_conditioning_latent("up", latent.chunk(2)[0], objects)


def sample_next(pipeline, condition, keep, cfg, seed):
    return pipeline.inpaint(
        gt_latents=condition[None], gt_masks=keep[None], gt_labels=[cfg.outpainting.label],
        scheduler_config=pipeline.scheduler.config,
        num_inference_timesteps=cfg.num_inference_timesteps, guidance_scale=cfg.guidance_scale,
        generator=torch.Generator(device=condition.device).manual_seed(seed),
    )


def save_latent(path, latent):
    pending = path.with_suffix(".tmp")
    torch.save(latent.detach().cpu(), pending)
    pending.replace(path)


def input_latent(case, encoder):
    if "latent" in case:
        return read_latent(workspace_path(case["latent"]))
    cache = workspace_path(case["features"])
    storing = FeatureCachePickle()
    raster = storing.load_computed_feature_from_folder(cache / "ground_raster", Raster)
    vector = storing.load_computed_feature_from_folder(cache / "objects_vector", PrimitiveVector)
    raster, vector = raw_feature_processing(raster, vector, encoder._config)
    raster = raster.to_feature_tensor().add_dimension().to_device("cuda")
    vector = vector.to_feature_tensor().add_dimension().to_device("cuda")
    return encoder.encode(raster, vector)[2].mu[0]


def decode_raster(result):
    return result[1][0].torch_to_numpy().denormalize(denormalize_minmax=True)


def check_disk(out):
    if shutil.disk_usage(out).free < 20_000_000_000:
        raise RuntimeError("Paused: less than 20 GB is free on the output volume")


def get_candidate(folder, pipeline, condition, keep, cfg, seed, shared_cache=None):
    folder.mkdir(parents=True, exist_ok=True)
    latent_path = folder / "latent.pt"
    key = {"seed": seed, "condition": tensor_id(condition), "keep": tensor_id(keep),
           "diffusion_checkpoint": str(cfg.diffusion_checkpoint), "checkpoint_signature": checkpoint_signature(cfg),
           "scheduler": dict(pipeline.scheduler.config), "label": cfg.outpainting.label,
           "timesteps": cfg.num_inference_timesteps, "guidance": cfg.guidance_scale}
    metadata = folder / "input.json"
    serialized = json.dumps(key, sort_keys=True)
    key = json.loads(serialized)
    shared = shared_cache / (hashlib.sha256(serialized.encode()).hexdigest() + ".pt") if shared_cache else None
    if metadata.exists() and json.loads(metadata.read_text()) == key and latent_path.is_file():
        latent = read_latent(latent_path)
        raster, vector = pipeline.decoder.decode(latent[None])
        return ([latent], raster.unpack(), vector.unpack()), False
    if shared is not None and shared.is_file():
        latent = read_latent(shared)
        raster, vector = pipeline.decoder.decode(latent[None])
        save_latent(latent_path, latent)
        save_json(metadata, key)
        return ([latent], raster.unpack(), vector.unpack()), False
    result = sample_next(pipeline, condition, keep, cfg, seed)
    save_latent(latent_path, result[0][0])
    save_json(metadata, key)
    if shared is not None:
        shared.parent.mkdir(parents=True, exist_ok=True)
        save_latent(shared, result[0][0])
    return result, True


def checkpoint_signature(cfg):
    # Track both checkpoint identity and changes to any component or weight shard.
    paths = [Path(cfg.autoencoder_checkpoint), *sorted(Path(cfg.diffusion_checkpoint).rglob("*"))]
    return [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in paths if p.is_file()]


def run_rollout(cfg, pipeline, encoder, case, initial_latent, strategy, seed, step_count, out, export_steps=False,
                pair_conditions=None):
    out.mkdir(parents=True, exist_ok=True)
    decoder = pipeline.decoder
    previous = decode_ground(decoder._ground_decoder, initial_latent)
    _, vectors = decoder.decode(initial_latent[None])
    vector = vectors.unpack()[0].torch_to_numpy().denormalize(decoder.config)
    _, layout = make_3D_scene(previous, vector, extrude=True, lvae_config=decoder.config)
    latent = initial_latent
    roads = [previous.road.data]
    records = []
    for step in range(1, step_count + 1):
        check_disk(out)
        start = time.perf_counter()
        step_dir = out / f"step-{step:02d}"
        # Re-encoding shifted objects can vary even for identical inputs. Share the
        # condition only while the two trajectories have exactly the same parent.
        parent_id = tensor_id(latent)
        if pair_conditions is None:
            condition, keep = next_condition(latent, pipeline, encoder)
        else:
            key = (step, parent_id)
            if key not in pair_conditions:
                pair_conditions[key] = next_condition(latent, pipeline, encoder)
            condition, keep = (t.clone() for t in pair_conditions[key])
        torch.cuda.reset_peak_memory_stats()
        chosen = None
        attempts = []
        for attempt in range(1 if strategy == "direct" else 3):
            candidate_seed = seed + step - 1 + 10_000 * attempt
            result, generated = get_candidate(step_dir / f"attempt-{attempt}", pipeline, condition, keep,
                                              cfg, candidate_seed, out.parent / "shared-candidates")
            raster = decode_raster(result)
            metrics = assess(previous.road.data, raster.road.data)
            attempts.append({"seed": candidate_seed, "new_diffusion_call": generated, **metrics})
            if strategy == "direct" or metrics["accepted"] or not np.isfinite(previous.road.data[0]).any():
                chosen = (result, raster)
                break
        record = {"step": step, "condition": tensor_id(condition), "parent_latent": parent_id,
                  "attempts": attempts, "diffusion_calls": len(attempts),
                  "peak_mib": torch.cuda.max_memory_allocated() / 2**20}
        if chosen is None:
            records.append({**record, "status": "stopped_no_candidate", "elapsed_s": time.perf_counter() - start})
            break
        result, initial = chosen
        model_latent = result[0][0]
        adopted = initial
        if strategy in ("display_only", "feedback"):
            repaired, repair = repair_raster(previous, initial, result[2][0], decoder.config)
            record["repair"] = repair
            if repaired is not None:
                adopted = repaired
                if strategy == "feedback":
                    model_latent, decoded, report = write_back(
                        encoder._ground_encoder, decoder._ground_decoder, model_latent, previous.road.data,
                        initial, repaired, building_mask(result[2][0], decoder.config),
                    )
                    record["feedback"] = report
                    np.save(step_dir / "feedback-road.npy", decoded.road.data)
        _, _, extension = get_outpainted_scenes(*result, ["up"], decoder.config, offset_multiplier=step,
                                               extrude=True, decoded_raster=adopted)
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
        if export_steps:
            record["cross_block_triangles"] = export_mesh(step_dir / "scene.ply", layout, roads)
        save_json(step_dir / "record.json", record)
        latent, previous = model_latent, adopted
    np.save(out / "layout.npy", layout)
    path, _ = route(joined_road(roads))
    np.savez_compressed(out / "trajectory.npz", route=path, road=joined_road(roads))
    bridges = export_mesh(out / "scene.ply", layout, roads)
    status = "complete" if len(roads) == step_count + 1 else "stopped"
    save_json(out / "summary.json", {"sample_id": case["id"], "strategy": strategy, "seed": seed,
                                     "target_steps": step_count, "status": status, "steps": records,
                                     "road_type_hint": case.get("road_type_hint"), "space_block": case.get("space_block"),
                                     "cross_block_triangles": bridges})


def run_screen(cfg, pipeline, encoder, case, latent, out):
    out.mkdir(parents=True, exist_ok=True)
    check_disk(out)
    decoder = pipeline.decoder
    previous = decode_ground(decoder._ground_decoder, latent)
    seed = int(case.get("seed", 0))
    condition, keep = next_condition(latent, pipeline, encoder)
    first, _ = get_candidate(out / "first", pipeline, condition, keep, cfg, seed)
    initial = decode_raster(first)
    before, runs = check_roads(previous.road.data, initial.road.data)
    result = {"sample_id": case["id"], "space_block": case["space_block"], "triggered": bool(runs),
              "initial": before, "candidates": []}
    np.savez_compressed(out / "first-road.npz", previous=previous.road.data, first=initial.road.data)
    if runs:
        buildings = building_mask(first[2][0], decoder.config)
        initial_layers = np.stack([getattr(initial, name).data for name in GROUND])
        previous_layers = np.stack([getattr(previous, name).data for name in GROUND])
        _, rule = repair_arrays(previous_layers, initial_layers, buildings, "rule")
        repaired, unet = repair_raster(previous, initial, first[2][0], decoder.config)
        result.update(rule=rule, unet=unet)
        if repaired is not None:
            np.save(out / "unet-road.npy", repaired.road.data)
        if case.get("score_candidates", True):
            attempt = 0
            generated = []

            def sample(local_condition, local_keep, draw_seed):
                nonlocal attempt
                attempt += 1
                candidate, drawn = get_candidate(out / f"candidate-{attempt:02d}", pipeline, local_condition[0],
                                                 local_keep[0], cfg, draw_seed)
                generated.append(drawn)
                return candidate

            def save_candidate(identifier, candidate, raster, mask):
                np.savez_compressed(out / f"{identifier}.npz", road=raster.road.data, mask=mask.cpu().numpy())

            def seam_metrics(left, right):
                return check_roads(left.road.data, right.road.data)

            _, candidates, _ = evaluate_candidates(first, initial, before, runs, keep[None], seed, "E",
                                                    decoder.config, sample, decode_raster, previous,
                                                    seam_metrics, save_candidate)
            for candidate, drawn in zip(candidates, generated):
                candidate["new_diffusion_call"] = drawn
            result["candidates"] = candidates
    save_json(out / "screen.json", result)


def run_manifest(cfg, pipeline, encoder, manifest_file):
    manifest = json.loads(Path(manifest_file).read_text(encoding="utf-8"))
    base = Path(cfg.output_dir)
    paired = manifest.get("pair_conditions", False)
    if paired and (manifest["task"] != "rollout" or manifest["strategies"] != ["display_only", "feedback"]):
        raise ValueError("Paired conditioning requires the two repair branches in order")
    triggered = 0
    for case in manifest["cases"]:
        sample_id = case["id"]
        if not sample_id or not all(c.isascii() and (c.isalnum() or c in "-_") for c in sample_id):
            raise ValueError(f"Invalid sample ID {sample_id!r}")
        if manifest.get("task") == "pilot":
            out = base / sample_id
            report = out / "report.json"
            if report.exists() and json.loads(report.read_text())["status"] in (
                    "complete", "repair_not_adopted", "feedback_rejected"):
                continue
            original = input_latent(case, encoder)
            first = read_latent(workspace_path(case["first"])) if "first" in case else None
            run_pilot(cfg, pipeline, encoder, out, original, first)
            continue
        jobs = [(mode, seed) for seed in case.get("seeds", [0]) for mode in manifest.get("strategies", STRATEGIES)]
        is_screen = manifest.get("task") == "screen"
        screen_path = base / sample_id
        saved = screen_path / "screen.json"
        if is_screen and saved.exists():
            result = json.loads(saved.read_text())
            if not case.get("score_candidates", True) or not result["triggered"] or result["candidates"]:
                triggered += result["triggered"]
                if triggered >= manifest.get("max_triggers", len(manifest["cases"])):
                    break
                continue
        if not is_screen and all((screen_path / f"{mode}-{seed}" / "summary.json").exists() for mode, seed in jobs):
            continue
        initial = input_latent(case, encoder)
        if is_screen:
            print(f"Running screen case {sample_id}", flush=True)
            run_screen(cfg, pipeline, encoder, case, initial, screen_path)
            triggered += json.loads(saved.read_text())["triggered"]
            if triggered >= manifest.get("max_triggers", len(manifest["cases"])):
                break
            continue
        # Resume at the pair boundary. An incomplete pair must rebuild both
        # conditions in the same process, even if the first branch was saved.
        completed = {seed for _, seed in jobs if paired and all(
            (screen_path / f"{mode}-{seed}" / "summary.json").is_file()
            for mode in manifest["strategies"])}
        conditions = {}
        for strategy, seed in jobs:
            if strategy not in STRATEGIES:
                raise ValueError(f"Unknown rollout strategy {strategy}")
            out = screen_path / f"{strategy}-{seed}"
            if seed in completed or (not paired and (out / "summary.json").exists()):
                continue
            print(f"Running {sample_id}, {strategy}, seed {seed}", flush=True)
            arguments = (cfg, pipeline, encoder, case, initial, strategy, seed, manifest.get("steps", 5),
                         out, manifest.get("export_steps", False), conditions.setdefault(seed, {}) if paired else None)
            try:
                run_rollout(*arguments)
            except torch.cuda.OutOfMemoryError:
                print(f"CUDA out of memory for {sample_id}, retrying from cached candidates", flush=True)
            else:
                continue
            torch.cuda.empty_cache()
            run_rollout(*arguments)


def run_pilot(cfg, pipeline, encoder, out, original_latent, first_latent):
    out.mkdir(parents=True, exist_ok=True)
    decoder = pipeline.decoder
    if first_latent is None:
        condition, keep = next_condition(original_latent, pipeline, encoder)
        first, _ = get_candidate(out / "first", pipeline, condition, keep, cfg, int(cfg.seed))
        first_latent = first[0][0]
    previous = decode_ground(decoder._ground_decoder, original_latent)
    initial = decode_ground(decoder._ground_decoder, first_latent)
    _, vector = decoder.decode(first_latent[None])
    vector = vector.unpack()[0]
    repaired, repair_record = repair_raster(previous, initial, vector, decoder.config)
    report = {"first_latent": tensor_id(first_latent), "repair": repair_record}
    if repaired is None:
        save_json(out / "report.json", {**report, "status": "repair_not_adopted"})
        return

    feedback, decoded, record = write_back(
        encoder._ground_encoder, decoder._ground_decoder, first_latent, previous.road.data,
        initial, repaired, building_mask(vector, decoder.config), diagnostics=True,
    )
    report["feedback"] = record
    np.savez_compressed(out / "road-states.npz", original=previous.road.data, first=initial.road.data,
                        repaired=repaired.road.data, feedback=decoded.road.data)
    save_json(out / "report.json", {**report, "status": "feedback_ready" if record["accepted"] else "feedback_rejected"})
    if not record["accepted"]:
        return

    old_condition, old_keep = next_condition(first_latent, pipeline, encoder)
    new_condition, new_keep = next_condition(feedback, pipeline, encoder)
    assert torch.equal(old_keep, new_keep)
    changed = old_condition != new_condition
    if not changed.any() or (changed & ~new_keep.bool()).any():
        raise ValueError("Feedback did not change the actual kept condition")
    torch.save(feedback.cpu(), out / "feedback-latent.pt")
    report["conditions"] = {"display_only": tensor_id(old_condition), "feedback": tensor_id(new_condition),
                            "changed_elements": int(changed.sum())}
    save_json(out / "report.json", {**report, "status": "next_condition_verified"})
    if os.environ.get("PRITTI_FEEDBACK_NEXT", "1") == "0":
        return

    outcomes = {}
    for name, condition in (("display_only", old_condition), ("feedback", new_condition)):
        start = time.perf_counter()
        cache = out / f"{name}-step2.pt"
        if cache.exists():
            result_latent = read_latent(cache)
        else:
            result_latent = sample_next(pipeline, condition, new_keep, cfg, int(cfg.seed) + 1)[0][0]
            pending = cache.with_suffix(".tmp")
            torch.save(result_latent.cpu(), pending)
            pending.replace(cache)
        second = decode_ground(decoder._ground_decoder, result_latent)
        np.save(out / f"{name}-step2-road.npy", second.road.data)
        added = np.isfinite(repaired.road.data) & ~np.isfinite(initial.road.data)
        retained = np.isfinite(second.road.data[128:]) & added[:128]
        outcomes[name] = {
            "seed": int(cfg.seed) + 1, "condition": tensor_id(condition), "latent": tensor_id(result_latent),
            "road_seam": check_roads(repaired.road.data, second.road.data)[0],
            "step1_repair_cells_visible_in_step2": int(retained.sum()), "elapsed_s": time.perf_counter() - start,
        }
        save_json(out / "report.json", {**report, "status": "step2_running", "step2": outcomes})
    save_json(out / "report.json", {**report, "status": "complete", "step2": outcomes})


@torch.no_grad()
def run(cfg):
    if spec := os.environ.get("PRITTI_FEEDBACK_MESH_PAIR"):
        export_mesh_pair(cfg, spec)
        return
    build_accelerator(cfg)
    pipeline = build_pipeline_from_checkpoint(cfg).to("cuda")
    pipeline.decoder.eval()
    autoencoder = build_autoencoder_torch_module_wrapper(cfg, build_autoencoder_model(cfg)).to("cuda").eval()
    if manifest := os.environ.get("PRITTI_FEEDBACK_MANIFEST"):
        run_manifest(cfg, pipeline, autoencoder._encoder, manifest)
    else:
        run_pilot(cfg, pipeline, autoencoder._encoder, Path(cfg.output_dir),
                  read_latent(os.environ["PRITTI_FEEDBACK_INPUT"]), read_latent(os.environ["PRITTI_FEEDBACK_FIRST"]))


def export_mesh_pair(cfg, sample_id):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    manifest = json.loads(workspace_path("methods/pritti/feedback_pilots.json").read_text())
    case = next(row for row in manifest["cases"] if row["id"] == sample_id)
    evidence = workspace_path(f"outputs/pritti-feedback/pilot-confirmation/{sample_id}/road-states.npz")
    with np.load(evidence) as file:
        edited = file["repaired"]
    decoder = build_autoencoder_torch_module_wrapper(cfg, build_autoencoder_model(cfg)).cpu().eval().get_decoder()
    initial_latent = read_latent(workspace_path(case["latent"]), "cpu")
    first_latent = read_latent(workspace_path(case["first"]), "cpu")
    ground, vector = decoder.decode(initial_latent[None])
    initial = ground.unpack()[0].torch_to_numpy().denormalize(denormalize_minmax=True)
    original_vector = vector.unpack()[0].torch_to_numpy(apply_sigmoid=True).denormalize(decoder.config)
    _, initial_layout = make_3D_scene(initial, original_vector, extrude=True, lvae_config=decoder.config)
    ground, vector = decoder.decode(first_latent[None])
    raw_ground, raw_vector = ground.unpack(), vector.unpack()
    before = raw_ground[0].torch_to_numpy().denormalize(denormalize_minmax=True)
    after = before.clone()
    additions = np.isfinite(edited) & ~np.isfinite(before.road.data)
    after.road.data[additions] = edited[additions]
    after.road.mask[additions] = 0
    out = Path(cfg.output_dir)
    shared_objects = None
    for key, raster in (("before", before), ("after", after)):
        # Denormalization mutates the NumPy view of a CPU tensor. Clone before each export.
        _, _, extensions = get_outpainted_scenes(
            [first_latent], raw_ground, [raw_vector[0].clone()], ["up"], decoder.config,
            offset_multiplier=1, extrude=True, decoded_raster=raster,
        )
        if shared_objects is None:
            shared_objects = [obj for obj in extensions[0] if obj["name"] != "ground"]
        ground_objects = [obj for obj in extensions[0] if obj["name"] == "ground"]
        layout = {"objs": [*initial_layout["objs"], *ground_objects, *shared_objects]}
        roads = (initial.road.data, raster.road.data) if key == "after" else ()
        bridges = export_mesh(out / f"{key}.ply", layout, roads)
        print(f"{key}: {bridges} cross-block triangles", flush=True)
    save_json(out / "mesh-summary.json", {"sample_id": sample_id, "added_road_cells": int(additions.sum()),
                                         "shared_extension_objects": len(shared_objects)})


if __name__ == "__main__":
    run_diffusion.run_iterative_outpainting = run
    run_diffusion.main()

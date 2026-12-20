"""SC-5: fixed B, four A offsets per window. No writes to the SC-4 archive."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
METHOD = HERE.parents[1] / "methods/semcity"
SOURCE = METHOD / "protocols/sequential-manifest.json"
BASE = json.loads((METHOD / "reproduction-results.json").read_text())
PAIRS = [[0, 100], [1, 101], [2, 102]]
LEVELS = (0, 25, 50, 75)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def bounds_a(b, pct):
    require(pct in LEVELS, pct)
    x, y, z = b
    delta = (32 - 32 * pct // 100) * (1 if sum(x) < 256 else -1)
    return [[n + delta for n in x], y, z]


def plan(data, runs):
    import local_editing as le
    digest = le.sha256(SOURCE)
    require(digest == BASE["local_editing_study"]["sc4"]["manifest_sha256"], "SC-4 protocol")
    old = runs / "sequential-formal"
    archive = {}
    for shard in sorted(old.glob("sequential-shard-*.json")):
        log = read(shard)
        require(log["source_manifest_sha256"] == digest and
                log["ae_sha256"] == BASE["autoencoder"]["sha256"] and
                log["diffusion_sha256"] == BASE["diffusion"]["sha256"], shard)
        for r in log["records"]:
            key = (r["sample_id"], r["pair_index"])
            require(key not in archive, key)
            archive[key] = r
    tasks = []
    for t in read(SOURCE)["tasks"]:
        sid, rel = t["sample_id"], t["edit_relation"]
        root = old / sid / rel
        b = t["mask_b_half_open_xyz"]
        bm = le.make_mask(le.validate_bounds(b, require_formal_shape=True))
        require(np.array_equal(bm, np.load(root / "mask-b.npy")), sid)
        valid = ~le.unpack_invalid(data / t["invalid"])
        cond_hash = le.sha256(data / t["condition"])
        ref = read(runs / "local-editing-formal" / sid / "boundary/seed-0000/run.json")
        require(ref["condition_sha256"] == cond_hash and t["seed_pairs"] == PAIRS, sid)
        direct = []
        for i, pair in enumerate(PAIRS):
            r = archive[sid, i]
            p = root / f"pair-{i}" / "direct-b.label"
            require([r["seed_a"], r["seed_b"]] == pair and r["edit_relation"] == rel and
                    le.sha256(p) == r["direct_b"]["sha256"], p)
            direct.append(dict(path=str(p.relative_to(runs)), sha256=r["direct_b"]["sha256"]))
        for pct in LEVELS:
            a = bounds_a(b, pct)
            am = le.make_mask(le.validate_bounds(a, require_formal_shape=True))
            require(int((am & bm).sum()) * 100 == int(bm.sum()) * pct, sid)
            counts = {key: int((valid & region).sum()) for key, region in
                      [("a", am), ("b", bm), ("a_only", am & ~bm), ("overlap", am & bm)]}
            require(counts["a_only"] and counts["b"] and (not pct or counts["overlap"]), sid)
            tasks.append({k: t[k] for k in ("sample_id", "spatial_block", "scene_type",
                                           "condition", "invalid")} |
                         dict(pct=pct, a=a, b=b, valid=counts, direct=direct,
                              condition_sha256=cond_hash, invalid_sha256=le.sha256(data / t["invalid"]),
                              sc4_same_a=(a == t["mask_a_half_open_xyz"])))
    require(len(archive) == 72 and len(tasks) == 96 and
            len({t["sample_id"] for t in tasks}) == 24, "incomplete study")
    return dict(schema="semcity-fixed-b-v1", source_sha256=digest, seed_pairs=PAIRS,
                ae_sha256=BASE["autoencoder"]["sha256"], diffusion_sha256=BASE["diffusion"]["sha256"],
                diffusion_steps=100, jump=20, resampling=5, precision="fp32", tasks=tasks)


def model(root, data, out):
    import common
    import torch
    common.require_locked_root()
    common.require_cuda()
    runs = root / "repro/runs"
    ae_path = runs / "ae-paper" / BASE["autoencoder"]["checkpoint"]
    diff_path = runs / "diffusion-paper" / BASE["diffusion"]["checkpoint"]
    for path, key in [(ae_path, "autoencoder"), (diff_path, "diffusion")]:
        require(common.sha256(path) == BASE[key]["sha256"], path)
    common.configure_paths(data, ae_path, diff_path)
    os.chdir(root)
    sys.path.insert(0, str(root))
    from sampling.inpainting import sample_parser, inpainting
    from sampling.outpainting import edit_scene
    from diffusion.triplane_util import build_sampling_model
    from utils.utils import load_label, save_remap_lut
    argv = sys.argv
    sys.argv = ["overlap", "--dataset", "kitti", "--batch_size", "1", "--mlp_hidden_channels",
                "128", "--steps", "100", "--gpu_id", "0", "--save_path", str(out)]
    try:
        cfg = sample_parser()
    finally:
        sys.argv = argv
    cfg.overlap = "inpainting"
    net, ae, fn, coords, query, shape, lut, inv, h, w, d, grid, _, cfg = build_sampling_model(cfg)
    cfg.grid_size = grid
    editor = edit_scene(cfg, ae, net, fn, coords, query, shape, (h, w, d), cfg.overlap)

    def predict(path, bounds, seed):
        common.seed_all(seed)
        scene = load_label(str(path), lut, grid)
        (x0, x1), (y0, y1), _ = bounds
        result = inpainting(scene, y0, y1, x0, x1, editor)
        return save_remap_lut(cfg, result, None, None, inv, training=False).reshape(common.GRID_SHAPE)
    return predict


def run(root, data, protocol, out):
    import torch
    import local_editing as le
    out.mkdir(parents=True, exist_ok=True)
    digest = le.sha256(protocol)
    predict = model(root, data, out)
    calls = 0
    for n, task in enumerate(read(protocol)["tasks"]):
        sid = task["sample_id"]
        folder = out / sid / f"pct-{task['pct']:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        source = data / task["condition"]
        original = le.load_label(source)
        a, b = [le.make_mask(le.validate_bounds(task[k], require_formal_shape=True)) for k in ("a", "b")]
        np.save(folder / "mask-a.npy", a)
        np.save(folder / "mask-b.npy", b)
        for i, (sa, sb) in enumerate(PAIRS):
            dest = folder / f"pair-{i}"
            dest.mkdir(exist_ok=True)
            log = dest / "run.json"
            pa, pab = dest / "edit-a.label", dest / "a-then-b.label"
            if log.exists():
                row = read(log)
                require(row["protocol"] == digest and row["a_sha256"] == le.sha256(pa)
                        and row["ab_sha256"] == le.sha256(pab), log)
                continue
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            first, pre_a = le.restore_protected(predict(source, task["a"], sa), original, a)
            first.astype(np.uint16).tofile(pa)
            second, pre_b = le.restore_protected(predict(pa, task["b"], sb), first, b)
            second.astype(np.uint16).tofile(pab)
            require(not np.any((first != original) & ~a) and not np.any((second != first) & ~b), dest)
            replay = None
            if task["sc4_same_a"]:
                old = root / "repro/runs" / task["direct"][i]["path"]
                replay = all(le.sha256(p) == le.sha256(old.with_name(p.name)) for p in (pa, pab))
            row = dict(protocol=digest, sample_id=sid, pct=task["pct"], seed_a=sa, seed_b=sb,
                       a_sha256=le.sha256(pa), ab_sha256=le.sha256(pab), direct=task["direct"][i],
                       pre_restore_a=pre_a, pre_restore_b=pre_b, sc4_replay_identical=replay,
                       seconds=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated(),
                       gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
                       cuda=torch.version.cuda, diffusion_calls=2)
            le.write_json(log, row)
            calls += 2
            print(f"{n*3+i+1}/288 {sid} {task['pct']}% {sa},{sb}; replay={replay}", flush=True)
    print(f"Complete: 288 pairs; {calls} calls this invocation", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "run"])
    parser.add_argument("--workspace", type=Path, required=True, help="directory with SemCity-repro and data")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    root = workspace / "SemCity-repro"
    data = workspace / "data/dataset/sequences"
    runs = root / "repro/runs"
    sys.path.insert(0, str(root / "repro/scripts"))
    import local_editing as le
    protocol = HERE / "config/overlap.json"
    payload = plan(data, runs)
    if args.action == "freeze" and not protocol.exists():
        le.write_json(protocol, payload)
    require(read(protocol) == payload, "input drift: do not mix runs")
    print("Verified", len(payload["tasks"]), "mask pairs", le.sha256(protocol), flush=True)
    if args.action == "run":
        run(root, data, protocol, runs / "sc5-fixed-b")


if __name__ == "__main__":
    main()

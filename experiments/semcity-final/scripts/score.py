"""SC-5 paired statistics. Input is the frozen protocol, not a directory glob."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from overlap import HERE, LEVELS, PAIRS, read, require


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def scores(target, pred):
    hist = np.bincount(target.astype(int)*20 + pred, minlength=400).reshape(20, 20)
    tp = hist.diagonal()[1:]
    union = hist.sum(0)[1:] + hist.sum(1)[1:] - tp
    fg = union > 0
    require(fg.any(), "empty semantic union: do not score as zero")
    return (float(np.mean(tp[fg] / union[fg])), float(hist[1:, 1:].sum() / (hist.sum()-hist[0, 0])),
            json.dumps(tp.tolist()), json.dumps(union.tolist()))


def evaluate(workspace):
    import local_editing as le
    runs = workspace / "SemCity-repro/repro/runs"
    data = workspace / "data/dataset/sequences"
    lut = le.learning_lut(workspace / "SemCity-repro/dataset/semantic-kitti.yaml")
    protocol = HERE / "config/overlap.json"
    digest = le.sha256(protocol)
    tasks = read(protocol)["tasks"]
    for k, t in enumerate(tasks):
        sid = t["sample_id"]
        folder = runs / "sc5-fixed-b" / sid / f"pct-{t['pct']:02d}"
        raw = le.load_label(data / t["condition"])
        require(le.sha256(data / t["condition"]) == t["condition_sha256"] and
                le.sha256(data / t["invalid"]) == t["invalid_sha256"], sid)
        valid = ~le.unpack_invalid(data / t["invalid"])
        a, b = [np.load(folder / f"mask-{m}.npy") for m in ("a", "b")]
        for m, key in [(a, "a"), (b, "b")]:
            require(np.array_equal(m, le.make_mask(le.validate_bounds(t[key], require_formal_shape=True))), folder)
        roi = b & valid
        only = a & ~b & valid
        overlap = a & b & valid
        require(only.sum() == t["valid"]["a_only"] > 0 and roi.sum() == t["valid"]["b"] > 0, sid)
        target = lut[raw[roi]]
        for i, (sa, sb) in enumerate(PAIRS):
            pair = folder / f"pair-{i}"
            log = read(pair / "run.json")
            require((log["protocol"], log["sample_id"], log["pct"], log["seed_a"], log["seed_b"]) ==
                    (digest, sid, t["pct"], sa, sb), pair)
            paths = [pair / "edit-a.label", pair / "a-then-b.label", runs / t["direct"][i]["path"]]
            for p, h in zip(paths, [log["a_sha256"], log["ab_sha256"], t["direct"][i]["sha256"]]):
                require(le.sha256(p) == h, p)
            first, after, direct = map(le.load_label, paths)
            require(np.array_equal(raw[~a], first[~a]) and np.array_equal(raw[~b], direct[~b]), pair)
            dm, do, di, du = scores(target, lut[direct[roi]])
            sm, so, si, su = scores(target, lut[after[roi]])
            protected = int(np.count_nonzero((first != after) & only))
            outside = int(np.count_nonzero((raw != after) & ~(a | b)))
            changed = int(np.count_nonzero(lut[first[overlap]] != lut[after[overlap]]))
            yield dict(sample_id=sid, split="08-validation", block=t["spatial_block"], scene=t["scene_type"],
                       overlap_pct=t["pct"], seed_a=sa, seed_b=sb, valid_b=int(roi.sum()),
                       direct_miou=dm, sequential_miou=sm, delta_pp=100*(sm-dm),
                       direct_occ=do, sequential_occ=so, protected_changed=protected,
                       protected_valid=int(only.sum()), protected_rate=protected/int(only.sum()),
                       outside_union_raw=outside, outside_b_second_raw=int(np.count_nonzero((first != after) & ~b)),
                       overlap_changed=changed, overlap_valid=int(overlap.sum()),
                       overwrite_rate=changed/int(overlap.sum()) if overlap.any() else None,
                       direct_intersection=di, direct_union=du, sequential_intersection=si, sequential_union=su,
                       replay_equal=log["sc4_replay_identical"], seconds=log["seconds"], peak_bytes=log["peak_bytes"],
                       condition=t["condition"], invalid=t["invalid"], mask_a=str((folder/"mask-a.npy").relative_to(runs)),
                       mask_b=str((folder/"mask-b.npy").relative_to(runs)), edit_a=str(paths[0].relative_to(runs)),
                       a_then_b=str(paths[1].relative_to(runs)), direct_b=t["direct"][i]["path"],
                       edit_a_sha256=log["a_sha256"], a_then_b_sha256=log["ab_sha256"],
                       direct_b_sha256=t["direct"][i]["sha256"],
                       failure="protection" if protected or outside or np.any(first[~b] != after[~b]) else "")
        if k % 12 == 11:
            print(f"SC-5: {k+1}/96", flush=True)


def summarize(rows):
    windows = []
    ids = sorted({r["sample_id"] for r in rows})
    require(len(ids) == 24 and len(rows) == 288, "incomplete pairs")
    for sid in ids:
        for level in LEVELS:
            group = [r for r in rows if (r["sample_id"], r["overlap_pct"]) == (sid, level)]
            require(sorted([[r["seed_a"], r["seed_b"]] for r in group]) == PAIRS, sid)
            means = {key: float(np.mean([r[key] for r in group])) for key in
                     ("direct_miou", "sequential_miou", "delta_pp", "direct_occ", "sequential_occ", "protected_rate")}
            if not level:
                zero = means["delta_pp"]
            windows.append(dict(sample_id=sid, block=group[0]["block"], scene=group[0]["scene"],
                                overlap_pct=level, vs_adjacent_pp=means["delta_pp"]-zero, **means))
    summary = []
    blocks = sorted({r["block"] for r in windows})
    require(len(blocks) == 12, "block count")
    draws = np.random.default_rng(2024).integers(0, 12, (10000, 12))
    for level in LEVELS:
        g = [w for w in windows if w["overlap_pct"] == level]
        values = {}
        for key in ("delta_pp", "vs_adjacent_pp"):
            by_block = [[w[key] for w in g if w["block"] == b] for b in blocks]
            require(all(len(x) == 2 for x in by_block), "unbalanced blocks")
            means = np.mean(by_block, axis=1)
            values[key] = float(means.mean())
            values[key+"_ci95"] = np.quantile(means[draws].mean(axis=1), [.025, .975]).tolist()
        summary.append(dict(overlap_pct=level, windows=len(g), pairs=len(g)*3,
                            direct_miou=float(np.mean([w["direct_miou"] for w in g])),
                            sequential_miou=float(np.mean([w["sequential_miou"] for w in g])),
                            worse_windows=sum(w["delta_pp"] < 0 for w in g),
                            by_scene_pp={s: float(np.mean([w["delta_pp"] for w in g if w["scene"] == s]))
                                         for s in ("road", "building", "mixed")}, **values))
    return windows, summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", type=Path, required=True)
    ws = p.parse_args().workspace.resolve()
    sys.path.insert(0, str(ws / "SemCity-repro/repro/scripts"))
    rows = list(evaluate(ws))
    windows, levels = summarize(rows)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    table(HERE / "metrics.csv", rows)
    table(out / "per-window.csv", windows)
    report = dict(levels=levels, blocks=12, bootstrap_draws=10000, bootstrap_seed=2024,
                  matched_replays=sum(r["replay_equal"] is True for r in rows),
                  replay_mismatches=sum(r["replay_equal"] is False for r in rows),
                  peak_bytes=max(r["peak_bytes"] for r in rows),
                  **{k:sum(r[k] for r in rows) for k in
                     ("seconds", "protected_changed", "protected_valid", "outside_union_raw", "outside_b_second_raw")})
    (out / "sc5.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report))
    require(not report["outside_union_raw"] and not report["outside_b_second_raw"], "protection violation")


if __name__ == "__main__":
    main()

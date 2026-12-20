"""Post-hoc paired diagnostics on SC-5 raw volumes; no further model calls."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import yaml

from inventory import HERE, YAML, check

GRID = (256, 256, 32)
CASES = ("08-000545", "08-002935", "08-001210")


def csv_rows(name):
    with (HERE / name).open(newline="") as f:
        return list(csv.DictReader(f))


def raw(path, digest):
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == digest, path)
    return np.frombuffer(data, dtype="<u2").reshape(GRID)


def region(bounds):
    m = np.zeros(GRID, bool)
    m[tuple(slice(lo, hi) for lo, hi in bounds)] = True
    return m


def evaluate(ws):
    cfg = yaml.safe_load(YAML.read_text())
    lut = np.full(65536, 255, dtype=np.uint8)
    for k, v in cfg["learning_map"].items():
        lut[k] = v
    data, runs = ws / "data/dataset/sequences", ws / "SemCity-repro/repro/runs"
    protocol = json.loads((HERE / "config/overlap.json").read_text())
    plan = {(t["sample_id"], t["pct"]): t for t in protocol["tasks"]}
    pairs, examples = [], {}
    for r in csv_rows("metrics.csv"):
        sid, pct = r["sample_id"], int(r["overlap_pct"])
        t = plan[sid, pct]
        a, b = region(t["a"]), region(t["b"])
        # One fixed quarter of B that no placement of A can touch, including 75%.
        far = b & ~region(plan[sid, 75]["a"])
        check(far.sum() == 8*20*32 and not np.any(a & far), sid)
        packed = (data / r["invalid"]).read_bytes()
        check(hashlib.sha256(packed).hexdigest() == t["invalid_sha256"], sid)
        valid = np.unpackbits(np.frombuffer(packed, np.uint8)).reshape(GRID) == 0
        roi, distal = b & valid, far & valid
        check(roi.sum() == int(r["valid_b"]) and distal.any(), sid)
        gt = raw(data / r["condition"], t["condition_sha256"])
        first, direct, seq = [raw(runs / r[k], r[k + "_sha256"])
                              for k in ("edit_a", "direct_b", "a_then_b")]
        check(np.array_equal(first[~a], gt[~a]) and np.array_equal(seq[~b], first[~b])
              and np.array_equal(direct[~b], gt[~b]), sid)
        y, d, s = [lut[v[roi]] for v in (gt, direct, seq)]
        check(max(y.max(), d.max(), s.max()) < 20, sid)
        # Rebuild per-class counts without the confusion-matrix implementation.
        for pred, arm in ((d, "direct"), (s, "sequential")):
            inter = [int(((pred == k) & (y == k)).sum()) for k in range(1, 20)]
            union = [int(((pred == k) | (y == k)).sum()) for k in range(1, 20)]
            check(inter == json.loads(r[arm+"_intersection"]) and union == json.loads(r[arm+"_union"]), sid)
        changed = d != s
        occupancy = (d == 0) != (s == 0)
        lost, gained = (d == y) & changed, (s == y) & changed
        base = {k: r[k] for k in ("sample_id", "block", "scene", "seed_a", "seed_b")}
        pairs.append(dict(**base, overlap_pct=pct, valid_b=y.size, different=int(changed.sum()),
                          occupancy_flip=int(occupancy.sum()), nonempty_switch=int((changed & ~occupancy).sum()),
                          lost_correct=int(lost.sum()), gained_correct=int(gained.sum()),
                          both_wrong_diff=int((changed & ~lost & ~gained).sum()),
                          far_valid=int(distal.sum()), far_different=int(changed[distal[roi]].sum())))
        if sid in CASES and pct == 50 and r["seed_a"] == "0":
            examples[sid] = (r, t, valid, [lut[v] for v in (gt, first, direct, seq)])
    return pairs, examples, cfg


def aggregate(pairs):
    out = []
    for pct in (0, 25, 50, 75):
        g = [r for r in pairs if r["overlap_pct"] == pct]
        check(len(g) == 72 and len({r["sample_id"] for r in g}) == 24, pct)
        total = {k: sum(r[k] for r in g) for k in
                 ("valid_b", "different", "occupancy_flip", "nonempty_switch",
                  "lost_correct", "gained_correct", "both_wrong_diff", "far_valid", "far_different")}
        # All windows have exactly three seed pairs, so these are equal-window means.
        out.append(dict(overlap_pct=pct, **total,
                        differing_pairs=sum(r["different"] > 0 for r in g),
                        far_differing_pairs=sum(r["far_different"] > 0 for r in g),
                        mean_rate=mean(r["different"]/r["valid_b"] for r in g),
                        mean_far_rate=mean(r["far_different"]/r["far_valid"] for r in g)))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", type=Path, required=True)
    args = p.parse_args()
    pairs, examples, cfg = evaluate(args.workspace.resolve())
    check(len(pairs) == 288 and len(examples) == 3, "incomplete study")
    with (HERE / "results/sc5-disagreement.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(pairs)
    summary = aggregate(pairs)
    (HERE / "results/sc5-disagreement.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

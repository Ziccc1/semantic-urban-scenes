"""Offline, CPU-only cross-check of the handoff tables; no raw volumes needed."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parents[1]


def rows(name):
    with (HERE / name).open(newline="") as f:
        return list(csv.DictReader(f))


def check(ok, what):
    if not ok:
        raise ValueError(what)


def miou(row, arm):
    tp, union = [json.loads(row[f"{arm}_{suffix}"]) for suffix in ("intersection", "union")]
    check(len(tp) == len(union) == 19 and all(0 <= x <= y for x, y in zip(tp, union)), arm)
    score = mean(x/y for x, y in zip(tp, union) if y)
    check(math.isclose(float(row[arm+"_miou"]), score), arm)
    return score


def main():
    protocol = json.loads((HERE / "config/overlap.json").read_text())
    report = json.loads((HERE / "results/sc5.json").read_text())
    metrics = rows("metrics.csv")
    windows = rows("results/per-window.csv")
    plan = {(t["sample_id"], t["pct"]): t for t in protocol["tasks"]}
    check(len(plan) == len(windows) == 96 and len(metrics) == 288, "counts")
    check({(w["sample_id"], int(w["overlap_pct"])) for w in windows} == set(plan), "windows")
    for w in windows:
        group = [r for r in metrics if (r["sample_id"], r["overlap_pct"]) == (w["sample_id"], w["overlap_pct"])]
        t = plan[w["sample_id"], int(w["overlap_pct"])]
        check([[int(r["seed_a"]), int(r["seed_b"])] for r in group] == protocol["seed_pairs"], w)
        for i, r in enumerate(group):
            delta = 100 * (miou(r, "sequential") - miou(r, "direct"))
            check(math.isclose(delta, float(r["delta_pp"]), abs_tol=1e-10), r["sample_id"])
            check(r["direct_b_sha256"] == t["direct"][i]["sha256"] and not r["failure"], w)
            check(int(r["valid_b"]) == t["valid"]["b"] and
                  int(r["protected_valid"]) == t["valid"]["a_only"], w)
        check(math.isclose(mean(float(r["delta_pp"]) for r in group), float(w["delta_pp"])), w)
    for level in report["levels"]:
        vals = [float(w["delta_pp"]) for w in windows if int(w["overlap_pct"]) == level["overlap_pct"]]
        check(len(vals) == 24 and math.isclose(mean(vals), level["delta_pp"]), level)
    for k in ("protected_changed", "protected_valid", "outside_union_raw", "outside_b_second_raw"):
        check(sum(int(r[k]) for r in metrics) == report[k], k)
    manifest = rows("manifest.csv")
    check(len(manifest) == 8142, "volume count")
    for kind in ("generated", "real"):
        group = [r for r in manifest if r["kind"] == kind]
        check(len(group) == 4071 and sum(bool(r["archived_png"]) for r in group) == 815, kind)
        for n, row in enumerate(group):
            real = kind == "real"
            sample = f"08/{n:06d}" if real else f"seed-{n:04d}"
            check(row["sample_id"] == sample and row["full_png"] == f"{kind}/{n:06d}.png"
                  and bool(row["invalid_sha256"]) == real and int(row["occupied"]) > 0, sample)
            if row["archived_png"]:
                check((not real or n % 5 == 0) and (real or n < 815) and
                      int(Path(row["archived_png"]).stem) == (n//5 if real else n), sample)
    check(len({r["sha256"] for r in manifest if r["kind"] == "generated"}) == 4071, "duplicates")
    print("OK: 288 pairs, 96 window-level rows, 8142 native inventory rows")
    for name in ("config/overlap.json", "metrics.csv", "manifest.csv"):
        print(hashlib.sha256((HERE / name).read_bytes()).hexdigest(), name)


if __name__ == "__main__":
    main()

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


def diagnostics(metrics):
    pairs = rows("results/sc5-disagreement.csv")
    stats = json.loads((HERE / "results/sc5-disagreement.json").read_text())
    check(len(pairs) == len(metrics) and len(stats) == 4, "diagnostic counts")
    for a, b in zip(pairs, metrics):
        check(all(a[k] == b[k] for k in ("sample_id", "block", "scene", "overlap_pct",
                                          "seed_a", "seed_b", "valid_b")), a)
        check(0 <= int(a["far_different"]) <= int(a["different"]) <= int(a["valid_b"]), a)
        check(0 < int(a["far_valid"]) <= int(a["valid_b"]), a)
        for keys in (("occupancy_flip", "nonempty_switch"),
                     ("lost_correct", "gained_correct", "both_wrong_diff")):
            check(sum(int(a[k]) for k in keys) == int(a["different"]), a)
    for s in stats:
        group = [r for r in pairs if int(r["overlap_pct"]) == s["overlap_pct"]]
        check(len(group) == 72, s)
        for k in ("valid_b", "different", "far_valid", "far_different", "lost_correct",
                  "gained_correct", "both_wrong_diff", "occupancy_flip", "nonempty_switch"):
            check(sum(int(r[k]) for r in group) == s[k], k)
        for prefix in ("", "far_"):
            key = prefix + "different"
            denom = "far_valid" if prefix else "valid_b"
            check(sum(int(r[key]) > 0 for r in group) == s[prefix+"differing_pairs"], s)
            check(math.isclose(mean(int(r[key])/int(r[denom]) for r in group),
                               s["mean_"+prefix+"rate"]), s)


def generation(manifest):
    ledger = rows("results/images-4071.csv")
    check(len(ledger) == len(manifest), "PNG records")
    audit = json.loads((HERE / "results/pixel-audit.json").read_text())
    check(audit["ledger_sha256"] == hashlib.sha256((HERE / "results/images-4071.csv").read_bytes()).hexdigest(),
          "pixel audit ledger")
    for kind in ("generated", "real"):
        unique = {p["png_sha256"] for p in ledger if p["png"].startswith(kind+"/")}
        check(audit[kind]["decoded"] == 4071 and not audit[kind]["flat"] and
              audit[kind]["distinct_pngs"] == len(unique) == 4071, kind)
    for row, png in zip(manifest, ledger):
        check((row["sample_id"], row["sha256"], row["full_png"]) ==
              (png["sample_id"], png["label_sha256"], png["png"]), row["sample_id"])
        check(len(bytes.fromhex(png["png_sha256"])) == 32, png["png"])
    pr = json.loads((HERE / 'results/precision-audit.json').read_text())
    check(pr['images_sha256'] == audit['ledger_sha256'] and pr['k'] == 3, 'PR ledger')
    sizes = (815, 4071)
    tests = {(r['generated'], r['real']): r for r in pr['comparisons']}
    check(len(pr['comparisons']) == 4 and set(tests) == {(n, m) for n in sizes for m in sizes}, 'PR grid')
    for (n, m), r in tests.items():
        for key, denom in [('precision', n), ('recall', m)]:
            check(0 <= r[key] <= 1 and math.isclose(r[key], r[key+'_hits']/denom), key)
    for filename, n in (("metrics-815-replay.json", 815), ("metrics-4071.json", 4071)):
        report = json.loads((HERE / "results" / filename).read_text())
        check(report["samples_per_set"] == n and report["torch_fidelity"] == "0.4.0", filename)
        for key, name in (("manifest", "manifest.csv"), ("images", "results/images-4071.csv")):
            check(report[key+"_sha256"] == hashlib.sha256((HERE / name).read_bytes()).hexdigest(), key)
        check(report["options"]["kid_subsets"] == 100 and report["options"]["kid_subset_size"] == 815,
              "KID settings")
        for key in ('precision', 'recall'):
            check(math.isclose(report['metrics'][key], tests[n, n][key], abs_tol=1e-7), filename)
        for key in ("frechet_inception_distance", "inception_score_mean", "precision",
                    "recall", "kernel_inception_distance_mean"):
            check(math.isfinite(report["metrics"][key]), key)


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
    diagnostics(metrics)
    generation(manifest)
    print("OK: 288 pairs, 96 window-level rows, 8142 volumes and PNGs; 815 replay + 4071 full scores")
    for name in ("config/overlap.json", "metrics.csv", "manifest.csv"):
        print(hashlib.sha256((HERE / name).read_bytes()).hexdigest(), name)


if __name__ == "__main__":
    main()

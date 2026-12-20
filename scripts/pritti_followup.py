"""Freeze the predeclared PrITTI pairs and the unprocessed part of the 537-window list."""
import argparse
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path

from audit_course_results import ROOT, PR, read, check, measure

MODES = ("display_only", "feedback")


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def table(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def prepare(root):
    base = read(PR / "screen-100.json")["cases"]
    extended = read(PR / "screen-extended.json")
    all_cases = extended["cases"]
    check(len(base) == 100 and len(all_cases) == 537 and all_cases[:100] == base, "screen prefix")
    check(len({c["id"] for c in all_cases}) == 537, "duplicate window")
    check(extended["seed_for_selection"] == 208, "selection")
    for item in base:
        result = read(PR / "screen" / item["id"] / "screen.json")
        check(result["sample_id"] == item["id"] and
              len(result["candidates"]) == (9 if result["triggered"] else 0), item["id"])
    primary = read(PR / "rollout-first.json")["cases"] + read(PR / "rollout-additional.json")["cases"]
    repeats = read(PR / "rollout-repeat.json")["cases"]
    ids = {row["id"]: row["features"] for row in primary}
    check(len(ids) == len(primary) == 40 and all(row["seeds"] == [0] for row in primary), "main cohort")
    check(len({row["id"] for row in repeats}) == len(repeats) == 12 and
          all(row["seeds"] == [73, 314] and ids[row["id"]] == row["features"] for row in repeats), "extra seeds")
    for case in all_cases + primary + repeats:
        for filename in ("objects_vector.gz", "ground_raster.gz"):
            check((ROOT / case["features"] / filename).stat().st_size > 0, case["id"])
    check((ROOT / "outputs/pritti-road-repair/model/road_unet.pt").stat().st_size > 0, "U-Net")
    root.mkdir(parents=True, exist_ok=False)
    history = []
    for title, cases in [("primary", primary), ("repeats", repeats)]:
        save(root / (title + ".json"), dict(task="rollout", steps=5, strategies=MODES,
                                               pair_conditions=True, cases=cases))
        for case in cases:
            for seed in case["seeds"]:
                a, b = [read(PR/"rollouts"/case["id"]/f"{mode}-{seed}"/"summary.json")["steps"][0]
                        for mode in MODES]
                history.append(dict(sample=case["id"], seed=seed, cohort=title,
                                    same_parent=a["parent_latent"] == b["parent_latent"],
                                    same_condition=a["condition"] == b["condition"],
                                    display_only=a["condition"], feedback=b["condition"]))
    table(root/"historical_pairs.csv", history)
    for title in ("primary", "repeats"):
        print(title, "historical matches", sum(x["same_condition"] for x in history if x["cohort"] == title))
    remaining = [dict(x, seed=0, score_candidates=True) for x in all_cases[100:]]
    save(root/"screen-437.json", dict(extended, cases=remaining))
    print("screen prefix verified, queued", len(remaining), "new windows")


def audit_history(root):
    # Never mix the post hoc archival subset with prospectively paired outputs.
    records = []
    for name in ("primary", "repeats"):
        subset = []
        for case in read(root/(name+".json"))["cases"]:
            for seed in case["seeds"]:
                dirs = [PR/"rollouts"/case["id"]/f"{m}-{seed}" for m in MODES]
                a, b = [read(p/"summary.json")["steps"] for p in dirs]
                first_write = next((s["step"] for s in b if s.get("feedback",{}).get("accepted")), None)
                boundary = first_write or max(len(a),len(b))
                mismatch = next((i+1 for i in range(boundary) if i >= min(len(a), len(b)) or any(
                    a[i].get(k) != b[i].get(k) for k in ("parent_latent","condition","status","diffusion_calls"))),None)
                records.append(dict(cohort=name, sample=case["id"], seed=seed,
                                    first_write=first_write, mismatch_step=mismatch,
                                    full_match_before_intervention=mismatch is None))
                if mismatch is None:
                    subset.append(dict(case, seeds=[seed]))
        audit_pairs(root, "historical-"+name, subset, PR/"rollouts")
    table(root/"historical_preintervention.csv", records)


def audit_pairs(root, title, cases=None, archive=None):
    import numpy as np
    results, events, matched = [], [], []
    for case in read(root/(title+".json"))["cases"] if cases is None else cases:
        for seed in case["seeds"]:
            key = case["id"]
            paths = [(archive or root/"rollouts")/key/f"{mode}-{seed}" for mode in MODES]
            summaries = [read(p/"summary.json") for p in paths]
            measurements = [measure(p, key, mode, seed, 5) for mode, p in zip(MODES, paths)]
            a, b = [v["steps"] for v in summaries]
            # Same draw through the first accepted intervention, including any retries.
            writes = measurements[1]["written"]
            boundary = writes[0] if writes else len(a)
            check(writes or len(a) == len(b), (key, seed, "different stopping step before intervention"))
            for i in range(boundary):
                check(a[i]["parent_latent"] == b[i]["parent_latent"] and
                      a[i]["condition"] == b[i]["condition"] and a[i]["status"] == b[i]["status"] and
                      a[i]["diffusion_calls"] == b[i]["diffusion_calls"], (key, seed, i, "not matched"))
                for j in range(a[i]["diffusion_calls"]):
                    folders = [p/f"step-{i+1:02d}"/f"attempt-{j}" for p in paths]
                    x, y = [read(folder/"input.json") for folder in folders]
                    if x != y:
                        # inpaint() converts the initial DDPM config to RePaint before
                        # sampling. Accept this transition only for identical output bytes.
                        sx, sy = x.pop("scheduler"), y.pop("scheduler")
                        if sx["_class_name"] == "DDPMScheduler":
                            sx.update(_class_name="RePaintScheduler", _use_default_values=["eta"], eta=0.0)
                        check(i == j == 0 and x == y and sx == sy and
                              (folders[0]/"latent.pt").read_bytes() == (folders[1]/"latent.pt").read_bytes(),
                              (key, seed, i, j, "input or candidate differs"))
            if writes:
                # Compare only the same target cells at the first intervention.
                # A rejected or absent next step has no observable retention.
                targets = []
                for p in paths:
                    with np.load(p/f"step-{boundary:02d}"/"roads.npz") as z:
                        targets.append(np.isfinite(z["adopted"][:128]) & ~np.isfinite(z["original"][:128]))
                check(np.array_equal(*targets), (key, seed, "repair masks differ before intervention"))
                count = int(targets[0].sum())
                row = dict(sample=key, seed=seed, step=boundary, targets=count)
                for mode, p, stats in zip(MODES, paths, measurements):
                    row[mode] = None
                    if boundary < stats["steps"] and count:
                        with np.load(p/f"step-{boundary+1:02d}"/"roads.npz") as z:
                            row[mode] = int((np.isfinite(z["original"][128:]) & targets[0]).sum())
                row["paired_observation"] = all(row[m] is not None for m in MODES)
                row["delta_pp"] = 100*(row["feedback"]-row["display_only"])/count if row["paired_observation"] else None
                matched.append(row)
            for mode, path, stats, summary in zip(MODES, paths, measurements, summaries):
                results.append(dict(sample=key, seed=seed, strategy=mode, first_condition=stats["first_condition"],
                                    steps=stats["steps"], plane_x=stats["plane_x"], height_x=stats["height_x"],
                                    calls=stats["calls"], writes=len(stats["written"]),
                                    generated_224=stats["steps"]==5, plane_224=stats["plane_x"]==224,
                                    height_224=stats["height_x"]==224, status=summary["status"]))
                for s in summary["steps"]:
                    if not s.get("repair", {}).get("adopted"):
                        continue
                    n = s["step"]
                    with np.load(path/f"step-{n:02d}"/"roads.npz") as grid:
                        mask = np.isfinite(grid["adopted"][:128]) & ~np.isfinite(grid["original"][:128])
                    targets = int(mask.sum())
                    kept = None
                    if n < stats["steps"] and targets:
                        with np.load(path/f"step-{n+1:02d}"/"roads.npz") as grid:
                            kept = int((np.isfinite(grid["original"][128:]) & mask).sum())
                    events.append(dict(sample=key, seed=seed, strategy=mode, step=n,
                                       written=n in stats["written"], targets=targets, kept=kept,
                                       retention=kept/targets if kept is not None else None))
    table(root/(title+"-pairs.csv"), results)
    table(root/(title+"-retention.csv"), events)
    compact = {}
    for mode in MODES:
        selected = [x for x in results if x["strategy"] == mode]
        observed = [e for e in events if e["strategy"] == mode and e["kept"] is not None]
        compact[mode] = dict(n=len(selected), **{k:sum(x[k] for x in selected)
                          for k in ("generated_224","plane_224","height_224","calls","writes")},
                          observable_repairs=len(observed), kept=sum(e["kept"] for e in observed),
                          targets=sum(e["targets"] for e in observed))
    table(root/(title+"-matched-retention.csv"), matched)
    tracked = [r for r in matched if r["paired_observation"]]
    compact["first_write"] = dict(pairs_with_write=len(matched), observable_pairs=len(tracked),
                                  targets=sum(r["targets"] for r in tracked),
                                  **{mode:sum(r[mode] for r in tracked) for mode in MODES})
    save(root/(title+"-summary.json"), compact)
    print(json.dumps(compact))


def audit_pilot(root):
    records = []
    for p in sorted((root/"samples_cache").glob("*/*/ground_raster.gz"), key=lambda x:int(x.parent.name)):
        files = [p, p.with_name("objects_vector.gz")]
        record = dict(id=int(p.parent.name), label=p.parent.parent.name, directory=p.parent.relative_to(root).as_posix())
        for path in files:
            data = path.read_bytes()
            raw = gzip.decompress(data)
            check(len(raw) > 0, path)
            record[path.stem+"_payload_sha256"] = hashlib.sha256(raw).hexdigest()
            record[path.stem+"_bytes"] = len(data)
            record[path.stem+"_sha256"] = hashlib.sha256(data).hexdigest()
        records.append(record)
    check([r["id"] for r in records] == list(range(100)), "pilot IDs")
    check(len({(r["ground_raster_payload_sha256"],r["objects_vector_payload_sha256"]) for r in records})==100,"duplicate file pair")
    log = (root/"run.log").read_text(encoding="utf-8",errors="replace")
    seconds = float(re.findall(r"Generated 100 samples in ([0-9.]+) seconds", log)[-1])
    table(root/"samples.csv", records)
    metrics = dict(count=len(records), seconds=seconds, seconds_per_saved_sample=seconds/100,
                   bytes=sum(r["ground_raster_bytes"]+r["objects_vector_bytes"] for r in records),
                   classes={c:sum(r["label"]==c for r in records) for c in ("low","medium","high")})
    save(root/"pilot-summary.json", metrics)
    print(json.dumps(metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["prepare", "primary", "repeats", "pilot", "history"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.operation == "prepare":
        prepare(args.root)
    elif args.operation == "history":
        audit_history(args.root)
    elif args.operation == "pilot":
        audit_pilot(args.root)
    else:
        audit_pairs(args.root, args.operation)

"""Check archived evaluation tables. No GPU, model weights or scene data required."""
import csv
import json
import random
from pathlib import Path


BASE = Path(__file__).resolve().parent
GEN = BASE / "generation"
RUN = BASE / "rollout"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(name):
    with (RUN / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(ok, description):
    if not ok:
        raise ValueError(description)


def generation():
    spec = read(GEN / "protocol.json")
    check((spec["size"], spec["batch"], spec["steps"], spec["model"], spec["guidance"])
          == (50000, 96, 250, "ldm_b", 1.0), "generation protocol")
    ids = read(GEN / "samples-ids.json")
    refs = read(GEN / "ref-ids.json")
    check(ids == random.Random(0).sample(range(50000), 1000), "generated IDs or order")
    check(len(refs) == len(set(refs)) == 1000 and all("/train/" in x for x in refs),
          "reference IDs")
    check(read(GEN / "verified.json")["count"] == len(ids), "BEV count")
    scores = read(GEN / "scores.json")
    check({k: round(v, 4) for k, v in scores.items()} == {
        "FID": 81.4111, "sFID": 165.9954, "Inception Score": 3.8172,
        "Precision": 0.665, "Recall": 0.409}, "published metric values")
    print("OK: generation protocol, 1,000 generated and 1,000 reference IDs, reported scores")


def rollout():
    plan = read(RUN / "primary.json")
    cases = {x["id"] for x in plan["cases"]}
    arms = ("display_only", "feedback")
    check(plan["pair_conditions"] and plan["steps"] == 5 and tuple(plan["strategies"]) == arms
          and len(cases) == len(plan["cases"]) == 40
          and all(x["seeds"] == [0] for x in plan["cases"]), "paired cohort")
    rows = table("primary-pairs.csv")
    pairs = {(r["sample"], r["strategy"]): r for r in rows}
    check(len(rows) == 80 and set(pairs) == {(s, a) for s in cases for a in arms}, "missing pairs")
    for sample in cases:
        conditions = {pairs[sample, a]["first_condition"] for a in arms}
        check(len(conditions) == 1 and all(conditions), f"initial condition: {sample}")

    events = table("primary-retention.csv")
    first = table("primary-matched-retention.csv")
    matched = [r for r in first if r["paired_observation"] == "True"]
    written = {s for s in cases if int(pairs[s, "feedback"]["writes"])}
    check(len(first) == len(written) == 3 and {r["sample"] for r in first} == written,
          "first write records")
    for r in first:
        for arm in arms:
            event, = [e for e in events if e["sample"] == r["sample"] and
                      e["strategy"] == arm and e["step"] == r["step"]]
            check(event["targets"] == r["targets"] and event["kept"] == r[arm] and
                  (event["written"] == "True") == (arm == "feedback") and
                  bool(r[arm]) == (r["paired_observation"] == "True"), "matched retention")

    result = {}
    for arm in arms:
        group = [pairs[s, arm] for s in cases]
        for row in group:
            full = int(row["steps"]) == 5
            plane, height = float(row["plane_x"]), float(row["height_x"])
            check(row["seed"] == "0" and height <= plane <= 64 + int(row["steps"]) * 32
                  and (row["status"] == "complete") == full, "trajectory: " + row["sample"])
            for field, value in [("generated_224", full), ("plane_224", plane >= 224),
                                 ("height_224", height >= 224)]:
                check(row[field] == str(value), field + ": " + row["sample"])
        observed = [r for r in events if r["strategy"] == arm and r["kept"]]
        result[arm] = dict(n=len(group),
            **{k: sum(r[k] == "True" for r in group)
               for k in ("generated_224", "plane_224", "height_224")},
            calls=sum(int(r["calls"]) for r in group), writes=sum(int(r["writes"]) for r in group),
            observable_repairs=len(observed), kept=sum(int(e["kept"]) for e in observed),
            targets=sum(int(e["targets"]) for e in observed))
    result["first_write"] = dict(pairs_with_write=len(first), observable_pairs=len(matched),
        targets=sum(int(r["targets"]) for r in matched),
        **{a: sum(int(r[a]) for r in matched) for a in arms})
    check(result == read(RUN / "primary-summary.json"), "rollout summary")
    print("OK: 40 matched starts, reachability flags, calls, writes and retention")


if __name__ == "__main__":
    generation()
    rollout()

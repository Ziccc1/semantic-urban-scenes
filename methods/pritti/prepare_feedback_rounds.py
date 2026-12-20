"""Freeze paired rollout cohorts and continue a fixed-order screening manifest."""
import argparse
import json
from pathlib import Path


def save(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def rollouts(args):
    cohort = json.loads(args.cases.read_text(encoding="utf-8"))
    references = {row["id"]: row for row in json.loads(args.references.read_text(encoding="utf-8"))}
    rows = cohort["cases"]
    groups = {kind: [row for row in rows if row["road_type_hint"] == kind]
              for kind in ("straight", "curve", "junction")}
    controls = [row for row in rows if row["road_type_hint"] == "possible_end"
                and references[row["id"]]["status"] == "valid" and references[row["id"]]["road_cells"] == 0]
    first = [*groups["straight"][:8], *groups["curve"][:8], *groups["junction"][:7], *controls[:1]]
    first_ids = {row["id"] for row in first}
    additional = [row for group in groups.values() for row in group if row["id"] not in first_ids]
    additional.extend(controls[1:])
    if args.reserve:
        reserve = json.loads(args.reserve.read_text(encoding="utf-8"))["cases"]
        seen = {row["id"] for row in rows}
        kinds = ("straight", "curve", "junction")
        separate = {kind: [row for row in reserve if row["road_type_hint"] == kind and row["id"] not in seen]
                    for kind in kinds}
        for group in zip(*(separate[kind] for kind in kinds)):
            if len(first) + len(additional) >= 40:
                break
            additional.extend(group[:40 - len(first) - len(additional)])
    repeats = [row for group in groups.values() for row in group[:4]]
    long_runs = [*groups["straight"][:2], groups["curve"][0], groups["junction"][0]]
    args.output.mkdir(parents=True, exist_ok=True)
    for name, cases, steps, seeds in (("rollout-first", first, 5, [0]), ("rollout-additional", additional, 5, [0]),
                                      ("rollout-repeat", repeats, 5, [73, 314]),
                                      ("rollout-long", long_runs, 10, [0])):
        save(args.output / f"{name}.json", {**cohort, "steps": steps, "cases": [{**row, "seeds": seeds} for row in cases]})
        print(f"{name}: {len(cases)} starts, {steps} steps, {len(seeds)} seeds")


def screen(args):
    manifest = json.loads(args.cases.read_text(encoding="utf-8"))
    first = json.loads(args.first.read_text(encoding="utf-8"))
    results = [json.loads((args.results / case["id"] / "screen.json").read_text(encoding="utf-8"))
               for case in first["cases"]]
    first_ids = {row["id"] for row in first["cases"]}
    if [row["id"] for row in manifest["cases"][:len(results)]] != [row["id"] for row in first["cases"]]:
        raise ValueError("The extended screening manifest must keep the original order and prefix")
    triggered = sum(result["triggered"] for result in results)
    rate = triggered / len(results)
    save(args.output, {**manifest, "max_triggers": args.target, "preflight": {
        "windows": len(results), "triggers": triggered, "rate": rate,
        "projected_windows": round(args.target / rate) if rate else None,
    }, "cases": [{**row, "score_candidates": True} for row in manifest["cases"]]})
    print(f"{triggered}/{len(first_ids)} triggered in preflight, followup will stop at {args.target} triggers")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("rollouts")
    command.add_argument("cases", type=Path)
    command.add_argument("references", type=Path)
    command.add_argument("output", type=Path)
    command.add_argument("--reserve", type=Path)
    command.set_defaults(run=rollouts)
    command = commands.add_parser("screen")
    command.add_argument("cases", type=Path)
    command.add_argument("first", type=Path)
    command.add_argument("results", type=Path)
    command.add_argument("output", type=Path)
    command.add_argument("--target", type=int, default=150)
    command.set_defaults(run=screen)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

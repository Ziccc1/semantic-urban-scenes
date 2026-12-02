"""Screen cached PrITTI frames in batches and repair only triggered frames."""

import argparse
import csv
import json
import os
from pathlib import Path
import random
import subprocess
from tempfile import mkdtemp


def write_state(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def collect(run, inputs, strategy, steps, expected):
    found = {}
    for record in sorted(run.glob("visualizations/seed_0/scene_*_step_1/record.json")):
        first = json.loads(record.read_text(encoding="utf-8"))
        sample = Path(first["sample"]).relative_to(inputs).as_posix()
        if sample not in expected or sample in found:
            raise ValueError(f"Unexpected or duplicate record: {record}")
        step_records = []
        for step in range(1, steps + 1):
            stage = record.parent.with_name(record.parent.name.rsplit("_", 1)[0] + f"_{step}")
            path = stage / "record.json"
            if not all((stage / name).is_file() for name in ("record.json", "layout.npy", "road.npz", "adopted_latent.pt")):
                break
            row = json.loads(path.read_text(encoding="utf-8"))
            if row["strategy"] != strategy or row["step"] != step or row["sample"] != first["sample"]:
                raise ValueError(f"Inconsistent experiment record: {path}")
            step_records.append(row)
        if len(step_records) == steps:
            found[sample] = {"directory": str(record.parent.parent), "steps": step_records}
    return found


def execute(script, latents, out, samples, strategy, steps, state, state_path, phase, seeds):
    attempt = Path(mkdtemp(prefix=f"{phase}-", dir=out / "attempts"))
    inputs = attempt / "inputs"
    for sample in samples:
        path = inputs / sample / "lvae_latent.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(latents / sample / path.name)
    run = attempt / "outputs"
    env = os.environ.copy()
    env.pop("PRITTI_ABC_PREVIOUS_SCREEN", None)
    env["PRITTI_CANDIDATE_SEEDS"] = str(seeds)
    print(f"{phase}: starting {len(samples)} samples; live log: {attempt / 'run.log'}", flush=True)
    with (attempt / "run.log").open("w", encoding="utf-8") as log:
        process = subprocess.run(
            ["bash", str(script), "batch-item", strategy, str(inputs), str(steps), str(run), str(len(samples))],
            stdout=log, stderr=subprocess.STDOUT, env=env, check=False,
        )
    found = collect(run, inputs, strategy, steps, set(samples))
    for sample in samples:
        entry = state["samples"][sample]
        entry[phase] = ({"status": "done", **found[sample]} if sample in found else
                        {"status": "failed", "log": str(attempt / "run.log"), "exit_code": process.returncode})
    write_state(state_path, state)
    print(f"{phase}: {len(found)}/{len(samples)} complete, log: {attempt / 'run.log'}", flush=True)


def summarize(out, state):
    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample", "screen_status", "screen_crossing_columns", "screen_gap_m", "repair_status",
                         "step", "first_gap_m", "selected_gap_m", "selected_height_p95_m",
                         "selected", "calls", "evidence_directory_or_failure_log"])
        for sample, entry in state["samples"].items():
            screen, repair = entry.get("screen", {}), entry.get("repair", {})
            metrics = screen["steps"][0]["final"] if screen.get("status") == "done" else {}
            for step in repair.get("steps") or [{}]:
                writer.writerow([
                    sample, screen.get("status", "pending"), metrics.get("crossing_columns"),
                    metrics.get("longest_missing_run_m"), repair.get("status", "pending"),
                    step.get("step"), step.get("first", {}).get("longest_missing_run_m"),
                    step.get("final", {}).get("longest_missing_run_m"),
                    step.get("final", {}).get("road_height_p95_m"), step.get("selected"), step.get("calls"),
                    repair.get("directory") or repair.get("log") or screen.get("directory") or screen.get("log"),
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--chunk", type=int, default=10)
    parser.add_argument("--phase", choices=("screen", "repair", "all"), default="all")
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    if min(args.limit, args.chunk, args.seeds) < 1:
        parser.error("limit, chunk and seeds must be positive")
    script = Path(__file__).resolve().with_name("run_abc.sh")
    latents = script.parents[2] / "outputs/pritti-outpaint/val-latents-fixed/latent_cache"
    available = sorted(p.parent.relative_to(latents).as_posix() for p in latents.glob("*/val/*/lvae_latent.gz"))
    if not available:
        parser.error(f"No validation latent caches at {latents}")
    random.Random(0).shuffle(available)
    out = args.out.resolve()
    (out / "attempts").mkdir(parents=True, exist_ok=True)
    done = out / "state.json"
    state = json.loads(done.read_text(encoding="utf-8")) if done.exists() else {"seeds": args.seeds, "samples": {}}
    if state["seeds"] != args.seeds:
        parser.error("Use a different --out when changing the repair candidate budget")
    for sample in available[:args.limit]:
        state["samples"].setdefault(sample, {})
    write_state(done, state)
    summarize(out, state)
    pending = [s for s, v in state["samples"].items() if v.get("screen", {}).get("status") != "done"]
    if args.phase in ("screen", "all"):
        for offset in range(0, len(pending), args.chunk):
            execute(script, latents, out, pending[offset:offset + args.chunk], "A", 1, state, done, "screen", args.seeds)
            summarize(out, state)
    eligible = []
    for sample, entry in state["samples"].items():
        if entry.get("screen", {}).get("status") != "done":
            continue
        gap = entry["screen"]["steps"][0]["final"]["longest_missing_run_m"]
        if gap >= 1 and entry.get("repair", {}).get("status") != "done":
            eligible.append(sample)
        elif gap < 1:
            entry["repair"] = {"status": "not_triggered"}
    write_state(done, state)
    summarize(out, state)
    print(f"{len(eligible)} triggered samples awaiting repair", flush=True)
    if args.phase in ("repair", "all"):
        for sample in eligible:
            execute(script, latents, out, [sample], "E", 2, state, done, "repair", args.seeds)
            summarize(out, state)
    print(out / "summary.csv")


if __name__ == "__main__":
    main()

from pathlib import Path

ROOT = Path(__file__).resolve().parent

RUNS = ROOT/"runs"

def baseline(stage, seed):
    suffix = "20261126" if seed == 20261015 else f"seed{seed}"
    return RUNS / f"{stage}-{suffix}"


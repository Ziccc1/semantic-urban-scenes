"""Run an official PDD preset in an independent evidence directory."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
UPSTREAM = Path(os.environ.get("PDD_UPSTREAM", ROOT / "vendor/pdd")).resolve()
PRESETS = {
    "s1": "infer_s_1",
    "s2": "infer_s_1_to_s_2",
    "s3": "infer_s_2_to_s_3",
    "s1-extension": "infinite_s_1",
}


def sha256(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 2**20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def launch(config, seed):
    settings = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    deterministic = bool(settings.get("deterministic_algorithms", False))
    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    if deterministic:
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    sys.path.insert(0, str(UPSTREAM))
    sys.argv = ["launch.py", "-c", config, "-n", "sample"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(0)
    import launch as official

    print(f"SEED {seed}", flush=True)
    print(f"DETERMINISTIC_ALGORITHMS {deterministic}", flush=True)
    print(f"ENV Python {sys.version.split()[0]}, PyTorch {torch.__version__}, CUDA {torch.version.cuda}, "
          f"{torch.cuda.get_device_name(0)}", flush=True)
    official.main()
    torch.cuda.synchronize()
    print(f"CUDA_PEAK_ALLOCATED_MIB {torch.cuda.max_memory_allocated() / 2**20:.2f}", flush=True)
    print(f"CUDA_PEAK_RESERVED_MIB {torch.cuda.max_memory_reserved() / 2**20:.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=PRESETS)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Current-resolution split root")
    parser.add_argument("--previous-data", type=Path, help="Previous-resolution split root")
    parser.add_argument("--condition", type=Path, help="Directory with only the prior native result TXT")
    parser.add_argument("--run-dir", type=Path, required=True, help="A new directory")
    parser.add_argument("--seed", type=int, default=20261015)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--align-extension-overlap", action="store_true",
                        help="Use the fusion overlap for conditioning in the S1 two-block check")
    args = parser.parse_args()
    conditional = args.stage in {"s2", "s3"}
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if not args.data.is_dir():
        parser.error(f"Current-resolution split not found: {args.data}")
    condition_files = sorted(args.condition.rglob("*.txt")) if args.condition else []
    if conditional and (args.previous_data is None or not args.previous_data.is_dir()
                        or len(condition_files) != 1):
        parser.error("S2 and S3 require a previous-resolution split and exactly one prior result TXT.")
    if not conditional and (args.previous_data is not None or args.condition is not None):
        parser.error("S1 starts from a zero condition.")
    if args.align_extension_overlap and args.stage != "s1-extension":
        parser.error("--align-extension-overlap is only for s1-extension.")

    config = yaml.safe_load((UPSTREAM / "configs" / f"{PRESETS[args.stage]}.yaml").read_text(encoding="utf-8"))
    config.update(resume=True, resume_path=str(args.checkpoint.resolve()), generation_num=1,
                  infer_data_path=str(args.data.resolve()), num_workers=0,
                  deterministic_algorithms=args.deterministic)
    if args.stage == "s1-extension":
        config["infinity_size"] = [2, 1]
        if args.align_extension_overlap:
            config["mask_ratio"] = config["infinite_ratio"]

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    condition_hash = None
    if conditional:
        condition_dir = run_dir / "condition"
        condition_dir.mkdir()
        condition_copy = condition_dir / condition_files[0].name
        shutil.copyfile(condition_files[0], condition_copy)
        condition_hash = sha256(condition_copy)
        config.update(infer_data_source="generation", prev_scene_path=str(condition_dir),
                      quantized_infer_data_path=str(args.previous_data.resolve()))
    config_path = run_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    checkpoint_hash = sha256(args.checkpoint)
    log_path = run_dir / "run.log"
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    start = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--launch",
                                 str(config_path), str(args.seed)],
                                cwd=run_dir, env=env, stdout=log, stderr=subprocess.STDOUT)
    metrics = {
        "stage": args.stage,
        "seed": args.seed,
        "deterministic_algorithms": args.deterministic,
        "checkpoint_sha256": checkpoint_hash,
        "condition_sha256": condition_hash,
        "exit_code": result.returncode,
        "wall_time_seconds": round(time.perf_counter() - start, 2),
    }
    log = log_path.read_text(encoding="utf-8")
    for field in ("allocated", "reserved"):
        match = re.search(rf"^CUDA_PEAK_{field.upper()}_MIB ([\d.]+)", log, re.MULTILINE)
        metrics[f"torch_cuda_peak_{field}_mib"] = float(match[1]) if match else None
    output = run_dir / ("infinite_generation" if args.stage == "s1-extension" else "generated") / "sample"
    expected = {
        "s1": ("Generated/result_0.txt",),
        "s2": ("Generated/result_0_0.txt", "PrevSceneContext/prev_0_0.txt"),
        "s3": (
            "GeneratedFusion/merged_0.txt",
            "PrevSceneContextFusion/merged_0.txt",
            *(name for index in range(4) for name in (
                f"Generated/result_0_{index}.txt",
                f"PrevSceneContext/prev_0_{index}.txt",
                f"MaskedSceneContext/masked_0_{index}.txt",
            )),
        ),
        "s1-extension": ("Generated/result_0.txt", "Generated/result_1.txt", "InfiniteScene/infinity_scene_0.txt"),
    }
    metrics["missing_outputs"] = [name for name in expected[args.stage] if not (output / name).is_file()]
    report = json.dumps(metrics, indent=2)
    (run_dir / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    print(log_path)
    if result.returncode or metrics["missing_outputs"]:
        raise SystemExit(result.returncode or 1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--launch"]:
        launch(sys.argv[2], int(sys.argv[3]))
    else:
        main()

#!/usr/bin/env python3
"""Collect non-destructive stage-0 software and CUDA evidence."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "repro" / "evidence" / "stage0_environment.json"


def command(*args: str) -> dict:
    result = subprocess.run(args, cwd=ROOT, text=True, capture_output=True, check=False)
    return {"argv": list(args), "returncode": result.returncode,
            "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}


def main() -> None:
    usage = shutil.disk_usage(ROOT)
    cuda_available = torch.cuda.is_available()
    evidence = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(ROOT),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": cuda_available,
        "cuda_device_count": torch.cuda.device_count() if cuda_available else 0,
        "cuda_devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if cuda_available else [],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "disk": {"total": usage.total, "used": usage.used, "free": usage.free},
        "git_head": command("git", "rev-parse", "HEAD"),
        "git_status": command("git", "status", "--short"),
        "nvidia_smi": command("nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
                              "--format=csv,noheader"),
    }
    OUTPUT.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(OUTPUT)
    print(json.dumps({"cuda_available": cuda_available,
                      "cuda_device_count": evidence["cuda_device_count"],
                      "git_clean": evidence["git_status"]["stdout"] == ""}, indent=2))


if __name__ == "__main__":
    main()

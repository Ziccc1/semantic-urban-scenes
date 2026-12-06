"""Shared invariants for the locked SemCity reproduction."""
from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
from pathlib import Path

UPSTREAM_COMMIT = "5d317202a662df312a8db8f919ae436e5573e03b"
GRID_SHAPE = (256, 256, 32)
ROOT = Path(__file__).resolve().parents[2]


def require_locked_root() -> Path:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                            capture_output=True, text=True)
    if result.stdout.strip() != UPSTREAM_COMMIT:
        raise RuntimeError(f"Expected upstream {UPSTREAM_COMMIT}, got {result.stdout.strip()}")
    return ROOT


def configure_paths(data_root: Path, ae: Path | None = None,
                    diffusion: Path | None = None) -> None:
    os.environ["SEMCITY_SEMKITTI_ROOT"] = str(data_root.resolve())
    if ae is not None:
        os.environ["SEMCITY_AE_CHECKPOINT"] = str(ae.resolve())
    if diffusion is not None:
        os.environ["SEMCITY_DIFF_CHECKPOINT"] = str(diffusion.resolve())


def seed_all(seed: int) -> None:
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def require_cuda() -> None:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for SemCity training/sampling, but PyTorch cannot see a GPU")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


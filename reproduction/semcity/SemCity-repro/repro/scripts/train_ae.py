#!/usr/bin/env python3
"""Faithful AE training with atomic epoch-boundary exact-resume checkpoints."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import ROOT, configure_paths, require_cuda, require_locked_root, seed_all, write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50,
                        help="Safety ceiling; the paper does not report an AE epoch count")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0],
                        help="1 or 4 visible device indices; global batch remains four")
    parser.add_argument("--seed", type=int, default=2024)
    args = parser.parse_args()
    require_locked_root(); require_cuda(); configure_paths(args.data_root); seed_all(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()) and args.resume is None:
        raise RuntimeError("A fresh run requires an empty output directory")
    os.chdir(ROOT); sys.path.insert(0, str(ROOT))
    from encoding.train_ae import Trainer
    from scripts.train_ae_main import get_args
    from dataset.path_manager import SEMKITTI_DATA_PATH, SEMKITTI_YAML_PATH

    sys.argv = ["train_ae_main.py", "--dataset", "kitti", "--bs", "4",
                "--mlp_hidden_channels", "128", "--save_path", str(args.output)]
    official = get_args()
    official.data_path, official.yaml_path = SEMKITTI_DATA_PATH, SEMKITTI_YAML_PATH
    trainer = Trainer(official)
    loader_generator = torch.Generator().manual_seed(args.seed)
    trainer.train_dataloader = DataLoader(trainer.train_dataset, batch_size=4, shuffle=True,
        num_workers=args.workers, pin_memory=True, generator=loader_generator,
        persistent_workers=args.workers > 0)
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        required = {"model", "optimizer", "scheduler", "scaler", "epoch", "global_step", "rng", "loader_rng"}
        missing = required - checkpoint.keys()
        if missing: raise RuntimeError(f"Not an exact-resume checkpoint; missing {sorted(missing)}")
        trainer.model.load_state_dict(checkpoint["model"], strict=True)
        trainer.optimizer.load_state_dict(checkpoint["optimizer"])
        trainer.scheduler.load_state_dict(checkpoint["scheduler"])
        trainer.grad_scaler.load_state_dict(checkpoint["scaler"])
        trainer.start_epoch = checkpoint["epoch"]; trainer.global_step = checkpoint["global_step"]
        trainer.best_miou = checkpoint["best_miou"]
        random.setstate(checkpoint["rng"]["python"]); np.random.set_state(checkpoint["rng"]["numpy"])
        torch.set_rng_state(checkpoint["rng"]["torch"]); torch.cuda.set_rng_state_all(checkpoint["rng"]["cuda"])
        loader_generator.set_state(checkpoint["loader_rng"])
    if len(args.gpus) not in (1, 4) or len(set(args.gpus)) != len(args.gpus) or args.gpus[0] != 0:
        raise RuntimeError("AE parallelism must use GPU 0 alone or four unique GPUs beginning with 0")
    if len(args.gpus) == 4:
        trainer.model = torch.nn.DataParallel(trainer.model, device_ids=args.gpus, output_device=args.gpus[0])
    resolved = {"seed": args.seed, "epochs_ceiling": args.epochs, "workers": args.workers, "gpus": args.gpus,
                "data_root": str(args.data_root.resolve()), "official_args": vars(official),
                "quality_target_validation_miou_percent": 80.0,
                "epoch_note": "not paper-reported; select best validation checkpoint, do not claim an epoch match"}
    write_json(args.output / "resolved_config.json", resolved)
    try:
        for epoch in range(trainer.start_epoch + 1, args.epochs + 1):
            trainer.epoch = epoch
            trainer._train_model(); trainer._eval_and_save_model(); trainer.scheduler.step()
            model = trainer.model.module if isinstance(trainer.model, torch.nn.DataParallel) else trainer.model
            state = {"model": model.state_dict(), "optimizer": trainer.optimizer.state_dict(),
                "scheduler": trainer.scheduler.state_dict(), "scaler": trainer.grad_scaler.state_dict(),
                "epoch": epoch, "global_step": trainer.global_step, "best_miou": trainer.best_miou,
                "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                        "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()},
                "loader_rng": loader_generator.get_state()}
            temporary = args.output / "last.pt.tmp"; torch.save(state, temporary); os.replace(temporary, args.output / "last.pt")
            trainer.writer.flush()
            print(f"COMPLETED_EPOCH={epoch} BEST_MIOU={trainer.best_miou:.6f}", flush=True)
    finally:
        trainer.writer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

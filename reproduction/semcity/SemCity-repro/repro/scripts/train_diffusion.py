#!/usr/bin/env python3
"""Canonical single-GPU 50k-step FP32 diffusion training.

The deterministic stream preserves the official final partial batch and makes
the next batch derivable from the completed optimizer-update count.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch
from torch.utils.data._utils.collate import default_collate

from common import ROOT, configure_paths, require_cuda, require_locked_root, seed_all, write_json


class DeterministicStream:
    def __init__(self, dataset, batch_size: int, seed: int, completed_steps: int = 0):
        self.dataset=dataset; self.batch_size=batch_size; self.seed=seed; self.step=completed_steps
        self.batches_per_epoch=math.ceil(len(dataset)/batch_size)
    def __iter__(self): return self
    def __next__(self):
        epoch, batch_index=divmod(self.step,self.batches_per_epoch)
        generator=torch.Generator().manual_seed(self.seed+epoch)
        order=torch.randperm(len(self.dataset),generator=generator).tolist()
        start=batch_index*self.batch_size; indices=order[start:start+self.batch_size]
        self.step+=1
        return default_collate([self.dataset[index] for index in indices])


def resume_step(path: Path | None) -> int:
    if path is None: return 0
    stem=path.stem
    if stem.startswith("model"): return int(stem[len("model"):])
    raise ValueError("--resume must be a raw modelNNNNNN.pt checkpoint, not EMA weights")


def main() -> int:
    parser=argparse.ArgumentParser()
    parser.add_argument("--data-root",type=Path,required=True); parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--resume",type=Path); parser.add_argument("--seed",type=int,default=2024)
    parser.add_argument("--save-interval",type=int,default=1000); parser.add_argument("--log-interval",type=int,default=500)
    args=parser.parse_args(); require_locked_root(); require_cuda(); configure_paths(args.data_root); seed_all(args.seed)
    args.output.mkdir(parents=True,exist_ok=True); os.chdir(ROOT); sys.path.insert(0,str(ROOT))
    from dataset.tri_dataset_builder import TriplaneDataset
    from diffusion import logger
    from diffusion.resample import create_named_schedule_sampler
    from diffusion.script_util import create_model_and_diffusion_from_args
    from diffusion.train_util import TrainLoop
    from utils import dist_util
    from utils.parser_util import add_diffusion_training_options, add_encoding_training_options
    option_parser=argparse.ArgumentParser(); add_diffusion_training_options(option_parser); add_encoding_training_options(option_parser)
    sys.argv=["train_diffusion", "--steps","100", "--diff_lr","0.0001", "--ema_rate","0.9999",
        "--diff_n_iters","50000", "--use_fp16","false", "--mlp_hidden_channels","128"]
    cfg=option_parser.parse_args(); cfg.dataset="kitti"; cfg.data_path=str(args.data_root.resolve())
    cfg.use_fp16=False
    cfg.yaml_path=str(ROOT/"dataset/semantic-kitti.yaml"); cfg.batch_size=18; cfg.ssc_refine=False
    cfg.ssc_refine_dataset="monoscene"; cfg.triplane=True; cfg.pos=True; cfg.voxel_fea=False
    cfg.diff_net_type="unet_tri"; cfg.triplane_loss_type="l2"; cfg.resume_checkpoint=str(args.resume.resolve()) if args.resume else None
    cfg.save_path=str(args.output); cfg.log_interval=args.log_interval; cfg.save_interval=args.save_interval
    dist_util.setup_dist(0); logger.configure(dir=str(args.output))
    dataset=TriplaneDataset(cfg,"train"); validation=TriplaneDataset(cfg,"val")
    completed=resume_step(args.resume)
    if len(dataset)!=19130 or len(validation)!=815: raise RuntimeError(f"cache split mismatch: {len(dataset)}/{len(validation)}")
    train_stream=DeterministicStream(dataset,18,args.seed,completed)
    val_stream=DeterministicStream(validation,18,args.seed+100000,0)
    model,diffusion=create_model_and_diffusion_from_args(cfg); model.to(dist_util.dev())
    schedule=create_named_schedule_sampler(cfg.schedule_sampler,diffusion)
    write_json(args.output/"resolved_config.json", {"seed":args.seed,"official_args":vars(cfg),
        "completed_steps_at_start":completed,"target_optimizer_steps":50000,
        "data_order":"epoch randperm(seed+epoch), official partial final batch retained",
        "precision":"fp32","global_batch_size":18})
    loop=TrainLoop(diffusion_net="unet_tri",triplane_loss_type="l2",timestep_respacing=cfg.timestep_respacing,
        training_step=100,model=model,diffusion=diffusion,data=train_stream,val_data=val_stream,ssc_refine=False,
        batch_size=18,microbatch=-1,lr=0.0001,ema_rate=0.9999,log_interval=args.log_interval,
        save_interval=args.save_interval,resume_checkpoint=cfg.resume_checkpoint,use_fp16=False,
        schedule_sampler=schedule,weight_decay=0.0,lr_anneal_steps=50000)
    loop.global_batch=18; loop.run_loop(); return 0


if __name__=="__main__": raise SystemExit(main())

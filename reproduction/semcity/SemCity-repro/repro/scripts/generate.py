#!/usr/bin/env python3
"""Generate the fixed seed range without reloading models between samples."""
from __future__ import annotations
import argparse
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
from common import ROOT, configure_paths, require_cuda, require_locked_root, seed_all, sha256, write_json


def main() -> int:
    cli=argparse.ArgumentParser(); cli.add_argument("--data-root",type=Path,required=True)
    cli.add_argument("--ae",type=Path,required=True); cli.add_argument("--diffusion",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True); cli.add_argument("--first-seed",type=int,default=0)
    cli.add_argument("--last-seed",type=int,default=814); cli.add_argument("--num-shards",type=int,default=1)
    cli.add_argument("--shard-index",type=int,default=0); args=cli.parse_args()
    if args.first_seed<0 or args.last_seed<args.first_seed: cli.error("invalid seed range")
    if args.num_shards<1 or not 0<=args.shard_index<args.num_shards: cli.error("invalid shard index/count")
    require_locked_root(); require_cuda(); configure_paths(args.data_root,args.ae,args.diffusion)
    os.chdir(ROOT); sys.path.insert(0,str(ROOT)); args.output.mkdir(parents=True,exist_ok=True)
    from sampling.generation import sample_parser
    from diffusion.triplane_util import build_sampling_model,decompose_featmaps
    from encoding.train_ae import get_pred_mask
    from utils.utils import point2voxel,save_remap_lut
    sys.argv=["generation.py","--dataset","kitti","--batch_size","1","--num_samples","1",
              "--mlp_hidden_channels","128","--steps","100","--save_path",str(args.output),"--gpu_id","0"]
    cfg=sample_parser(); model,ae,sample_fn,coords,query,out_shape,_,learning_map_inv,H,W,D,grid_size,_,cfg=build_sampling_model(cfg)
    cfg.grid_size=grid_size; condition=np.zeros(out_shape); cond={"y":condition,"H":H,"W":W,"D":D,"path":str(args.output)}
    records=[]
    seeds=[seed for ordinal,seed in enumerate(range(args.first_seed,args.last_seed+1))
           if ordinal%args.num_shards==args.shard_index]
    for seed in seeds:
        seed_all(seed); started=time.time()
        with torch.no_grad():
            planes=sample_fn(model,out_shape,progress=False,model_kwargs=cond)
            xy,xz,yz=decompose_featmaps(planes,(H,W,D)); logits=ae.decode([xy,xz,yz],query)
            voxels=point2voxel(cfg,get_pred_mask(logits),coords)
            raw=save_remap_lut(cfg,voxels,None,None,learning_map_inv,training=False)
        folder=args.output/f"seed-{seed:04d}"; folder.mkdir(parents=True,exist_ok=True); target=folder/"generated.label"
        raw.tofile(target); record={"seed":seed,"path":str(target.relative_to(args.output)),
            "sha256":sha256(target),"elapsed_seconds":time.time()-started}; write_json(folder/"run.json",record); records.append(record)
    payload={"seed_first":args.first_seed,"seed_last":args.last_seed,"sample_count":len(records),
        "num_shards":args.num_shards,"shard_index":args.shard_index,"ae_sha256":sha256(args.ae),
        "diffusion_sha256":sha256(args.diffusion),"samples":records}
    if args.num_shards==1: write_json(args.output/"generation_index.json",payload)
    else: write_json(args.output/f"generation_shard_{args.shard_index:02d}.json",payload)
    return 0
if __name__=="__main__": raise SystemExit(main())

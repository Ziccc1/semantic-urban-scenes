#!/usr/bin/env python3
"""Run the paper RePaint schedule on the locked condition, mask and seeds."""
from __future__ import annotations
import argparse
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from common import GRID_SHAPE,ROOT,configure_paths,require_cuda,require_locked_root,seed_all,sha256,write_json


def restore_protected_voxels(result: np.ndarray, condition: np.ndarray, mask: np.ndarray):
    """Preserve the condition's raw label IDs outside the edited region.

    Upstream maps the complete scene to 20 learning classes and then maps it
    back to one canonical raw ID per class.  That round trip changes aliases
    such as moving-bicyclist (253) to bicyclist (31), even though those voxels
    were never edited.  Restore only the protected region after inference;
    the generated mask contents remain byte-for-byte untouched.
    """
    restored = result.copy()
    changed_before_restore = int(np.count_nonzero((restored != condition) & ~mask))
    restored[~mask] = condition[~mask]
    return restored, changed_before_restore


def main() -> int:
    parser=argparse.ArgumentParser(); parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--ae",type=Path,required=True); parser.add_argument("--diffusion",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True); parser.add_argument("--condition",type=Path)
    parser.add_argument("--num-shards",type=int,default=1); parser.add_argument("--shard-index",type=int,default=0)
    args=parser.parse_args(); condition=args.condition or args.data_root/"00/voxels/001335.label"
    if args.num_shards<1 or not 0<=args.shard_index<args.num_shards: parser.error("invalid shard index/count")
    raw=np.fromfile(condition,dtype=np.uint16)
    if raw.size!=np.prod(GRID_SHAPE): raise RuntimeError(f"condition has {raw.size} values")
    raw=raw.reshape(GRID_SHAPE); mask=np.zeros(GRID_SHAPE,dtype=bool); mask[92:127,107:126,0:32]=True
    require_locked_root(); require_cuda(); configure_paths(args.data_root,args.ae,args.diffusion)
    os.chdir(ROOT); sys.path.insert(0,str(ROOT)); args.output.mkdir(parents=True,exist_ok=True)
    mask_temp=args.output/f"mask.npy.tmp-{os.getpid()}"
    with mask_temp.open("wb") as handle: np.save(handle,mask)
    os.replace(mask_temp,args.output/"mask.npy")
    from sampling.inpainting import edit,sample_parser
    records=[]
    seeds=[seed for seed in range(5) if seed%args.num_shards==args.shard_index]
    for seed in seeds:
        folder=args.output/f"seed-{seed:04d}"; folder.mkdir(parents=True,exist_ok=True); seed_all(seed)
        sys.argv=["inpainting.py","--dataset","kitti","--batch_size","1","--mlp_hidden_channels","128",
            "--steps","100","--save_path",str(folder),"--load_path",str(condition),"--gpu_id","0"]
        cfg=sample_parser(); cfg.overlap="inpainting"; started=time.time()
        # Official prompt order is axis1_min/max followed by axis0_min/max.
        with patch("builtins.input",side_effect=["107 126 92 127","n","n"]): edit(cfg)
        target=folder/"inpainting.label"; result=np.fromfile(target,dtype=np.uint16).reshape(GRID_SHAPE)
        result, pre_restore_outside = restore_protected_voxels(result, raw, mask)
        temporary=folder/"inpainting.label.tmp"
        result.tofile(temporary); os.replace(temporary,target)
        outside=int(np.count_nonzero((result!=raw)&~mask)); inside=int(np.count_nonzero((result!=raw)&mask))
        if outside: raise RuntimeError(f"seed {seed}: {outside} protected voxels changed")
        if not inside: raise RuntimeError(f"seed {seed}: inpainting changed no voxel inside the mask")
        record={"seed":seed,"path":str(target.relative_to(args.output)),"sha256":sha256(target),
            "inside_changed_voxels":inside,"outside_changed_voxels":outside,
            "pre_restore_outside_canonicalization_changes":pre_restore_outside,
            "elapsed_seconds":time.time()-started}
        write_json(folder/"run.json",record); records.append(record)
    payload={"condition":str(condition.resolve()),"condition_sha256":sha256(condition),"num_shards":args.num_shards,
        "shard_index":args.shard_index,"mask_half_open_xyz":[[92,127],[107,126],[0,32]],
        "repaint":{"jump_size":20,"resamplings":5},
        "protected_region_policy":"raw condition labels restored outside mask after upstream learning-map round trip",
        "samples":records}
    if args.num_shards==1: write_json(args.output/"inpainting_index.json",payload)
    else: write_json(args.output/f"inpainting_shard_{args.shard_index:02d}.json",payload)
    return 0
if __name__=="__main__": raise SystemExit(main())

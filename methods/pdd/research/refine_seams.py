"""Test nine in-domain fine tiles and geometry-only overlap fusion.

An inference experiment, not original paper settings. No morphology or copying
coarse labels into fine outputs. Center selection keeps whole native columns;
weighted votes include free-space label 0 as a legitimate prediction.
"""
import argparse
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import yaml

from complete_coverage import save_native
from run_pdd import UPSTREAM, sha256
from run_expanded import baseline
from verify_chain import dense

ROOT=Path(__file__).resolve().parent
OFFSETS=tuple((x,y) for y in (128,64,0) for x in (0,64,128))


def fuse(tiles):
    center=np.zeros((256,256,16),np.uint8)
    owner=np.full((256,256),-1,np.int16)
    best=np.zeros((256,256),np.float32)
    votes=np.zeros((256,256,16,11),np.float32)
    edge=np.minimum(np.arange(128)+1,128-np.arange(128)).astype(np.float32)
    weight=edge[:,None]*edge[None,:]
    for i,(tile,(x,y)) in enumerate(zip(tiles,OFFSETS)):
        region=center[x:x+128,y:y+128];current=best[x:x+128,y:y+128]
        select=weight>current
        region[select]=tile[select]
        owner[x:x+128,y:y+128][select]=i
        current[select]=weight[select]
        target=votes[x:x+128,y:y+128]
        for label in range(11):
            target[:,:,:,label]+=(tile==label)*weight[:,:,None]
    assert (owner>=0).all()
    return center,votes.argmax(axis=3).astype(np.uint8),owner


def measurements(grid, road, vehicle_roi, seam):
    empty=~(grid!=0).any(axis=2)
    occupied_road=(grid==6).any(axis=2)
    veh=np.argwhere(vehicle_roi.any(axis=2))
    vehicle_count=0
    if len(veh):
        lo=np.maximum(veh.min(axis=0)-4,0);hi=np.minimum(veh.max(axis=0)+5,256)
        vehicle_count=int((grid[lo[0]:hi[0],lo[1]:hi[1]]==10).sum())
    return {"condition_road_columns":int(road.sum()),"candidate_empty_road_columns":int((road&empty).sum()),
            "candidate_empty_road_ratio":float((road&empty).sum()/max(1,road.sum())),
            "common_seam_road_columns":int((road&seam).sum()),
            "common_seam_empty_road_columns":int((road&seam&empty).sum()),
            "road_column_condition_iou":float((road&occupied_road).sum()/max(1,(road|occupied_road).sum())),
            "vehicle_voxels_in_condition_roi":vehicle_count,"vehicle_voxels_total":int((grid==10).sum()),
            "occupied_voxels":int((grid!=0).sum())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--reuse',action='store_true')
    parser.add_argument('--source',type=Path)
    parser.add_argument('--medium',type=Path)
    parser.add_argument('--before',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--deterministic',action='store_true')
    parser.add_argument('--checkpoint',type=Path,help='Fine checkpoint when starting directly from a medium condition')
    args=parser.parse_args()
    seed=args.seed
    out=args.output or ROOT/f'runs/seam-v2-seed{seed}'
    source=args.source or baseline('s3',seed)
    medium_path=args.medium or baseline('s2',seed)/'generated/sample/Generated/result_0_0.txt'
    if args.checkpoint:
        config=yaml.safe_load((UPSTREAM/'configs/infer_s_2_to_s_3.yaml').read_text(encoding='utf-8'))
        config['resume_path']=str(args.checkpoint.resolve())
    else:
        config=yaml.safe_load((source/'config.yaml').read_text(encoding='utf-8'))
    medium=dense(medium_path,(64,64,8))
    import os
    if args.deterministic:os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(2)
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False
    onehot=F.one_hot(torch.from_numpy(medium.astype(np.int64))[None],11).permute(0,4,1,2,3).float()
    condition=F.interpolate(onehot,size=(256,256,16),mode='trilinear').argmax(dim=1)[0].numpy()
    road=(condition==6).any(axis=2)
    vehicle=condition==10
    seam=np.zeros((256,256),bool)
    for boundary in (8,96,120,128,160,248):
        seam[max(0,boundary-2):min(256,boundary+2)]=True
        seam[:,max(0,boundary-2):min(256,boundary+2)]=True
    tiles=[]
    started=time.perf_counter()
    if not args.reuse:
        out.mkdir(exist_ok=False)
        (out/'condition').mkdir()
        import shutil
        shutil.copyfile(medium_path,out/'condition/medium.txt')
        config.update(variant='in-domain-nine-tiles-v2',prev_scene_path=str(out/'condition'),source_offsets_xy=[list(p) for p in OFFSETS],
                      seed=seed,tile_seed=seed+2000000,mask_width=8,deterministic_algorithms=args.deterministic,
                      native_to_scene_index_offset_xyz=[0,0,0])
        (out/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
        sys.path.insert(0,str(UPSTREAM))
        from models.conditional_diffusion.con_diffusion import Con_Diffusion
        checkpoint_path=Path(config['resume_path'])
        expected=sha256(args.checkpoint) if args.checkpoint else json.loads((source/'metrics.json').read_text(encoding='utf-8'))['checkpoint_sha256']
        assert sha256(checkpoint_path)==expected
        torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats()
        random.seed(seed+2000000);np.random.seed(seed+2000000);torch.manual_seed(seed+2000000);torch.cuda.manual_seed_all(seed+2000000)
        checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
        criterion=torch.nn.CrossEntropyLoss(weight=checkpoint['model']['multi_criterion.weight'].clone())
        namespace=SimpleNamespace(**dict(config,num_classes=11,next_data_size=(128,128,16)))
        model=Con_Diffusion(namespace,criterion).cuda()
        model.load_state_dict(checkpoint['model'],strict=True);del checkpoint
        model.eval()
        context_canvas=np.zeros((256,256,16),np.uint8)
        coverage=np.zeros((256,256),bool)
        with torch.no_grad():
            for i,(x,y) in enumerate(OFFSETS):
                coarse=medium[x//4:x//4+32,y//4:y//4+32]
                assert coarse.shape==(32,32,8)
                mask=np.zeros((128,128,16),np.uint8)
                if x>0:mask[:8]=context_canvas[x:x+8,y:y+128]
                if y<128:mask[:,-8:]=context_canvas[x:x+128,y+120:y+128]
                low=F.one_hot(torch.from_numpy(coarse.astype(np.int64))[None].cuda(),11).permute(0,4,1,2,3).float()
                low=F.interpolate(low,size=(128,128,16),mode='trilinear').argmax(dim=1)[:,None]
                context=torch.cat((low,torch.from_numpy(mask.astype(np.int64))[None,None].cuda()),dim=1)
                tile=model.sample(context)[0].cpu().numpy().astype(np.uint8)
                save_native(out/f'generated/sample/Generated/result_0_{i}.txt',tile)
                save_native(out/f'generated/sample/PrevSceneContext/prev_0_{i}.txt',coarse)
                save_native(out/f'generated/sample/MaskedSceneContext/masked_0_{i}.txt',mask)
                context_canvas[x:x+128,y:y+128]=tile
                coverage[x:x+128,y:y+128]=True
                tiles.append(tile)
                print(f'TILE {i+1}/9 seed={seed}',flush=True)
        assert coverage.all()
        torch.cuda.synchronize()
        runtime={'generation_seconds':round(time.perf_counter()-started,2),
                 'deterministic_algorithms':args.deterministic,
                 'peak_allocated_mib':round(torch.cuda.max_memory_allocated()/2**20,2),
                 'checkpoint_sha256':expected,'condition_sha256':sha256(medium_path)}
        (out/'runtime.json').write_text(json.dumps(runtime,indent=2),encoding='utf-8')
    else:
        tiles=[dense(out/f'generated/sample/Generated/result_0_{i}.txt',(128,128,16)) for i in range(9)]
    center,vote,owner=fuse(tiles)
    reconstructed=np.zeros((256,256,16),np.uint8)
    # Every selected column must come verbatim from one native model tile.
    for i,(x,y) in enumerate(OFFSETS):
        owned=owner[x:x+128,y:y+128]==i
        assert np.array_equal(center[x:x+128,y:y+128][owned],tiles[i][owned])
        assert np.array_equal(dense(out/f'generated/sample/PrevSceneContext/prev_0_{i}.txt',(32,32,8)),medium[x//4:x//4+32,y//4:y//4+32])
        expected_mask=np.zeros((128,128,16),np.uint8)
        if x>0:expected_mask[:8]=reconstructed[x:x+8,y:y+128]
        if y<128:expected_mask[:,-8:]=reconstructed[x:x+128,y+120:y+128]
        mask_path=out/f'generated/sample/MaskedSceneContext/masked_0_{i}.txt'
        actual_mask=dense(mask_path,(128,128,16)) if mask_path.stat().st_size else np.zeros_like(expected_mask)
        assert np.array_equal(actual_mask,expected_mask)
        reconstructed[x:x+128,y:y+128]=tiles[i]
    control_only = args.before == Path('center-control')
    old = center if control_only else dense(args.before or ROOT/f'runs/s3-full-v1-seed{seed}/generated/sample/GeneratedFusion/merged_0.txt',(256,256,16))
    reports={name:measurements(grid,road,vehicle,seam) for name,grid in (('center_control' if control_only else 'v1',old),('center',center),('vote',vote))}
    for name,grid in (('center',center),('vote',vote)):
        save_native(out/f'generated/sample/GeneratedFusion/{name}.txt',grid)
    np.savez_compressed(out/'comparison.npz',before=old,center=center,vote=vote,owner=owner,road=road,vehicle_condition=vehicle,seam=seam)
    report={'seed':seed,'coverage':65536,'conditions_verified':True,'neighbor_masks_verified':True,'center_native_columns_verified':True,
            'metrics':reports,'note':'Diagnostics against coarse conditions, not GT accuracy or paper evaluator metrics.'}
    (out/'comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    save_native(out/'generated/sample/GeneratedFusion/merged_0.txt',center)
    runtime=json.loads((out/'runtime.json').read_text(encoding='utf-8'))
    metrics=dict(runtime,stage='s3',seed=seed,exit_code=0,missing_outputs=[],
                 variant='in-domain-nine-tiles-center-v2',wall_time_seconds=runtime['generation_seconds'],
                 torch_cuda_peak_allocated_mib=runtime['peak_allocated_mib'],generated_xy_cells=65536,
                 output_sha256=sha256(out/'generated/sample/GeneratedFusion/merged_0.txt'))
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    (out/'run.log').write_text(json.dumps({'runtime':runtime,'comparison':report},indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()

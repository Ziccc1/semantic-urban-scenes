"""Independent S3 runner using the original weighted model and coordinate uniforms."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import yaml

HERE=Path(__file__).resolve().parent

from complete_coverage import save_native
from run_pdd import UPSTREAM, sha256
sys.path.insert(0,str(UPSTREAM))
from verify_chain import dense
from random_adapter import CoordinateUniforms,paired_sampler


def crop_padded(volume,x,y,width):
    out=np.zeros((width,width,volume.shape[-1]),volume.dtype)
    a,b=max(x,0),max(y,0)
    c,d=min(x+width,volume.shape[0]),min(y+width,volume.shape[1])
    if a<c and b<d:
        out[a-x:c-x,b-y:d-y]=volume[a:c,b:d]
    return out,(slice(a,c),slice(b,d)),(slice(a-x,c-x),slice(b-y,d-y))


def context_for_tile(canvas,x,y,leftmost,topmost,width):
    cropped,global_xy,local_xy=crop_padded(canvas,x,y,128)
    ctx=np.zeros_like(cropped)
    if x!=leftmost:
        ctx[:width]=cropped[:width]
    if y!=topmost:
        ctx[:,-width:]=cropped[:,-width:]
    return ctx,global_xy,local_xy


def rng_hashes(torch):
    values={"python":pickle.dumps(random.getstate()),"numpy":pickle.dumps(np.random.get_state()),
            "torch_cpu":torch.random.get_rng_state().numpy().tobytes(),
            "torch_cuda":torch.cuda.get_rng_state(0).numpy().tobytes()}
    return {k:hashlib.sha256(value).hexdigest() for k,value in values.items()}


def run(name):
    lock=json.loads((HERE/"random_pairing_protocol.json").read_text(encoding="utf-8"))
    s3=lock["s3"]
    source=Path(lock["s2"]["S2_path"])
    weight=Path(s3["checkpoint"]["path"])
    yaml_path=Path(s3["config"])
    h_s2,h_weight=lock["s2"]["S2_sha256"],s3["checkpoint"]["sha256"]
    if (sha256(source),sha256(weight),sha256(yaml_path))!=(h_s2,h_weight,s3["config_sha256"]):
        raise ValueError("Frozen condition, checkpoint or config changed")
    out=HERE/"runs"/name
    out.mkdir(exist_ok=False)
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    import torch
    import torch.nn.functional as F
    from models.conditional_diffusion import con_diffusion as core
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats()
    settings=yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if settings["batch_size"]!=1 or settings["diffusion_steps"]!=100:
        raise ValueError("Frozen model sample dimensions changed")
    xy=lock["geometry"][name]["starts"]
    offsets=[(x,y) for y in reversed(xy) for x in xy]
    if offsets!=[tuple(v["origin_xy"]) for v in lock["geometry"][name]["windows"]]:
        raise ValueError("Tile enumeration changed")
    seed=lock["scene_seed"]
    for set_seed in (random.seed,np.random.seed,torch.manual_seed,torch.cuda.manual_seed_all):
        set_seed(seed+2_000_000)
    initial_rng=rng_hashes(torch)
    setup=perf_counter()
    ck=torch.load(weight,map_location="cpu",weights_only=False)
    loss=torch.nn.CrossEntropyLoss(weight=ck["model"]["multi_criterion.weight"].clone())
    namespace=SimpleNamespace(**dict(settings,num_classes=11,next_data_size=(128,128,16)))
    model=core.Con_Diffusion(namespace,loss).cuda()
    model.load_state_dict(ck["model"],strict=True)
    del ck
    model.eval()
    constructed_rng=rng_hashes(torch)
    medium=dense(source,(64,64,8))
    settings.update({"checkpoint_sha256":h_weight,"s2_sha256":h_s2,"offsets_xy":offsets,
                     "context_width":s3["context_width"],"scene_seed":seed,"protocol":lock["global_field"]["id"]})
    (out/"runtime_config.json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
    canvas=np.zeros((256,256,16),np.uint8)
    coverage=np.zeros((256,256),np.uint8)
    field=CoordinateUniforms(torch,seed)
    records=[]
    torch.cuda.synchronize()
    began=perf_counter()
    with torch.no_grad():
        for i,(x,y) in enumerate(offsets):
            tick=perf_counter()
            coarse,_,_=crop_padded(medium,x//4,y//4,32)
            mask,global_xy,local_xy=context_for_tile(canvas,x,y,xy[0],xy[-1],s3["context_width"])
            low=F.one_hot(torch.from_numpy(coarse.astype(np.int64))[None].cuda(),11).permute(0,4,1,2,3).float()
            low=F.interpolate(low,size=(128,128,16),mode="trilinear").argmax(dim=1)[:,None]
            ctx=torch.cat((low,torch.from_numpy(mask.astype(np.int64))[None,None].cuda()),dim=1)
            before=rng_hashes(torch)
            with paired_sampler(core,field,(x,y),100) as adapter:
                tile=model.sample(ctx)[0].cpu().numpy().astype(np.uint8)
            after=rng_hashes(torch)
            if before!=after:
                raise RuntimeError(f"Unexpected global random stream consumption in {name} tile {i}")
            files={}
            for kind,array in (("native",tile),("medium_context",coarse),("masked_context",mask)):
                file=out/kind/f"tile-{i:02d}.txt"
                save_native(file,array)
                files[kind]={"path":str(file),"sha256":sha256(file),"bytes":file.stat().st_size}
            canvas[global_xy]=tile[local_xy]
            coverage[global_xy]+=1
            rec={"tile":i,"origin_xy":[x,y],"files":files,"rng_before":before,"rng_after":after,
                 "draw_sites":adapter.seen,"wall_s":perf_counter()-tick}
            records.append(rec)
            with (out/"tile_progress.jsonl").open("a",encoding="utf-8") as stream:
                stream.write(json.dumps(rec)+"\n")
            print(f"{name}: tile {i+1}/{len(offsets)} passed 101 draws and preserved default streams",flush=True)
    torch.cuda.synchronize()
    if not coverage.all():
        raise RuntimeError("Full scene coverage failed")
    totals={"setup_s":began-setup,"s3_wall_s":perf_counter()-began,"uniform_generation_s":field.generate_s,
            "uniform_transfer_and_hash_s":field.verify_s,"field_workspace_bytes":field.workspace_bytes,
            "pytorch_peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20,
            "pytorch_peak_reserved_MiB":torch.cuda.max_memory_reserved()/2**20}
    np.save(out/"coverage.npy",coverage,allow_pickle=False)
    trace=out/"uniform_regions_sha256.json"
    trace.write_text(json.dumps(field.hashes,sort_keys=True),encoding="utf-8")
    manifest={"layout":name,"locked_s2_sha256":h_s2,"weights_sha256":h_weight,
              "offsets_xy":offsets,"tiles":records,"setup_rng_before":initial_rng,"setup_rng_after":constructed_rng,
              "regions_sha256":sha256(trace),"distinct_regions":len(field.hashes),"checked_regions":field.total_regions,
              "total_draws":field.total_draws,"coverage_sha256":sha256(out/"coverage.npy"),"resources":totals}
    (out/"sample_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("layout",choices=("G0","G1","G2"))
    parser.add_argument("--run-root", type=Path, required=True, help="Root containing random_pairing_protocol.json and a runs subdirectory")
    args = parser.parse_args()
    HERE = args.run_root.resolve()
    run(args.layout)

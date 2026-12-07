#!/usr/bin/env python3
"""DDP with paper-equivalent global batch 18 and exact rank resume."""
from __future__ import annotations
import argparse,math,os,random,sys
from pathlib import Path
import numpy as np,torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data._utils.collate import default_collate
from common import ROOT,configure_paths,require_cuda,require_locked_root,seed_all,write_json


class GlobalBatchStream:
    """Infinite shuffled stream; epoch boundaries are crossed without a short batch."""
    def __init__(self,dataset,rank,world_size,seed,completed_steps=0,global_batch=18):
        if global_batch%world_size: raise ValueError("world size must divide global batch")
        self.dataset=dataset; self.rank=rank; self.world=world_size; self.seed=seed; self.step=completed_steps
        self.global_batch=global_batch; self.local_batch=global_batch//world_size
    def __iter__(self): return self
    def __next__(self):
        n=len(self.dataset); start=self.step*self.global_batch; indices=[]
        while len(indices)<self.global_batch:
            absolute=start+len(indices); epoch,offset=divmod(absolute,n)
            order=torch.randperm(n,generator=torch.Generator().manual_seed(self.seed+epoch))
            take=min(self.global_batch-len(indices),n-offset); indices.extend(order[offset:offset+take].tolist())
        local=indices[self.rank*self.local_batch:(self.rank+1)*self.local_batch]; self.step+=1
        return default_collate([self.dataset[index] for index in local])


def checkpoint_step(path):
    if path is None:return 0
    if not path.stem.startswith("model"):raise ValueError("resume from raw modelNNNNNN.pt")
    return int(path.stem[5:])
def rng_state():
    return {"python":random.getstate(),"numpy":np.random.get_state(),"torch":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state_all()}
def set_rng(value):
    random.setstate(value["python"]);np.random.set_state(value["numpy"]);torch.set_rng_state(value["torch"]);torch.cuda.set_rng_state_all(value["cuda"])


def main():
    p=argparse.ArgumentParser();p.add_argument("--data-root",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--resume",type=Path);p.add_argument("--seed",type=int,default=2024);p.add_argument("--save-interval",type=int,default=1000);p.add_argument("--log-interval",type=int,default=500);a=p.parse_args()
    require_locked_root();require_cuda();configure_paths(a.data_root);local=int(os.environ["LOCAL_RANK"]);rank=int(os.environ["RANK"]);world=int(os.environ["WORLD_SIZE"])
    if world not in (3,6):raise RuntimeError("Formal DDP requires 3 or 6 ranks and global batch 18")
    torch.cuda.set_device(local);dist.init_process_group("nccl");seed_all(a.seed);a.output.mkdir(parents=True,exist_ok=True);os.chdir(ROOT);sys.path.insert(0,str(ROOT))
    from dataset.tri_dataset_builder import TriplaneDataset
    from diffusion import logger
    from diffusion.resample import create_named_schedule_sampler
    from diffusion.script_util import create_model_and_diffusion_from_args
    from diffusion.train_util import TrainLoop
    from utils import dist_util
    from utils.parser_util import add_diffusion_training_options,add_encoding_training_options
    parser=argparse.ArgumentParser();add_diffusion_training_options(parser);add_encoding_training_options(parser)
    sys.argv=["diff","--steps","100","--diff_lr","0.0001","--ema_rate","0.9999","--diff_n_iters","50000","--use_fp16","false","--mlp_hidden_channels","128"]
    cfg=parser.parse_args();cfg.dataset="kitti";cfg.data_path=str(a.data_root.resolve());cfg.yaml_path=str(ROOT/"dataset/semantic-kitti.yaml")
    cfg.use_fp16=False
    local_batch=18//world;cfg.batch_size=local_batch;cfg.ssc_refine=False;cfg.ssc_refine_dataset="monoscene";cfg.triplane=True;cfg.pos=True;cfg.voxel_fea=False;cfg.diff_net_type="unet_tri";cfg.triplane_loss_type="l2"
    cfg.resume_checkpoint=str(a.resume.resolve()) if a.resume else None;cfg.save_path=str(a.output);cfg.log_interval=a.log_interval;cfg.save_interval=a.save_interval
    dist_util.used_device=local;completed=checkpoint_step(a.resume)
    # Never truncate the original run logs on a later resume.  A filename
    # suffix keeps every segment auditable while logger.get_dir() remains the
    # common checkpoint root required by TrainLoop.save().
    log_suffix="" if not a.resume else f"-resume-{completed:06d}"
    log_dir=a.output if rank==0 else a.output/f"rank-{rank}"
    logger.configure(dir=str(log_dir),log_suffix=log_suffix,
                     format_strs=["stdout","log","csv"] if rank==0 else ["log","csv"])
    train=TriplaneDataset(cfg,"train");valid=TriplaneDataset(cfg,"val")
    if len(train)!=19130 or len(valid)!=815:raise RuntimeError(f"cache split mismatch {len(train)}/{len(valid)}")
    data=GlobalBatchStream(train,rank,world,a.seed,completed);val=GlobalBatchStream(valid,rank,world,a.seed+100000,0)
    model,diffusion=create_model_and_diffusion_from_args(cfg);model.to(local);schedule=create_named_schedule_sampler(cfg.schedule_sampler,diffusion)
    loop=TrainLoop(diffusion_net="unet_tri",triplane_loss_type="l2",timestep_respacing=cfg.timestep_respacing,training_step=100,model=model,diffusion=diffusion,data=data,val_data=val,ssc_refine=False,batch_size=local_batch,microbatch=-1,lr=.0001,ema_rate=.9999,log_interval=a.log_interval,save_interval=a.save_interval,resume_checkpoint=cfg.resume_checkpoint,use_fp16=False,schedule_sampler=schedule,weight_decay=0.,lr_anneal_steps=50000)
    loop.ddp_model=DDP(loop.model,device_ids=[local],output_device=local,broadcast_buffers=False);loop.use_ddp=True;loop.global_batch=18;loop._sample_and_visualize=lambda:None
    if a.resume:
        rank_rng=a.resume.parent/f"rng_rank{rank}_{completed:06d}.pt"
        if not rank_rng.is_file():raise RuntimeError(f"missing exact-resume rank RNG: {rank_rng}")
        set_rng(torch.load(rank_rng,map_location="cpu"))
    else:seed_all(a.seed+rank+1)
    original_save=loop.save
    def distributed_save():
        total=loop.step+loop.resume_step
        if rank==0:original_save()
        dist.barrier();temporary=a.output/f"rng_rank{rank}_{total:06d}.pt.tmp";torch.save(rng_state(),temporary);os.replace(temporary,a.output/f"rng_rank{rank}_{total:06d}.pt");dist.barrier()
    loop.save=distributed_save
    if rank==0:write_json(a.output/"resolved_config.json",{"seed":a.seed,"world_size":world,"local_batch":18//world,"global_batch":18,"optimizer_steps":50000,"diffusion_steps":100,"loss":"l2","precision":"fp32","data_stream":"continuous shuffled epochs; no sample dropped and no short global batch","resume_checkpoint":str(a.resume.resolve()) if a.resume else None,"completed_steps_at_start":completed,"official_args":vars(cfg)})
    try:loop.run_loop();dist.barrier()
    finally:dist.destroy_process_group()
if __name__=="__main__":main()

#!/usr/bin/env python3
"""One full-resolution optimizer update; never used as a formal checkpoint."""
from __future__ import annotations
import argparse,os,sys,time
from pathlib import Path
import torch
from common import ROOT,configure_paths,require_cuda,require_locked_root,seed_all
def main():
    p=argparse.ArgumentParser(); p.add_argument("--data-root",type=Path,required=True); p.add_argument("--gpus",type=int,nargs="+",default=[0,1,2,3]); a=p.parse_args()
    require_locked_root(); require_cuda(); configure_paths(a.data_root); seed_all(2024); os.chdir(ROOT); sys.path.insert(0,str(ROOT))
    from scripts.train_ae_main import get_args
    from encoding.train_ae import Trainer
    sys.argv=["train_ae_main.py","--dataset","kitti","--bs","4","--mlp_hidden_channels","128","--save_path","/tmp/semcity-ae-smoke"]
    cfg=get_args(); cfg.data_path=str(a.data_root); cfg.yaml_path=str(ROOT/"dataset/semantic-kitti.yaml"); trainer=Trainer(cfg)
    if len(a.gpus)>1: trainer.model=torch.nn.DataParallel(trainer.model,device_ids=a.gpus,output_device=a.gpus[0])
    batch=next(iter(trainer.train_dataloader)); vox,query,label,coord,_,_=batch
    vox=vox.long().cuda(); query=query.float().cuda(); label=label.long().cuda(); coord=coord.long().cuda(); started=time.time()
    with torch.cuda.amp.autocast(): losses,_,_=trainer._loss(vox,query,label,{},coord)
    if not torch.isfinite(losses["loss"]): raise RuntimeError("non-finite smoke loss")
    trainer.optimizer.zero_grad(); trainer.grad_scaler.scale(losses["loss"]).backward(); trainer.grad_scaler.unscale_(trainer.optimizer)
    norm=torch.nn.utils.clip_grad_norm_(trainer.model.parameters(),1.0)
    if not torch.isfinite(norm): raise RuntimeError("non-finite smoke gradient")
    trainer.grad_scaler.step(trainer.optimizer); trainer.grad_scaler.update(); trainer.writer.close()
    print(f"SMOKE_OK loss={losses['loss'].item():.6f} grad_norm={norm.item():.6f} seconds={time.time()-started:.2f}")
if __name__=="__main__": main()

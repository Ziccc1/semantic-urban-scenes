"""Coordinate-addressed uniforms for the unchanged categorical S3 sampler."""
import hashlib
from contextlib import contextmanager
from time import perf_counter

import numpy as np


class CoordinateUniforms:
    def __init__(self,torch,seed,lo=(-48,-48),shape=(1,11,320,320,16),tile=(128,128),block=16):
        self.torch=torch
        self.seed=seed
        self.lo=lo
        self.shape=shape
        self.tile=tile
        self.block=block
        self.hashes={}
        self.total_draws=0
        self.total_regions=0
        self.generate_s=0.
        self.verify_s=0.
        self.workspace_bytes=np.prod(shape).item()*4

    def site_seed(self,site):
        key=f"pdd-s3-coordinate-uniform-v1:{self.seed}:{site}".encode()
        return int.from_bytes(hashlib.sha256(key).digest()[:8],"little")

    def draw(self,site,origin,logits):
        if tuple(logits.shape)!=(*self.shape[:2],*self.tile,self.shape[-1]) or logits.dtype!=self.torch.float32:
            raise ValueError(f"Unexpected categorical input {logits.shape} {logits.dtype}")
        x,y=(o-q for o,q in zip(origin,self.lo))
        a,b=self.tile
        if (x<0 or y<0 or x+a>self.shape[2] or y+b>self.shape[3] or
                x%self.block or y%self.block or a%self.block or b%self.block):
            raise ValueError(f"Origin outside paired grid or off canonical blocks: {origin}")
        now=perf_counter()
        generator=self.torch.Generator(device=logits.device).manual_seed(self.site_seed(site))
        field=self.torch.rand(self.shape,dtype=logits.dtype,device=logits.device,generator=generator)
        value=field[:,:,x:x+a,y:y+b,:].contiguous()
        del field
        if logits.device.type=="cuda":
            self.torch.cuda.synchronize(logits.device)
        self.generate_s+=perf_counter()-now
        now=perf_counter()
        data=value.detach().cpu().numpy()
        for i in range(0,a,self.block):
            for j in range(0,b,self.block):
                digest=hashlib.sha256(np.ascontiguousarray(data[:,:,i:i+self.block,j:j+self.block,:]).tobytes()).hexdigest()
                key=f"{site}:{origin[0]+i}:{origin[1]+j}"
                if self.hashes.setdefault(key,digest)!=digest:
                    raise RuntimeError(f"Inconsistent uniforms at {key}")
                self.total_regions+=1
        self.verify_s+=perf_counter()-now
        self.total_draws+=1
        return value


class DrawProxy:
    def __init__(self,torch,field,origin,steps):
        self.torch=torch
        self.field=field
        self.origin=origin
        self.sites=("init",*(f"reverse:{t}" for t in range(steps-1,-1,-1)))
        self.seen=[]

    def __getattr__(self,name):
        return getattr(self.torch,name)

    def rand_like(self,tensor,*args,**kwargs):
        if args or kwargs or len(self.seen)>=len(self.sites):
            raise RuntimeError("Unexpected additional or noncanonical sampler draw")
        site=self.sites[len(self.seen)]
        out=self.field.draw(site,self.origin,tensor)
        self.seen.append(site)
        return out


@contextmanager
def paired_sampler(module,field,origin,steps):
    if field is None:
        yield None
        return
    native=module.torch
    proxy=DrawProxy(native,field,origin,steps)
    module.torch=proxy
    try:
        yield proxy
        if tuple(proxy.seen)!=proxy.sites:
            raise RuntimeError(f"Missing sampler input: expected {len(proxy.sites)}, got {len(proxy.seen)}")
    finally:
        module.torch=native

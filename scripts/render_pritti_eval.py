"""Offline BEV evaluation of hash-checked PrITTI archives. No CUDA model or weights."""
from pathlib import Path
import os,sys,json,gzip,pickle,random,time,tarfile,multiprocessing as mp
from functools import lru_cache
from datetime import datetime
import numpy as np

root=Path.cwd()
src=root/'outputs/benchmark/pritti-cloud-download'
out=root/'outputs/benchmark/pritti-metrics'
cache=root/'outputs/pritti-3d/cache/autoencoder_cache'
def log(*x):print(datetime.now().isoformat(timespec='seconds'),*x,flush=True)
def samples():
    poses=Path(os.environ['KITTI360_DATASET'])/'data_poses/poses_5_15_5.txt'
    entries=[s.split() for s in poses.read_text().splitlines() if s.split()[3]=='train']
    coords=np.array([r[7:16:4] for r in entries],float)
    ids=[np.random.RandomState(0).randint(len(coords))]
    d=np.full(len(coords),np.inf)
    while len(ids)<1000:
        d=np.minimum(d,np.linalg.norm(coords-coords[ids[-1]],axis=1))
        ids.append(np.argmax(d))
    refs=[entries[i][1]+'/train/'+str(int(float(entries[i][2]))) for i in ids]
    generated=random.Random(0).sample(range(50000),1000)
    assert len(set(refs))==len(set(generated))==1000
    for key,seq in [('ref',refs),('samples',generated)]:
        file=out/(key+'-ids.json')
        if file.exists():assert json.loads(file.read_text())==seq
        else:file.write_text(json.dumps(seq,indent=2))
    return refs,generated

def archive(i):
    lo=i//1920*1920
    return src/f'part-{lo:05d}-{min(lo+1920,50000)-1:05d}.tar'

@lru_cache(maxsize=2)
def get_tar(path):
    t=tarfile.open(path)
    t.getmembers()
    return t

def load(i):
    if isinstance(i,str):
        def data(name):return (cache/i/(name+'.gz')).read_bytes()
    else:
        label=('low','medium','high')[i%3]
        t=get_tar(archive(i))
        def data(name):return t.extractfile(f'full/samples_cache/{label}/{i}/{name}.gz').read()
    return [typ.deserialize(pickle.loads(gzip.decompress(data(name)))) for name,typ in
            [('ground_raster',Raster),('objects_vector',PrimitiveVector)]]

def start():
    global renderer,config
    config=LVAEConfig()
    h,w=config.pixel_frame
    renderer=o3d.visualization.rendering.OffscreenRenderer(w,h)
    renderer.scene.set_background([1.,1.,1.,1.])
    renderer.scene.view.set_post_processing(False)

def draw(i):
    r,v=load(i)
    for attempt in range(3):
        renderer.scene.clear_geometry()
        img=bev_semantic_rendering(renderer,r,v,config=config)
        if img is not None and not (img.data==0).all(axis=-1).any():
            assert img.data.shape==(256,256,3) and img.data.dtype==np.uint8
            return img.data.copy()
    raise RuntimeError('Invalid render after three attempts: '+str(i))

def chunk(key,items):
    path=out/'chunks'/(key+'.npz')
    if not path.is_file():
        a=np.stack([draw(i) for i in items])
        tmp=path.with_suffix('.pending.npz')
        np.savez_compressed(tmp,a)
        tmp.replace(path)
    return key

def work(job):
    return chunk(*job)

def pool_render(refs,gen):
    (out/'chunks').mkdir(exist_ok=True)
    # Frozen simple random sample from ascending global IDs; never swap invalid samples.
    ordered=sorted(gen)
    jobs=[(f'ref-{n:04d}',refs[n:n+20]) for n in range(0,1000,20)]
    references_only = os.environ.get("PRITTI_REFERENCE_ONLY") == "1"
    if not references_only:
        jobs += [(f'gen-{n:04d}',ordered[n:n+20]) for n in range(0,1000,20)]
    order={i:k for k,i in enumerate(ordered)}
    with mp.get_context('fork').Pool(int(os.getenv('NWORK','3')),initializer=start) as pool:
        pending=[x for x in jobs if not (out/'chunks'/(x[0]+'.npz')).exists()]
        while pending:
            ready=[x for x in pending if isinstance(x[1][0],str) or archive(x[1][-1]).exists()]
            if not ready:
                if not (out/'waiting.txt').exists():log('Waiting for more validated parts')
                (out/'waiting.txt').write_text(str(len(pending)))
                time.sleep(20)
                continue
            for key in pool.imap_unordered(work,ready):
                pending=[x for x in pending if x[0]!=key]
                log(key,'done; images',2000-20*len(pending))
    for k,prefix in [('ref','ref'),('gen','samples')]:
        if references_only and k == 'gen':
            continue
        arrays=[]
        for name,items in jobs:
            if name.startswith(k):
                with np.load(out/'chunks'/(name+'.npz')) as file:arrays.append(file['arr_0'])
        result=np.concatenate(arrays)
        if k=='gen':result=result[[order[i] for i in gen]]
        assert result.shape==(1000,256,256,3)
        np.savez_compressed(out/(prefix+'_batch_fps_1000.npz'),result)
    log('REFERENCE_READY' if references_only else 'PAIRED_MAPS_READY')

if __name__=='__main__':
    log('Computing FPS reference and freezing sample IDs')
    refs,gen=samples()
    log('Loading PrITTI')
    import open3d as o3d
    from pritti.preprocessing.feature_builders.semantic_maps_feature_builder import bev_semantic_rendering,LVAEConfig,Raster
    from pritti.common.features.primitive_vector_feature import PrimitiveVector
    log('Starting workers')
    pool_render(refs,gen)

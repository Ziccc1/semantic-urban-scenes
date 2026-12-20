from zipfile import BadZipFile
import os,time,gzip,pickle,sys,json
from pathlib import Path
root=Path.cwd()
os.environ.update(PRITTI_WORKSPACE=str(root),PRITTI_DEVKIT_ROOT=str(root/'upstream'),PRITTI_CACHE_ROOT=str(root/'cache'),PRITTI_EXP_ROOT=str(root/'results'),KITTI360_DATASET=str(root/'templates'),MPLBACKEND='Agg')
sys.path[:0]=[str(root/'upstream'),str(root/'vendor')]
import numpy as np,open3d as o3d,multiprocessing as mp
from pritti.preprocessing.feature_builders.semantic_maps_feature_builder import bev_semantic_rendering,LVAEConfig,Raster,PrimitiveIndex
from pritti.common.features.primitive_vector_feature import PrimitiveVector
def start():
    global renderer,config
    config=LVAEConfig()
    h,w=config.pixel_frame
    renderer=o3d.visualization.rendering.OffscreenRenderer(w,h)
    renderer.scene.set_background([1.,1.,1.,1.])
    renderer.scene.view.set_post_processing(False)


def run(i):
    loc=root/'results/full/samples_cache'/('low','medium','high')[i%3]/str(i)
    r,v=[typ.deserialize(pickle.loads(gzip.decompress((loc/(name+'.gz')).read_bytes()))) for name,typ in [('ground_raster',Raster),('objects_vector',PrimitiveVector)]]
    n=sum(len(getattr(v,p).states) for p in PrimitiveIndex.PRIMITIVES)
    for a in range(3):
        renderer.scene.clear_geometry()
        img=bev_semantic_rendering(renderer,r,v,config=config)
        if img is not None and not (img.data==0).all(axis=-1).any():
            return img.data.copy()
    print('invalid',i,'objects',n,'ground_nan',np.all(np.isnan(r.compose_height_maps(config=config)[0])),'black',None if img is None else (img.data==0).all(axis=-1).sum(),flush=True)
    return None
if __name__=='__main__':
    import random,hashlib,fcntl
    dst=root/'results/bev-1000'
    dst.mkdir(exist_ok=True)
    lock=(dst/'lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ids=random.Random(0).sample(range(50000),1000)
    protocol = json.loads((root / 'results/full/protocol.json').read_text())
    if (protocol['batch'], protocol['size']) != (96, 50000):
        raise ValueError("This course protocol expects 50,000 samples, batch size 96")
    def valid(i):
        try:
            with np.load(dst/f'{i}.npz') as saved:
                image=saved['arr_0']
                return image.shape==(256,256,3) and image.dtype==np.uint8 and not (image==0).all(axis=-1).any() and not (image==255).all()
        except (OSError, KeyError, EOFError, ValueError, BadZipFile):
            return False
    pending=[i for i in sorted(ids) if not valid(i)]
    for attempt in range(3):
        if not pending: break
        again=[]
        with mp.get_context('fork').Pool(2,initializer=start) as pool:
            for k in range(0,len(pending),20):
                group=pending[k:k+20]
                last=group[-1]//96*96
                ready=root/f'results/full/batches/{last:05d}.json'
                if not ready.exists(): print('await batch',last,flush=True)
                while not ready.exists(): time.sleep(10)
                for i,img in zip(group,pool.map(run,group,chunksize=2)):
                    if img is None:again.append(i);continue
                    assert img.dtype==np.uint8 and img.shape==(256,256,3)
                    temp = dst/f'{i}.tmp.npz'
                    np.savez_compressed(temp,img)
                    temp.replace(dst/f'{i}.npz')
                print(time.strftime('%H:%M:%S'),k+len(group),'of',len(pending),'retry',again,flush=True)
        pending=again
        if not pending:break
    assert not pending,pending
    def read(i):
        with np.load(dst/f'{i}.npz') as n:return n['arr_0']
    maps=np.stack([read(i) for i in ids])
    fn=dst/'cloud.npz'
    np.savez_compressed(fn,maps,ids=np.array(ids))
    print('COMPLETE',hashlib.sha256(fn.read_bytes()).hexdigest(),fn.stat().st_size)

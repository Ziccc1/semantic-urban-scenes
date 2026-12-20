from download_pritti_pool import remote,transfer,retry
from pathlib import Path
import numpy as np,hashlib,json,time,tarfile
out=Path('outputs/benchmark/pritti-metrics')
def verify(a):
    assert a.shape==(1000,256,256,3) and a.dtype==np.uint8
    for block in np.split(a,50):
        assert not (block==0).all(axis=-1).any()
        assert not (block==255).all(axis=(1,2,3)).any()
    return hashlib.sha256(a.tobytes()).hexdigest()
def main():
    with np.load(out/'chunks/ref-0000.npz') as test:print('chunk',test['arr_0'].shape)
    refs=[]
    for i in range(0,1000,20):
        with np.load(out/f'chunks/ref-{i:04d}.npz') as c:refs.append(c['arr_0'])
    a=np.concatenate(refs)
    ref=verify(a)
    np.savez_compressed(out/'verified_ref_fps_1000.npz',a)
    print('reference validated',ref,flush=True)
    del a,refs
    status=''
    while True:
        line=retry(remote,'tail -1 bev-1000.log').decode().strip()
        if line!=status:print(line,flush=True);status=line
        if line.startswith('COMPLETE '):break
        if 'Error:' in line:raise RuntimeError(line)
        time.sleep(55)
    path=out/'remote-render.tar'
    retry(transfer,['bev-1000.log','bev-1000/cloud.npz'],path)
    with tarfile.open(path) as f:
        data=f.extractfile('bev-1000/cloud.npz').read()
        (out/'cloud-render.log').write_bytes(f.extractfile('bev-1000.log').read())
    assert hashlib.sha256(data).hexdigest()==line.split()[1] and len(data)==int(line.split()[2])
    file=out/'cloud.npz'
    file.write_bytes(data)
    with np.load(file) as c:
        ids=c['ids'].tolist()
        assert ids==json.loads((out/'samples-ids.json').read_text()) and len(set(ids))==1000
        a=c['arr_0']
    gen=verify(a)
    np.savez_compressed(out/'verified_gen_fps_1000.npz',a)
    (out/'verified.json').write_text(json.dumps(dict(reference_pixels=ref,generated_pixels=gen,archive=line.split()[1],count=1000),indent=2))
    print('VERIFIED',gen)
if __name__=='__main__':main()

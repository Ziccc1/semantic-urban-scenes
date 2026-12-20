"""Copy verified batches from this PrITTI instance, without changing the remote files."""
from pathlib import Path
import os, shlex
import hashlib,json,subprocess,tarfile,time,io,csv,gzip,datetime
dst=Path('outputs/benchmark/pritti-cloud-download')
dst.mkdir(parents=True,exist_ok=True)
# Use an SSH config alias for the user, host, port and identity file.
host = os.environ.get('PRITTI_SSH_HOST', '').strip()
results = os.environ.get('PRITTI_REMOTE_RESULTS', '').strip()
if not host or host.startswith('-') or not results.startswith('/'):
    raise SystemExit('Set PRITTI_SSH_HOST and PRITTI_REMOTE_RESULTS (absolute path to results).')
ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
       '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=4',
       '-o', 'ConnectTimeout=15', host]
prefix = 'cd ' + shlex.quote(results) + ' && '
def remote(cmd):
    return subprocess.check_output(ssh+[prefix+cmd],timeout=45)
def log(msg):
    x=f'{datetime.datetime.now().isoformat(timespec="seconds")} {msg}'
    print(x,flush=True)
    with (dst/'transfer.log').open('a') as f:print(x,file=f)
def transfer(paths,p):
    with p.open('wb') as out:
        subprocess.run(ssh+[prefix+'tar -cf - -T -'],input=('\n'.join(paths)+'\n').encode(),stdout=out,timeout=1200,check=True)
def files(i):
    k=('low','medium','high')[i%3]
    return [f'full/samples_cache/{k}/{i}/{x}.gz' for x in ('ground_raster','objects_vector')]
def batch(i):return f'full/batches/{i:05d}.json'
def part(lo,hi):
    path=dst/f'part-{lo:05d}-{hi-1:05d}.tar'
    tmp=path.with_suffix('.tmp')
    names=[batch(b) for b in range(lo,hi,96)]+[x for i in range(lo,hi) for x in files(i)]
    if not path.exists():transfer(names,tmp)
    digests={}
    with tarfile.open(path if path.exists() else tmp) as tar:
        if tar.getnames()!=names:raise ValueError('unexpected tar entries')
        for b in range(lo,hi,96):
            m=json.load(tar.extractfile(batch(b)))
            if (m['seed'],m['start'],m['end'],m['batch'])!=(b,b,min(b+96,hi),96):raise ValueError(m['start'])
            for i in range(b,m['end']):
                hashes=[]
                for name in files(i):
                    data=tar.extractfile(name).read()
                    if not gzip.decompress(data):raise ValueError(name)
                    hashes.append(hashlib.sha256(data).hexdigest())
                if hashes!=m['hashes'][i-b]:raise ValueError(i)
                digests[i]=hashes
    if not path.exists():tmp.replace(path)
    return digests
def retry(fn,*args):
    for j in range(5):
        try:return fn(*args)
        except Exception as e:
            log(str(e)[:320])
            if j==4: raise
            time.sleep(12)
if __name__=='__main__':
    allhash={}
    for lo in range(0,50000,1920):
        hi=min(50000,lo+1920)
        last=(hi-1)//96*96
        while b'READY' not in retry(remote,'test -f '+batch(last)+' && echo READY || tail -1 full-worker.log'):
            time.sleep(45)
        allhash.update(retry(part,lo,hi))
        log(f'verified {len(allhash)}/50000')
    while b'COMPLETE' not in retry(remote,'test -s full/manifest.csv && echo COMPLETE || tail -2 full-worker.log'):
        time.sleep(15)
    meta=dst/'metadata.tmp'
    retry(transfer,['full/manifest.csv','full/protocol.json','full.log','benchmark.json','full-worker.log'],meta)
    with tarfile.open(meta) as tf:
        rows=list(csv.DictReader(io.TextIOWrapper(tf.extractfile('full/manifest.csv'))))
        assert len(rows)==len(allhash)==50000
        for i,r in enumerate(rows):
            assert int(r['id'])==i and r['class']==('low','medium','high')[i%3] and int(r['seed'])==i//96*96 and [r['raster_sha256'],r['vector_sha256']]==allhash[i]
        for n in tf.getnames():(dst/Path(n).name).write_bytes(tf.extractfile(n).read())
    meta.replace(dst/'metadata.tar')
    log('COMPLETE: 50000 pairs verified against remote manifest')

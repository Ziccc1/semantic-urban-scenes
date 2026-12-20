"""Local cache and interruption test. No GPU and no writes to source caches."""
from pathlib import Path
import argparse
import gzip
import shutil
import tempfile
from unittest.mock import patch
import generate as g

def run(src):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        # The deployment manifest only exists after packaging. Keep the
        # production protocol guard intact in a source-only checkout.
        (d / "SHA256SUMS").write_text("resume test fixture\n")
        with patch.object(g, "ROOT", d):
            g.assign(d, 6, 100)
        for i in range(100):
            path = g.candidate(d/"samples_cache",i)
            path.mkdir(parents=True)
            for name in g.NAMES:
                dst = path/(name+".gz")
                if src:
                    shutil.copyfile(g.candidate(src,i)/dst.name,dst)
                else:
                    dst.write_bytes(gzip.compress(str(i).encode()))
        for s in range(0,100,6):
            end = min(100,s+6)
            assert not g.complete(d,s,end)
            h = [g.signatures(g.candidate(d/"samples_cache",i)) for i in range(s,end)]
            g.put(d/"batches"/f"{s:05d}.json",dict(start=s,end=end,seed=s,hashes=h))
            assert g.complete(d,s,end)
        g.validate(d,100)
        p=g.candidate(d/"samples_cache",99)/"objects_vector.gz"
        raw=p.read_bytes()
        p.write_bytes(raw[:11])
        assert not g.complete(d,96,100)
        p.unlink()
        assert not g.complete(d,96,100)
        p.write_bytes(gzip.compress(b"different data"))
        assert not g.complete(d,96,100)
        p.write_bytes(raw)
        assert g.complete(d,96,100)
        try:
            with patch.object(g, "ROOT", d):
                g.assign(d,12,100)
        except RuntimeError:
            pass
        else:
            raise AssertionError("a different batch size was accepted")
        print("OK: incomplete, missing, damaged, changed payload, recovery and protocol lock")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path,nargs="?")
    run(p.parse_args().source)

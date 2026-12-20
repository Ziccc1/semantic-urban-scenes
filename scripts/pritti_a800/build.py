"""Assemble only the inference files from this workspace. No KITTI scenes or credentials."""
from pathlib import Path
import hashlib
import shutil
import sys
import tarfile

here = Path(__file__).resolve().parent
repo = here.parents[1]
dest = repo/"outputs/benchmark/pritti-a800"
dest.mkdir(parents=True, exist_ok=True)
def copy(src, rel):
    path = dest/rel
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists() or path.read_bytes()!=src.read_bytes():
        shutil.copyfile(src,path)

def subtree(src,rel,extensions):
    for p in src.rglob("*"):
        if p.is_file() and p.suffix in extensions and "__pycache__" not in p.parts:
            copy(p,Path(rel)/p.relative_to(src))

if __name__=="__main__":
    upstream = repo/"third_party/pritti"
    subtree(upstream/"pritti","upstream/pritti",{".py",".yaml"})
    subtree(upstream/"scripts/preprocessing","upstream/scripts/preprocessing",{".sh"})
    copy(upstream/"LICENSE","upstream/LICENSE")
    copy(upstream/"README.md","upstream/README.md")
    p3d=repo/"third_party/pritti-runtime/pytorch3d/lib/python3.9/site-packages/pytorch3d"
    subtree(p3d,"vendor/pytorch3d",{".py",".so",".json"})
    subtree(repo.parent/"env/lib/python3.9/site-packages/kitti360scripts","vendor/kitti360scripts",{".py",".json"})
    subtree(repo/"weights/pritti/ldm_b","model",{".json",".safetensors"})
    copy(repo/"outputs/pritti-3d/cache/autoencoder_cache/min_max_values.json","cache/autoencoder_cache/min_max_values.json")
    # Upstream reads two canonical mesh templates at import time. Keep only their
    # type and topology, without poses, IDs, camera data or per-scene annotations.
    import xml.etree.ElementTree as ET
    xml = Path("data_3d_bboxes/train_full/2013_05_28_drive_0003_sync.xml")
    tree = ET.parse(repo.parent/"dataset/dataset"/xml)
    templates = ET.Element("opencv_storage")
    for label,n in [("vegetation",63),("car",None)]:
        obj=next(x for x in tree.getroot() if x.findtext("label")==label and
                 (n is None or int(x.findtext("vertices/rows"))==n))
        mesh=ET.SubElement(templates,"mesh")
        for key in ("label","vertices","faces"):
            mesh.append(obj.find(key))
    output=dest/"templates"/xml
    output.parent.mkdir(parents=True,exist_ok=True)
    ET.ElementTree(templates).write(output,encoding="utf-8")
    for path in here.iterdir():
        if path.is_file() and path.name in {"README.md", "run.sh", "setup.sh", "requirements.txt", "generate.py", "test_resume.py"}:
            copy(path,path.name)
    files=sorted(p for p in dest.rglob("*") if p.is_file() and "__pycache__" not in p.parts and
                 p.relative_to(dest).parts[0] in {"model","templates","vendor","upstream","cache","README.md","generate.py",
                 "run.sh","setup.sh","requirements.txt","test_resume.py","SHA256SUMS"})
    files=[p for p in files if p.name!="SHA256SUMS" and ("cache" not in p.relative_to(dest).parts or p.name=="min_max_values.json")]
    checks=dest/"SHA256SUMS"
    checks.write_bytes("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(dest).as_posix()}\n" for p in files).encode())
    if "--pack" in sys.argv:
        output=dest.with_suffix(".tar")
        with tarfile.open(output,"w") as archive:
            for p in files+[checks]:
                archive.add(p,arcname="pritti-a800/"+p.relative_to(dest).as_posix())
        print(output,output.stat().st_size)
    print(len(files))

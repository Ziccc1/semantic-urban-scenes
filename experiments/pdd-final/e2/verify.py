"""Verify repository E2 arrays and available existing owner ZIPs without scoring."""
import argparse
from hashlib import sha256
import gzip
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
FINE = (256, 256, 16)

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def digest(data):
    return sha256(data).hexdigest()

def check(data, entry):
    assert len(data) == entry["bytes"] and digest(data) == entry["sha256"]

def volume(repo, desc):
    payload = (repo / desc["path"]).read_bytes()
    check(payload, desc)
    raw = gzip.decompress(payload)
    assert digest(raw) == desc["decoded_sha256"]
    return np.frombuffer(raw, np.uint8).reshape(desc["shape"]).astype(desc["restore_dtype"],copy=False)

def verify(repo, zip_dir):
    catalog = read(HERE/"交接总索引.json")
    summary = {}
    for case, record in catalog["windows"].items():
        entry = read(HERE/record["index"])
        arrays = {k:volume(repo,v) for k,v in entry["remote_arrays"].items()}
        assert entry["common_mask"] is None and entry["paired_scores"] is None
        zip_info = record["owner_archive"]
        zip_name = zip_info.get("filename")
        valid = arrays.get("valid")
        archive_checked = False
        if zip_dir is not None and zip_name is not None:
            data = (zip_dir / zip_name).read_bytes()
            check(data,zip_info)
            with ZipFile(BytesIO(data)) as bundle:
                assert bundle.testzip() is None
                index_data = bundle.read("SHA256.json")
                assert digest(index_data)==zip_info["manifest_sha256"]
                for label, descriptor in json.loads(index_data).items():
                    check(bundle.read(label),descriptor)
                assert len(json.loads(index_data))==zip_info["payload_members"]
                original_valid = np.load(BytesIO(bundle.read("e2_arrays/pdd-fine-valid.npy")),allow_pickle=False)
                if valid is not None:
                    assert np.array_equal(valid,original_valid),case
                valid = original_valid
                support = np.load(BytesIO(bundle.read("e2_arrays/pdd-fine-support-on-ssd-grid.npy")),allow_pickle=False)
                assert np.array_equal(support,valid.reshape(128,2,128,2,8,2).any(axis=(1,3,5))),case
                aliases = {"coarse":"pdd-coarse-input", "medium":"pdd-medium-prediction",
                           "truth":"pdd-fine-reference", "F00":"pdd-fine-center-prediction",
                           "V3-reference":"pdd-fine-v3-prediction"}
                if case == "Town07_Heavy-000000":
                    aliases.update({"S1":"pdd-coarse-input","S2":"pdd-medium-prediction","GT":"pdd-fine-reference"})
                else:
                    aliases.update({"F01":"pdd-fine-f01-prediction","F10":"pdd-fine-f10-prediction","F11":"pdd-fine-f11-prediction"})
                for a, name in aliases.items():
                    if a in arrays:
                        frozen = np.load(BytesIO(bundle.read("e2_arrays/"+name+".npy")),allow_pickle=False)
                        assert np.array_equal(arrays[a],frozen), (case,a)
            archive_checked = True
        if valid is not None:
            assert valid.shape==FINE and valid.dtype==np.bool_
            assert int(valid.sum())==record["fine_valid_xyz"],case
            supported = valid.reshape(128,2,128,2,8,2).any(axis=(1,3,5))
            assert int(supported.sum())==record["projected_pdd_support_xyz"],case
            if "coverage" in arrays:
                assert arrays["coverage"].shape==FINE[:2] and np.all(arrays["coverage"]>0),case
        summary[case]={"repository_arrays_checked":len(arrays),"owner_zip_checked":archive_checked,
                       "pdd_mask_verified":valid is not None,"shared_mask_verified":False,"scoring_executed":False}
    return summary

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo",required=True,type=Path)
    cli.add_argument("--zip-dir",type=Path,help="Folder with all three owner-provided ZIPs")
    cli.add_argument("--output",type=Path)
    args=cli.parse_args()
    result=json.dumps(verify(args.repo.resolve(),args.zip_dir),indent=2)+"\n"
    if args.output:
        args.output.write_text(result,encoding="utf-8")
    print(result,end="")

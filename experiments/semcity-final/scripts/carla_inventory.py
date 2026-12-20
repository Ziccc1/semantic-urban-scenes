"""Read public ZIP central directories only, not training samples or weights."""
import json
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "methods/scene-scale-diffusion"))
from fetch_completion_frame import ARCHIVE_URL, RemoteZipReader


def inspect(name):
    url = ARCHIVE_URL.rsplit("/", 1)[0] + "/" + name + ".zip"
    with RemoteZipReader(url) as remote, zipfile.ZipFile(remote) as archive:
        entries = [item for item in archive.infolist()
                   if re.search(r"/Town\d+_(?:Light|Medium|Heavy)/cartesian/evaluation/(?:\d{6}\.(?:label|bin)|params\.json)$",
                                item.filename)]
        names = {item.filename for item in entries}
        labels = {p[:-6] for p in names if p.endswith(".label")}
        counts = {p[:-4] for p in names if p.endswith(".bin")}
        if not labels or labels != counts or any(p.rsplit("/", 1)[0]+"/params.json" not in names for p in labels):
            raise ValueError(f"Incomplete directory or unexpected layout: {name}")
        return dict(archive=url, etag=remote.etag, archive_bytes=remote.size,
                    sequences=sorted({p.split("/")[-4] for p in labels}), frames=len(labels),
                    required_members=len(entries), compressed_bytes=sum(i.compress_size for i in entries),
                    extracted_bytes=sum(i.file_size for i in entries))


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(inspect, ["train_cartesian_13", "train_cartesian_46", "test_cartesian"]))
    print(json.dumps(rows, indent=2))

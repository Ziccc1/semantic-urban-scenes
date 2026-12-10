"""Serve the project site and run the five local CarlaSC development frames."""

import argparse
import json
import os
import subprocess
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from PIL import Image

from export_completion_viewer import FRAMES, maps, read_arrays


ROOT = Path(__file__).resolve().parents[2]
FRAMES_ON_DISK = {FRAMES[0]: ROOT / "data/carlasc-completion-test-frame"}
for frame in FRAMES[1:]:
    _, density, frame_id = frame.split("-")
    FRAMES_ON_DISK[frame] = ROOT / "data/carlasc-completion-five" / f"Town10_{density.title()}-{frame_id}"


def run_completion(server, job, frame, pattern, percent):
    directory = server.result_dir / job["id"]
    try:
        directory.mkdir(parents=True)
        arrays = directory / "arrays"
        command = [
            str(server.args.inference_python), "-B", str(Path(__file__).with_name("complete_scene.py")),
            "--upstream", str(server.args.upstream), "--checkpoint", str(server.args.checkpoint),
            "--frame-dir", str(FRAMES_ON_DISK[frame]), "--output", str(arrays), "--seed", "42",
            "--observation-percent", str(percent), "--observation-pattern", pattern, "--thinning-seed", "0",
        ]
        with (directory / "inference.log").open("wb") as log:
            subprocess.run(command, cwd=ROOT, env=server.inference_env, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=180)
        tiles = maps(*read_arrays(arrays))
        height, width = tiles[0].shape[:2]
        sheet = Image.new("RGB", (width * len(tiles), height))
        for index, tile in enumerate(tiles):
            sheet.paste(Image.fromarray(tile), (index * width, 0))
        sheet.save(directory / "result.png")
        run = json.loads((arrays / "run.json").read_text(encoding="utf-8"))
        with server.job_lock:
            job.update(status="complete", iou=run["occupancy_iou"], elapsed_s=run["elapsed_s"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
        with server.job_lock:
            job.update(status="failed", error=str(error))


class CompletionHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    def send_json(self, status, value):
        body = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/api/ssd/job":
            self.send_error(404)
            return
        origin = f"http://127.0.0.1:{self.server.server_port}"
        if self.headers.get("Origin") != origin or self.headers.get_content_type() != "application/json":
            self.send_json(403, {"error": "请从本机项目网页提交任务。"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 1 <= size <= 1024:
                raise ValueError("Unexpected request size")
            request = json.loads(self.rfile.read(size))
            frame, pattern, percent = (request[key] for key in ("frame", "pattern", "percent"))
            if frame not in FRAMES_ON_DISK or pattern not in ("random", "sector") or percent not in (100, 50, 25):
                raise ValueError("Unknown inference setting")
        except (ValueError, KeyError, TypeError):
            self.send_json(400, {"error": "无效的补全设置。"})
            return
        with self.server.job_lock:
            active = self.server.job
            if active and active["status"] == "running":
                self.send_json(409, {"error": "已有补全任务在运行。"})
                return
            job = {"id": uuid4().hex, "status": "running"}
            self.server.job = job
            job_id = job["id"]
        threading.Thread(target=run_completion, args=(self.server, job, frame, pattern, percent),
                         daemon=True).start()
        self.send_json(202, {"id": job_id})

    def do_GET(self):
        if urlsplit(self.path).path in ("/docs/", "/docs/index.html"):
            html = (ROOT / "docs/index.html").read_bytes().replace(
                b"</head>", b'<meta name="ssd-local-inference" content="enabled">\n</head>', 1
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(html)
            return
        if self.path == "/api/ssd":
            self.send_json(200, {"available": True})
            return
        if self.path == "/api/ssd/job":
            with self.server.job_lock:
                job = self.server.job.copy() if self.server.job else None
            if job is None:
                self.send_json(404, {"error": "暂无任务。"})
                return
            log = self.server.result_dir / job["id"] / "inference.log"
            if log.is_file():
                job["log"] = log.read_text(encoding="utf-8", errors="replace")[-5000:]
            self.send_json(200, job)
            return
        if self.path.startswith("/api/ssd/result/"):
            with self.server.job_lock:
                job = self.server.job.copy() if self.server.job else None
            if not job or job["status"] != "complete" or self.path != f"/api/ssd/result/{job['id']}":
                self.send_error(404)
                return
            payload = (self.server.result_dir / job["id"] / "result.png").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        super().do_GET()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--inference-python", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    for name in ("upstream", "checkpoint", "inference_python"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    with ThreadingHTTPServer(("127.0.0.1", args.port), CompletionHandler) as server:
        server.args = args
        server.job_lock = threading.Lock()
        server.job = None
        server.result_dir = ROOT / "outputs/scene-scale-diffusion/web-jobs"
        server.inference_env = os.environ.copy()
        extra = server.inference_env.get("PYTHONPATH")
        server.inference_env["PYTHONPATH"] = os.pathsep.join(
            [str(args.upstream / ".deps"), *([extra] if extra else [])]
        )
        print(f"http://127.0.0.1:{args.port}/docs/#ssd-completion", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()

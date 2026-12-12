"""Local team-site runner with the SSD service's same-origin job/poll pattern."""
import argparse
from contextlib import suppress
from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import threading
from time import monotonic
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from experiment import (HERE, COARSE_CONTRACT, COARSE_REF, MAX_NPY, POLICIES, SAMPLE, SITE, collect_refinement, decode_coarse, dump,
                        environment, fusion, gpu_probe, package, prepare_chain, read, read_builtin,
                        sha, verify_sampling_files)

PREFIX = "/api/pdd"
JOB_URL = re.compile(r"/api/pdd/job/([a-f0-9]{32})(?:/([a-zA-Z0-9_.-]+))?$")
ACTIVE = {"queued", "running"}
WEB_FILES = {"experiment.js", "experiment.css"}


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_tail(path):
    if not path.is_file():
        return ""
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 6000))
        return stream.read(6000).decode("utf-8", errors="replace")


class Cancelled(Exception):
    pass


def stop_process(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill.exe", "/pid", str(process.pid), "/t", "/f"], capture_output=True,
                       check=False, timeout=20)
    else:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


class Jobs:
    def __init__(self, output, gpu_input=None):
        self.output = output
        self.output.mkdir(parents=True, exist_ok=True)
        self.gpu_input = gpu_input
        self.lock = threading.RLock()
        self.tasks = queue.Queue()
        self.records = {}
        self.events = {}
        # Only submitted jobs enter this queue. A restart never replays an old GPU task.
        for path in output.glob("*/task.json"):
            record = read(path)
            if record["status"] in ACTIVE:
                record.update(status="failed", phase="service_interrupted", finished_at=timestamp(),
                              error="服务结束时任务尚未完成。")
                dump(path, record)
            self.records[path.parent.name] = record
        self.worker = threading.Thread(target=self.serve_jobs, daemon=True)
        self.worker.start()

    def save(self, record):
        dump(self.output/record["id"]/"task.json", record)

    def append_log(self, path, message):
        with (path/"experiment.log").open("a", encoding="utf-8") as stream:
            stream.write(f"{timestamp()} {message}\n")

    def create(self, request):
        if not isinstance(request, dict):
            raise ValueError("请求必须为 JSON 对象。")
        kind = request.get("kind")
        source = request.get("source")
        policy = request.get("policy")
        if kind == "fusion":
            if set(request) != {"kind", "source", "policy"} or policy not in POLICIES or not isinstance(source,str):
                raise ValueError("请选择已登记的原生输入和融合策略。")
        elif kind == "refinement" and source in (SAMPLE, "upload"):
            required = {"kind", "source"} if source == SAMPLE else {"kind", "source", "coordinates", "npy_base64"}
            if set(request) != required:
                raise ValueError("真实粗输入缺少字段，或包含不支持的设置。")
            if source == SAMPLE:
                array = read_builtin()
                input_hash = COARSE_REF["sha256"]
            else:
                array, input_hash = decode_coarse(request["npy_base64"], request["coordinates"])
            policy = "F00"
        else:
            raise ValueError("请选择已登记的原生输入和融合策略。")
        with self.lock:
            parent = None
            if kind == "fusion" and source != SAMPLE:
                origin = self.records.get(source)
                if not origin or any(origin.get(key) != value for key,value in
                                     (("status","complete"),("kind","refinement"),("source",SAMPLE))):
                    raise ValueError("请选择已完成的 000609 真实细化任务。")
                if sha(self.output/source/"result.json") != origin["result_sha256"]:
                    raise ValueError("原生子块清单哈希校验失败。")
                parent = source
            if sum(r["status"] in ACTIVE for r in self.records.values()) >= 8:
                raise RuntimeError("任务队列已满，请等待已有任务完成。")
            identity = uuid4().hex
            directory = self.output/identity
            directory.mkdir()
            record = {"id": identity, "kind": kind, "source": source, "policy": policy, "created_at": timestamp()}
            if parent:
                record["parent_job"] = parent
            self.records[identity] = record
            if kind == "refinement":
                # Build both real commands now. An explicit POST /start and one local opt-in are still required.
                try:
                    plan = prepare_chain(directory, array, {"source": source, "original_npy_sha256": input_hash})
                except Exception as exc:
                    record.update(status="failed", phase="preflight", error=str(exc), finished_at=timestamp())
                    self.append_log(directory, record["error"])
                else:
                    record.update(status="validated", phase="plan_ready", phases=plan["stages"],
                                  input_sha256=plan["condition_sha256"], plan_sha256=sha(directory/"plan.json"))
                    self.append_log(directory, "真实粗输入校验通过；已构造 S2 → S3 命令，未启动模型。")
                self.save(record)
            else:
                record.update(status="queued", phase="fusion_queued")
                self.save(record)
                self.tasks.put(identity)
            return record.copy()

    def start(self, identity):
        with self.lock:
            record = self.records[identity]
            if record["status"] != "validated" or self.gpu_input != record["source"]:
                raise RuntimeError("该输入尚未获得本机单次 GPU 授权。")
            if sum(r["status"] in ACTIVE for r in self.records.values()) >= 8:
                raise RuntimeError("任务队列已满。")
            self.gpu_input = None
            record.update(status="queued", phase="gpu_queued")
            self.save(record)
            self.tasks.put(identity)
            return record.copy()

    def cancel(self, identity):
        with self.lock:
            record = self.records[identity]
            status = record["status"]
            if status == "running":
                self.events[identity].set()
                record["phase"] = "cancelling"
            elif status in {"queued", "validated"}:
                record.update(status="cancelled", phase="cancelled", finished_at=timestamp())
            else:
                raise RuntimeError("该任务已结束。")
            self.append_log(self.output/identity, "已请求取消。")
            self.save(record)
            return record.copy()

    def view(self, identity):
        with self.lock:
            record = self.records[identity].copy()
            record["start_allowed"] = record["status"] == "validated" and self.gpu_input == record["source"]
        directory = self.output/identity
        record["log"] = log_tail(directory/"experiment.log")
        for path in (directory/"s2/run.log", directory/"S3.console.log"):
            if path.is_file():
                record["log"] += f"\n[{path.relative_to(directory).as_posix()}]\n{log_tail(path)}"
        return record

    def fusion_sources(self):
        with self.lock:
            registry = {}
            for job in self.records.values():
                if job["kind"] == "refinement" and job["status"] == "complete" and job["source"] == SAMPLE:
                    registry[job["id"]] = {"id":job["id"],"sample":SAMPLE,"groups":{}}
            for job in sorted(self.records.values(),key=lambda r:r.get("finished_at","")):
                parent = job.get("parent_job")
                if parent in registry and job["status"] == "complete":
                    registry[parent]["groups"][job["policy"]] = job["id"]
            return list(registry.values())

    def set_phase(self, record, phase):
        with self.lock:
            if record["phase"] != "cancelling":
                record["phase"] = phase
                self.save(record)

    def run_chain(self, directory, record, cancelled, report):
        verify_sampling_files(full=True)
        probe = gpu_probe()
        dump(directory/"environment.json", probe)
        plan_file = directory/"plan.json"
        if sha(plan_file) != record["plan_sha256"]:
            raise ValueError("任务计划已变化。")
        plan = read(plan_file)
        if (sha(directory/"condition/real_0.txt") != plan["condition_sha256"] or
                sha(directory/"coarse.npy") != plan["array_sha256"] or
                any(sha(directory/name) != digest for name,digest in plan["loader_hashes"].items())):
            raise ValueError("任务粗输入已变化。")
        processes = {}
        for stage in ("S2", "S3"):
            if cancelled.is_set():
                raise Cancelled
            self.set_phase(record, stage)
            report(f"{stage} 开始（myenv，100 步）。")
            log = directory/f"{stage}.console.log"
            with log.open("xb") as stream:
                options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
                process = subprocess.Popen(plan["commands"][stage], cwd=directory, env=environment(),
                                           stdout=stream, stderr=subprocess.STDOUT, **options)
                begin = monotonic()
                processes[stage] = {"pid":process.pid, "started_at":timestamp(),
                                    "argv":plan["commands"][stage], "stdout_stderr":log.name}
                dump(directory/"stage_processes.json",processes)
                report(f"{stage} 进程 PID {process.pid}。")
                try:
                    while process.poll() is None:
                        if cancelled.wait(.2):
                            stop_process(process)
                            raise Cancelled
                        if monotonic() - begin > plan["estimated_timeout_s"]:
                            stop_process(process)
                            raise TimeoutError(f"{stage} 超过 {plan['estimated_timeout_s']} 秒。")
                finally:
                    processes[stage].update(exit_code=process.poll(),finished_at=timestamp(),wall_seconds=monotonic()-begin)
                    dump(directory/"stage_processes.json",processes)
                report(f"{stage} 进程退出码 {process.returncode}。")
                if process.returncode:
                    raise RuntimeError(f"{stage} 失败，见 {log.name}。")
        self.set_phase(record, "collecting")
        return collect_refinement(directory, plan, probe, report)

    def serve_jobs(self):
        while True:
            identity = self.tasks.get()
            if identity is None:
                return
            with self.lock:
                record = self.records[identity]
                if record["status"] != "queued":
                    continue
                record.update(status="running", phase="starting", started_at=timestamp())
                cancelled = self.events[identity] = threading.Event()
                self.save(record)
            directory = self.output/identity
            report = partial(self.append_log, directory)
            begin = monotonic()
            try:
                report(f"任务 {identity} 开始，输入 {record['source']}，策略 {record['policy']}。")
                if record["kind"] == "fusion":
                    self.set_phase(record, "cpu_fusion")
                    parent = self.output/record["parent_job"] if "parent_job" in record else None
                    summary = fusion(directory, record["policy"], report, parent)
                else:
                    summary = self.run_chain(directory, record, cancelled, report)
                if cancelled.is_set():
                    raise Cancelled
                self.set_phase(record, "packaging")
                summary.update(task_id=identity, elapsed_before_export_s=monotonic()-begin)
                report("计算与原生核验完成。")
                paths = package(directory, summary)
                result = {"status": "complete", "phase": "complete", "result_sha256": sha(directory/"result.json"),
                          "archive_sha256": paths["archive_sha256"]}
            except Cancelled:
                report("任务已取消。")
                result = {"status": "cancelled", "phase": "cancelled"}
            except Exception as exc:
                report(f"{type(exc).__name__}: {exc}")
                result = {"status": "failed", "phase": "failed", "error": str(exc)}
            with self.lock:
                if cancelled.is_set() and result["status"] == "complete":
                    result = {"status": "cancelled", "phase": "cancelled"}
                record.update(**result, finished_at=timestamp(), elapsed_s=monotonic()-begin)
                self.events.pop(identity)
                self.save(record)

    def shutdown(self):
        with self.lock:
            for identity, record in self.records.items():
                if record["status"] in ACTIVE:
                    self.cancel(identity)
        self.tasks.put(None)
        self.worker.join(timeout=40)


class SiteHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(SITE), **kwargs)

    def response(self, status, body, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def json_response(self, status, value):
        self.response(status, json.dumps(value, ensure_ascii=False, allow_nan=False).encode(), "application/json; charset=utf-8")

    def local_host(self):
        return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

    def do_POST(self):
        if not self.local_host() or self.headers.get("Origin") != f"http://127.0.0.1:{self.server.server_port}":
            return self.json_response(403, {"error": "请从同源本机实验网页提交。"})
        if self.headers.get_content_type() != "application/json":
            return self.json_response(415, {"error": "要求 application/json。"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= (MAX_NPY + 2)//3*4 + 2048:
                return self.json_response(413, {"error": "请求大小超限。"})
            self.connection.settimeout(15)
            value = json.loads(self.rfile.read(length))
            path = urlsplit(self.path).path
            service = self.server.jobs
            if path == PREFIX+"/job":
                result = service.create(value)
            else:
                match = JOB_URL.fullmatch(path)
                if not match or match[2] not in ("start", "cancel") or value != {}:
                    return self.json_response(404, {"error": "未知任务操作。"})
                result = (service.start if match[2] == "start" else service.cancel)(match[1])
            return self.json_response(202, result)
        except KeyError:
            return self.json_response(404, {"error": "任务不存在。"})
        except (ValueError, TypeError, OSError) as exc:
            return self.json_response(400, {"error": str(exc)})
        except RuntimeError as exc:
            return self.json_response(409, {"error": str(exc)})

    def do_HEAD(self):
        return self.do_GET()

    def do_GET(self):
        if not self.local_host():
            return self.send_error(403)
        path = urlsplit(self.path).path
        service = self.server.jobs
        if path == PREFIX:
            with service.lock:
                gpu = service.gpu_input
            return self.json_response(200, {"available": True, "gpu_input": gpu,
                                            "sample": SAMPLE, "coordinates": COARSE_CONTRACT, "max_npy_bytes": MAX_NPY,
                                            "fusion_sources":service.fusion_sources()})
        if path.startswith(PREFIX+"/"):
            match = JOB_URL.fullmatch(path)
            try:
                if not match:
                    raise KeyError
                identity, filename = match.groups()
                record = service.view(identity)
                if filename is None:
                    return self.json_response(200, record)
                directory = service.output/identity
                if record["status"] != "complete" or filename not in {
                    "result.json", "result.zip", "S1.u8.gz", "S2.u8.gz", "S3.u8.gz", "owner.u8.gz", "seam-delta.u8.gz"
                } or not (directory/filename).is_file():
                    raise KeyError
                mime = {"json": "application/json", "zip": "application/zip", "gz": "application/gzip"}
                return self.response(200, (directory/filename).read_bytes(), mime[filename.rsplit(".", 1)[1]])
            except KeyError:
                return self.json_response(404, {"error": "任务或结果不可用。"})
        if path in ("/", "/docs/", "/docs/index.html"):
            page = (SITE/"docs/index.html").read_bytes()
            panel = (HERE/"web/panel.html").read_bytes()
            anchor = b'<p class="pdd-advanced">'
            if anchor not in page:
                return self.send_error(500, "Missing PDD panel anchor")
            page = page.replace(anchor, panel + b"\n" + anchor, 1)
            return self.response(200, page, "text/html; charset=utf-8")
        name = path.removeprefix("/pdd-experiment/")
        if path.startswith("/pdd-experiment/") and name in WEB_FILES:
            return self.response(200, (HERE/"web"/name).read_bytes(), mimetypes.guess_type(name)[0])
        if not self.static_file(path):
            return self.send_error(404)
        if self.command == "HEAD":
            return super().do_HEAD()
        return super().do_GET()

    def static_file(self, request_path):
        if request_path.split("/")[1] not in {"docs","examples","methods"}:
            return False
        parts = unquote(request_path).split("/")[1:]
        if any(p in ("", ".", "..") or "\\" in p or ":" in p or "\x00" in p for p in parts):
            return False
        path = SITE.joinpath(*parts).resolve()
        return path.is_relative_to(SITE) and path.is_file()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8786)
    parser.add_argument("--gpu-input", choices=[SAMPLE, "upload"], help="Allow one manually started job for this input")
    parser.add_argument("--check-gpu", action="store_true", help="Hash checkpoints and inspect CUDA without sampling")
    args = parser.parse_args()
    if args.check_gpu:
        try:
            probe = {"presets": verify_sampling_files(full=True), "gpu": gpu_probe()}
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            parser.exit(2, f"PDD GPU 配置检查失败：{exc}\n")
        print(json.dumps(probe, indent=2))
        return
    with ThreadingHTTPServer(("127.0.0.1", args.port), SiteHandler) as server:
        server.jobs = Jobs(SITE/"outputs/pdd-web-jobs", args.gpu_input)
        print(f"http://127.0.0.1:{server.server_port}/docs/?method=pdd#methods", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.jobs.shutdown()


if __name__ == "__main__":
    main()

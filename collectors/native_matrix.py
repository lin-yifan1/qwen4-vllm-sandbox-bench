#!/usr/bin/env python3
"""Execute the explicitly native matrix, preserving raw telemetry per experiment."""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import aiohttp
import yaml

from native_workload import proc_snapshot

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def cgroup_snapshot():
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(":")[-1].lstrip("/")
    return {name: (cg / name).read_text() for name in
            ("memory.current", "memory.max", "memory.stat", "memory.events", "pids.current", "pids.max", "cpu.max")}


async def stop(proc):
    if proc.returncode is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(proc.wait(), 45)
        except asyncio.TimeoutError:
            os.killpg(proc.pid, signal.SIGKILL)
            await proc.wait()


async def ready(port, proc, timeout=900):
    deadline = time.monotonic() + timeout
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=2)) as client:
        while time.monotonic() < deadline:
            if proc.returncode is not None:
                raise RuntimeError(f"Service on {port} exited {proc.returncode}")
            try:
                async with client.get(f"http://127.0.0.1:{port}/health") as response:
                    if response.status == 200:
                        return
            except (aiohttp.ClientError, asyncio.TimeoutError):
                pass
            await asyncio.sleep(2)
    raise TimeoutError(f"Service on {port} was not ready after {timeout}s")


def records(out, prefix):
    for path in sorted(out.glob(prefix + "_part*.jsonl.gz")):
        with gzip.open(path, "rt") as stream:
            for line in stream:
                yield json.loads(line)


def validate(out, exp):
    files = list(out.glob("*.gz"))
    for path in files:
        if path.stat().st_size > 45 * 1024 * 1024:
            raise RuntimeError(f"Shard exceeds 45 MiB: {path}")
        with gzip.open(path, "rb") as stream:
            while stream.read(1024 * 1024):
                pass
    requests = list(records(out, "requests"))
    if len(requests) != exp["episodes"] * 3:
        raise RuntimeError(f"Expected {exp['episodes'] * 3} requests, found {len(requests)}")
    if not all(row["http_status"] == 200 and row["ttft_ms"] is not None and
               row["chunk_mono_ns"] and not row["error"] and row["finish_reason"] != "length" for row in requests):
        raise RuntimeError("Request failures or missing stream timing")
    backends = sorted({row["backend_instance_id"] for row in requests})
    if backends != list(range(exp["dp"])):
        raise RuntimeError(f"Some engines received no requests: {backends}")
    systems = list(records(out, "sys_metrics"))
    if not systems or not all(len(row["gpus"]) == 8 and
                              row["sandbox_cgroups"]["active_sandbox_count"] == 0 for row in systems):
        raise RuntimeError("Invalid GPU/native host telemetry")
    if not list(records(out, "vllm_prom")):
        raise RuntimeError("Missing Prometheus telemetry")
    result = {"gzip_integrity": "passed", "shards": len(files), "successful_requests": len(requests),
              "episodes": exp["episodes"], "backend_ids_used": backends, "container_count": 0}
    if "replay" not in exp:
        episodes = json.loads((out / "episodes.json").read_text())
        if len(episodes) != exp["episodes"] or not all(row["status"] == "passed" for row in episodes):
            raise RuntimeError("Native episodes failed")
        events = list(records(out, "native_events"))
        starts = {row["pid"]: row for row in events if row["event"] == "process_start"}
        exits = [row for row in events if row["event"] == "process_exit"]
        if len(exits) != 2 * exp["episodes"] or any(row["exit_code"] for row in exits):
            raise RuntimeError("Missing or failed build/test subprocesses")
        overlap = any(starts[row["pid"]]["mono_ns"] < request["t_done_mono_ns"] and
                      row["mono_ns"] > request["t_first_token_mono_ns"]
                      for row in exits for request in requests)
        if not overlap:
            raise RuntimeError("Workload execution never overlapped model streaming")
        samples = list(records(out, "native_process_metrics"))
        if not any(row["processes"] for row in samples):
            raise RuntimeError("Missing native process telemetry")
        expected_node = exp.get("task_numa_node")
        if expected_node is not None:
            policies = [policy for row in samples for process in row["processes"]
                        for policy in process.get("numa_policies", [])]
            if f"bind:{expected_node}" not in policies:
                raise RuntimeError("Task memory binding was not observed")
        result.update(native_commands_passed=len(exits), workload_overlapped_inference=overlap)
    return result


class Matrix:
    def __init__(self, args):
        self.args = args
        self.base = args.run_dir / args.matrix_subdir
        self.assets = args.asset_root
        self.python = self.assets / "envs/harbor/bin/python"
        self.progress_path = self.base / "PROGRESS.json"
        self.progress = json.loads(self.progress_path.read_text()) if self.progress_path.exists() else {
            "scope": "Native synthetic compile/test resource experiments; not original Harbor/Terminal-Bench",
            "push_policy": "disabled_by_user", "experiments": {}}
        self.invariants = yaml.safe_load((ROOT / "configs/exp_matrix.yaml").read_text())["invariants"]
        self.template = json.loads((args.run_dir / "native_smoke/exp_manifest.json").read_text())

    def update(self, exp, status):
        self.progress["experiments"][exp["exp_id"]] = status
        self.progress["updated_at_utc"] = now()
        save(self.progress_path, self.progress)

    async def engine(self, exp, gpu, manifest, out):
        node = None
        if exp["numa"] in ("colocate_same_socket", "split_vllm_node0_sandboxes_node1"):
            node = 0
        elif exp["numa"] == "numa_local_per_gpu_vllm":
            node = 0 if gpu < 4 else 1
        argv = list(self.template["vllm_argv"])
        argv[argv.index("--port") + 1] = str(18000 + gpu)
        argv += ["--no-numa-bind"]
        if node is not None:
            argv = ["numactl", f"--cpunodebind={node}", f"--membind={node}", *argv]
        overrides = {**self.template["env_overrides"], "CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": "1"}
        env = {**os.environ, **overrides}
        env["PATH"] = self.template["path_prefix"] + ":" + env["PATH"]
        log = self.assets / f"scratch/{self.args.matrix_subdir}/{exp['exp_id']}_gpu{gpu}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as stream:
            proc = await asyncio.create_subprocess_exec(*argv, env=env, stdout=stream,
                                                        stderr=asyncio.subprocess.STDOUT, start_new_session=True)
        manifest["engines"].append({"gpu": gpu, "numa_node": node, "argv": argv,
                                    "env_overrides": overrides, "pid": proc.pid, "log": str(log),
                                    "launched_at_utc": now()})
        save(out / "exp_manifest.json", manifest)
        return proc

    async def experiment(self, exp):
        name = exp["exp_id"]
        out = self.base / name
        if out.exists():
            raise FileExistsError(f"Refusing to overwrite existing experiment {out}")
        out.mkdir()
        manifest = {**exp, "status": "starting", "start_at_utc": now(), "engines": [],
                    "scope": self.progress["scope"], "invariants": self.invariants,
                    "kv_cache_dtype": "nvfp4", "fresh_engines": True, "container_count": 0,
                    "host_cgroup_before": cgroup_snapshot(), "workload_manifest": "../locked_tasks.json",
                    "workload_sha256": hashlib.sha256((ROOT / "collectors/native_workload.py").read_bytes()).hexdigest(),
                    "git_head_at_start": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()}
        self.update(exp, {"status": "starting", "start_at_utc": now()})
        print(f"START {name} dp={exp['dp']} concurrency={exp['concurrency']}", flush=True)
        engines, recorder, client = [], None, None
        try:
            gpu_memory = subprocess.check_output([
                "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
            if any(int(value) > 100 for value in gpu_memory.split()):
                raise RuntimeError("GPUs are occupied before fresh engine startup")
            # Load at most two model copies concurrently to bound transient CPU RAM/JIT pressure.
            for gpu in range(exp["dp"]):
                engines.append(await self.engine(exp, gpu, manifest, out))
                if gpu % 2 == 1 or gpu == exp["dp"] - 1:
                    first = gpu - 1 if gpu % 2 else gpu
                    await asyncio.gather(*(ready(18000 + index, engines[index]) for index in range(first, gpu + 1)))
                    print(f"READY {name} gpus={list(range(first, gpu+1))}", flush=True)
            manifest["engines_ready_at_utc"] = now()
            save(out / "engine_processes_ready.json", await asyncio.to_thread(
                proc_snapshot, {proc.pid: f"vllm_gpu{i}" for i, proc in enumerate(engines)}, True))
            recorder_argv = [str(self.python), str(ROOT / "collectors/recorder.py"), "--exp-id", name,
                             "--out-dir", str(out), "--backends",
                             ",".join(f"http://127.0.0.1:{18000 + i}" for i in range(exp["dp"])),
                             "--disable-container-telemetry", "--save-replay-corpus"]
            with (out / "recorder.log").open("w") as stream:
                recorder = await asyncio.create_subprocess_exec(*recorder_argv, stdout=stream,
                                                                stderr=asyncio.subprocess.STDOUT, start_new_session=True)
            await ready(18800, recorder, 30)
            manifest.update(recorder_argv=recorder_argv, recorder_pid=recorder.pid,
                            workload_started_at_utc=now(), status="running")
            if "replay" in exp:
                source = self.base / exp["replay"]
                if json.loads((source / "exp_manifest.json").read_text())["status"] != "passed":
                    raise RuntimeError("Source live experiment did not pass validation")
                argv = [str(self.python), str(ROOT / "collectors/replayer.py"), "--corpus-dir", str(source),
                        "--proxy-url", "http://127.0.0.1:18800", "--concurrency", str(exp["concurrency"])]
            else:
                argv = [str(self.python), str(ROOT / "collectors/native_workload.py"), "--exp-id", name,
                        "--tasks-json", str(self.base / "locked_tasks.json"), "--out-dir", str(out),
                        "--scratch-dir", str(self.assets / "scratch" / self.args.matrix_subdir), "--episodes", str(exp["episodes"]),
                        "--concurrency", str(exp["concurrency"]), "--attempts", str(exp.get("attempts", 1))]
                if "task_numa_node" in exp:
                    argv += ["--task-numa-node", str(exp["task_numa_node"])]
            manifest["client_argv"] = argv
            save(out / "exp_manifest.json", manifest)
            self.update(exp, {"status": "running", "start_at_utc": manifest["start_at_utc"]})
            with (out / "client.log").open("w") as stream:
                client = await asyncio.create_subprocess_exec(*argv, stdout=stream,
                                                              stderr=asyncio.subprocess.STDOUT, start_new_session=True)
            manifest["client_exit_code"] = await asyncio.wait_for(client.wait(), 2100)
            manifest["workload_ended_at_utc"] = now()
            if client.returncode:
                raise RuntimeError(f"Native client exited {client.returncode}; see client.log")
            await stop(recorder)
            manifest["validation"] = await asyncio.to_thread(validate, out, exp)
            manifest["status"] = "passed"
        except Exception as exc:
            manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            print(f"FAILED {name}: {manifest['error']}", flush=True)
        finally:
            if client:
                await stop(client)
            if recorder:
                await stop(recorder)
            await asyncio.gather(*(stop(proc) for proc in engines))
            for item in manifest["engines"]:
                log = Path(item["log"])
                if log.exists():
                    (out / f"engine_gpu{item['gpu']}_tail.log").write_text("\n".join(log.read_text(errors="replace").splitlines()[-300:]) + "\n")
            manifest.update(end_at_utc=now(), host_cgroup_after=cgroup_snapshot())
            save(out / "exp_manifest.json", manifest)
            self.update(exp, {key: manifest[key] for key in
                             ("status", "start_at_utc", "end_at_utc", "validation", "error") if key in manifest})
        print(f"END {name} {manifest['status']}", flush=True)
        # User authorized local commits, explicitly prohibited pushing.
        oversized = [str(path) for path in (ROOT / "data").rglob("*")
                     if path.is_file() and path.stat().st_size > 49 * 1024 * 1024]
        if oversized:
            raise RuntimeError(f"Commit size guard failed: {oversized}")
        subprocess.run(["git", "add", str(self.base)], cwd=ROOT, check=True)
        subprocess.run(["git", "commit", "-m", f"data: record {name} native experiment"], cwd=ROOT, check=True)
        return manifest["status"] == "passed"

    async def run(self):
        oracle = json.loads((self.base / "oracle/episodes.json").read_text())
        if len(oracle) != 20 or not all(item["status"] == "passed" for item in oracle):
            raise RuntimeError("Twenty native oracle checks must pass before the matrix")
        expected = json.loads((self.base / "workload_hashes.json").read_text())
        for filename, digest in expected.items():
            if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"Frozen workload changed: {filename}")
        experiments = yaml.safe_load((ROOT / "configs/native_exp_matrix.yaml").read_text())["experiments"]
        successful = True
        for exp in experiments:
            if self.args.experiments and exp["exp_id"] not in self.args.experiments:
                continue
            if self.progress["experiments"].get(exp["exp_id"], {}).get("status") == "passed":
                continue
            successful = await self.experiment(exp) and successful
        return 0 if successful else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--matrix-subdir", default="native_matrix")
    parser.add_argument("--experiments", nargs="*")
    raise SystemExit(asyncio.run(Matrix(parser.parse_args()).run()))

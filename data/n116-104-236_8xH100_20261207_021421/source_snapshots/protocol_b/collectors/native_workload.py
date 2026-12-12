#!/usr/bin/env python3
"""Bounded native build/test trajectories and separate process telemetry.

Only checked-in argv is executed. Model-generated shell text is never executed.
The workspaces and process groups are not a security sandbox.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import signal
import sys
import time

import aiohttp

from recorder import ChatSSEAccumulator, RollingGzipJsonlWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from workloads.native_cpp.prepare import prepare


def proc_snapshot(roots: dict, with_numa: bool) -> list[dict]:
    result, seen = [], set()
    pending = [(pid, sid) for pid, sid in roots.items()]
    while pending:
        pid, sid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        base = Path(f"/proc/{pid}")
        try:
            pending.extend((int(child), sid) for child in
                           (base / f"task/{pid}/children").read_text().split())
            raw_stat = (base / "stat").read_text()
            stat = raw_stat[raw_stat.rfind(")") + 2:].split()
            status = dict(line.split(":", 1) for line in (base / "status").read_text().splitlines())
            row = {"pid": pid, "session_id": sid, "comm": (base / "comm").read_text().strip(),
                   "ppid": int(stat[1]), "pgrp": int(stat[2]), "state": stat[0],
                   "starttime_ticks": int(stat[19]), "utime_ticks": int(stat[11]),
                   "stime_ticks": int(stat[12]), "rss_bytes": int(stat[21]) * os.sysconf("SC_PAGE_SIZE"),
                   "cpu_allowed_list": status["Cpus_allowed_list"].strip(),
                   "mem_allowed_list": status["Mems_allowed_list"].strip()}
            row["io"] = {k: int(v) for k, v in
                         (line.split(":", 1) for line in (base / "io").read_text().splitlines())}
            if with_numa:
                nodes, policies = {}, set()
                for line in (base / "numa_maps").read_text().splitlines():
                    parts = line.split()
                    policies.add(parts[1])
                    for item in parts:
                        key, _, value = item.partition("=")
                        if key.startswith("N") and key[1:].isdigit():
                            nodes[key] = nodes.get(key, 0) + int(value)
                row.update(numa_pages=nodes, numa_policies=sorted(policies))
            result.append(row)
        except (OSError, ValueError, IndexError, KeyError):
            # Short-lived compiler subprocesses can exit during sampling.
            continue
    return result


class NativeClient:
    def __init__(self, args):
        self.args = args
        self.out = args.out_dir
        self.out.mkdir(parents=True, exist_ok=True)
        self.roots = {}
        self.events = RollingGzipJsonlWriter(self.out, "native_events")
        self.metrics = RollingGzipJsonlWriter(self.out, "native_process_metrics")
        self.responses = RollingGzipJsonlWriter(self.out, "native_responses")
        self.stopped = asyncio.Event()
        self.sem = asyncio.Semaphore(args.concurrency)

    def event(self, event, **fields):
        self.events.write({"schema_version": "native-1.0", "mono_ns": time.monotonic_ns(),
                           "wall_unix_ns": time.time_ns(), "event": event, **fields})

    async def sample(self):
        tick = 0
        while not self.stopped.is_set():
            start = time.monotonic()
            roots = dict(self.roots)
            rows = await asyncio.to_thread(proc_snapshot, roots, tick % 10 == 0)
            self.metrics.write({"schema_version": "native-1.0", "mono_ns": int(start * 1e9),
                                "wall_unix_ns": time.time_ns(), "clk_tck": os.sysconf("SC_CLK_TCK"),
                                "active_task_roots": len(roots), "processes": rows})
            tick += 1
            await asyncio.sleep(max(.005, .1 - (time.monotonic() - start)))

    async def command(self, sid, phase, workdir, argv):
        if self.args.task_numa_node is not None:
            argv = ["numactl", f"--cpunodebind={self.args.task_numa_node}",
                    f"--membind={self.args.task_numa_node}", *argv]
        proc = await asyncio.create_subprocess_exec(
            *argv, cwd=workdir, env={**os.environ, "OMP_NUM_THREADS": "1"},
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, start_new_session=True)
        self.roots[proc.pid] = sid
        self.event("process_start", session_id=sid, phase=phase, pid=proc.pid,
                   argv=argv, workdir=str(workdir))
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), 600)
        finally:
            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await proc.wait()
            self.roots.pop(proc.pid, None)
        result = {"exit_code": proc.returncode, "stdout": stdout.decode(errors="replace"),
                  "stderr": stderr.decode(errors="replace")}
        self.event("process_exit", session_id=sid, phase=phase, pid=proc.pid, **result)
        if proc.returncode:
            raise RuntimeError(f"{phase} exited {proc.returncode}: {result}")
        return result

    async def complete(self, client, sid, messages, phase=None):
        body = {"model": "Qwen/Qwen4-35B-A3B-FP8", "messages": messages, "temperature": .6,
                "top_p": .95, "max_tokens": 8192, "stream": True,
                "stream_options": {"include_usage": True}}
        if phase:
            body.update(tool_choice="auto", tools=[{"type": "function", "function": {
                "name": "native_tool", "description": "Run the reviewed project build or verification command.",
                "parameters": {"type": "object", "properties": {
                    "phase": {"type": "string", "enum": ["build", "test"]}},
                    "required": ["phase"], "additionalProperties": False}}}])
        acc = ChatSSEAccumulator()
        async with client.post(self.args.proxy_url + "/v1/chat/completions", json=body,
                               headers={"x-session-id": sid}) as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {await response.text()}")
            async for raw in response.content:
                if raw.startswith(b"data:") and raw[5:].strip() != b"[DONE]":
                    obj = json.loads(raw[5:])
                    self.responses.write({"session_id": sid, "phase": phase or "report",
                                          "mono_ns": time.monotonic_ns(), "sse": obj})
                    if obj.get("error"):
                        raise RuntimeError(str(obj["error"]))
                    acc.feed_sse_json(obj, time.monotonic_ns())
        message = acc.to_chat_completion_response()["choices"][0]["message"]
        if acc.finish_reason == "length":
            raise RuntimeError("Truncated model response")
        return message

    async def episode(self, client, index, task):
        async with self.sem:
            sid = f"{self.args.exp_id}_{index:03d}"
            workdir = self.args.scratch_dir / sid
            result = {"session_id": sid, "task_id": task["task_id"], "start_mono_ns": time.monotonic_ns()}
            self.event("workspace_create_start", session_id=sid, task_id=task["task_id"])
            try:
                async with asyncio.timeout(900):
                    await asyncio.to_thread(prepare, workdir, task)
                    self.event("workspace_create_end", session_id=sid, workdir=str(workdir))
                    if self.args.oracle:
                        await self.command(sid, "build", workdir, ["/usr/bin/make", "-j2"])
                        test = await self.command(sid, "test", workdir, ["./native_check"])
                    else:
                        prompt = ("Validate this local C++ project. First call native_tool with phase=build. "
                                  "After the build result call native_tool with phase=test. After both commands "
                                  "succeed, report PASS followed by a concise explanation (about 80 words) of "
                                  "what the tests verified. Do not invent test outputs or call additional tools.\n"
                                  f"Task: {json.dumps(task, sort_keys=True)}\n"
                                  "Build: make -j2. Test: ./native_check.\nMain source:\n" +
                                  (workdir / "main.cpp").read_text())
                        messages = [{"role": "user", "content": prompt}]
                        for phase, argv in [("build", ["/usr/bin/make", "-j2"]), ("test", ["./native_check"])]:
                            message = await self.complete(client, sid, messages, phase)
                            calls = message.get("tool_calls", [])
                            if len(calls) != 1 or calls[0]["function"]["name"] != "native_tool" or \
                                    json.loads(calls[0]["function"]["arguments"]) != {"phase": phase}:
                                raise RuntimeError(f"Unexpected tool response: {message}")
                            test = await self.command(sid, phase, workdir, argv)
                            messages.extend([message, {"role": "tool", "tool_call_id": calls[0]["id"],
                                                        "content": json.dumps(test)}])
                        report = await self.complete(client, sid, messages)
                        result["final_response"] = report
                        if "PASS" not in (report.get("content") or ""):
                            raise RuntimeError("Final report missing PASS")
                    result["verification"] = json.loads(test["stdout"])
                    if result["verification"]["status"] != "passed" or result["verification"]["seed"] != task["seed"]:
                        raise RuntimeError("Native verification mismatch")
                    result["status"] = "passed"
            except Exception as exc:
                result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            result["end_mono_ns"] = time.monotonic_ns()
            self.event("episode_end", **result)
            print(json.dumps({k: result[k] for k in ("session_id", "status", "error") if k in result}), flush=True)
            return result

    async def run(self):
        tasks = json.loads(self.args.tasks_json.read_text())
        if self.args.attempts > 1:
            episodes = [task for task in tasks[:self.args.episodes // self.args.attempts]
                        for _ in range(self.args.attempts)]
        else:
            episodes = [tasks[i % len(tasks)] for i in range(self.args.episodes)]
        assert len(episodes) == self.args.episodes
        sampler = asyncio.create_task(self.sample())
        try:
            async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                             timeout=aiohttp.ClientTimeout(total=900)) as client:
                results = await asyncio.gather(*[self.episode(client, i, task) for i, task in enumerate(episodes)])
            (self.out / "episodes.json").write_text(json.dumps(results, indent=2) + "\n")
            return 0 if all(result["status"] == "passed" for result in results) else 1
        finally:
            self.stopped.set()
            await sampler
            for writer in (self.events, self.metrics, self.responses):
                writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--scratch-dir", type=Path, required=True)
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--proxy-url", default="http://127.0.0.1:18800")
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--task-numa-node", type=int)
    parser.add_argument("--oracle", action="store_true")
    args = parser.parse_args()

    async def run_with_signals():
        task = asyncio.current_task()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, task.cancel)
        return await NativeClient(args).run()

    return asyncio.run(run_with_signals())


if __name__ == "__main__":
    raise SystemExit(main())

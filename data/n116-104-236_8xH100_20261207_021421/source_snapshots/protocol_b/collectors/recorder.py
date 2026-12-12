#!/usr/bin/env python3
"""
Unified Telemetry Recorder & OpenAI Streaming Proxy (`collectors/recorder.py`).

Responsibilities (Scientific Measurement Invariant):
1. OpenAI-compatible reverse proxy (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`)
   with session-sticky DP routing across 1..N backend vLLM instances.
2. Captures exact `CLOCK_MONOTONIC_NS` (`time.monotonic_ns()`) for request send, TTFT, every
   streamed token/MTP burst chunk (`chunk_mono_ns`), and completion.
   - Supports `--force-upstream-stream` (default enabled): even if an agent client requests
     `stream: false`, the proxy streams from vLLM upstream to capture exact TTFT and per-step
     ITL arrays, then reassembles a standard non-streaming OpenAI JSON response for the client.
3. Aligned background samplers sharing the exact same `time.monotonic_ns()` clock:
   - `vllm_prom`: scrapes raw Prometheus `/metrics` from all vLLM instances every 500ms.
   - `sys_metrics`: samples GPUs (NVML, incl. PCIe Rx/Tx KB/s), Host CPU/RAM/vmstat/NUMA/NVMe,
     and active Docker sandbox cgroups every 100ms.
   - `sandbox_events`: subscribes to `docker events` for nanosecond container lifecycle tracking.
4. Rolling Sharded Gzip Writer: automatically rotates `*_part000.jsonl.gz` -> `*_part001.jsonl.gz`
   at 45 MiB compressed size so no file ever approaches GitHub's 100 MiB limit.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import gzip
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from aiohttp import ClientSession, ClientTimeout, TCPConnector, web

try:
    import pynvml  # provided by nvidia-ml-py

    HAS_NVML = True
except Exception:
    HAS_NVML = False

SCHEMA_VERSION = "1.0"
DEFAULT_MAX_SHARD_MIB = 45


class RollingGzipJsonlWriter:
    """Writes JSONL records to gzip shards capped strictly at `max_shard_bytes` compressed."""

    def __init__(self, out_dir: Path, prefix: str, max_shard_mib: int = DEFAULT_MAX_SHARD_MIB) -> None:
        self.out_dir = out_dir
        self.prefix = prefix
        self.max_shard_bytes = int(max_shard_mib * 1024 * 1024)
        self.shard_idx = 0
        self._raw_fh: Optional[Any] = None
        self._gz_fh: Optional[gzip.GzipFile] = None
        self._records_since_flush = 0
        self._closed = False
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._open_next_shard()

    def _open_next_shard(self) -> None:
        self._close_current()
        shard_path = self.out_dir / f"{self.prefix}_part{self.shard_idx:03d}.jsonl.gz"
        self._raw_fh = open(shard_path, "wb")
        self._gz_fh = gzip.GzipFile(filename="", mode="wb", fileobj=self._raw_fh, compresslevel=6, mtime=0)
        self.shard_idx += 1
        self._records_since_flush = 0

    def write(self, record: Dict[str, Any]) -> None:
        if self._closed or self._gz_fh is None or self._raw_fh is None:
            return
        line = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        self._gz_fh.write(line)
        self._records_since_flush += 1
        if self._records_since_flush >= 32:
            self._gz_fh.flush()
            self._raw_fh.flush()
            self._records_since_flush = 0
            if self._raw_fh.tell() >= self.max_shard_bytes:
                self._open_next_shard()

    def flush(self) -> None:
        if not self._closed and self._gz_fh is not None and self._raw_fh is not None:
            self._gz_fh.flush()
            self._raw_fh.flush()
            if self._raw_fh.tell() >= self.max_shard_bytes:
                self._open_next_shard()

    def _close_current(self) -> None:
        if self._gz_fh is not None:
            try:
                self._gz_fh.close()
            except Exception:
                pass
            self._gz_fh = None
        if self._raw_fh is not None:
            try:
                self._raw_fh.close()
            except Exception:
                pass
            self._raw_fh = None

    def close(self) -> None:
        self._closed = True
        self._close_current()


class SessionStickyRouter:
    """Routes multi-turn agent sessions consistently to the same DP vLLM backend."""

    def __init__(self, backends: List[str]) -> None:
        self.backends = [b.rstrip("/") for b in backends]
        self.session_to_idx: Dict[str, int] = {}
        self.active_reqs: List[int] = [0] * len(self.backends)
        self.session_last_done_ns: Dict[str, int] = {}
        self.session_turn_counter: Dict[str, int] = defaultdict(int)

    def extract_session_id(self, headers: Any, body: Dict[str, Any]) -> str:
        for hdr in ("x-session-id", "x-trajectory-id", "x-task-id", "x-episode-id"):
            val = headers.get(hdr)
            if val:
                return str(val)
        if isinstance(body.get("user"), str) and body["user"]:
            return body["user"]
        meta = body.get("metadata")
        if isinstance(meta, dict):
            for k in ("session_id", "trajectory_id", "task_id", "episode_id"):
                if meta.get(k):
                    return str(meta[k])
        # Fallback: hash initial task anchor (system prompt + first user message) so all turns
        # (and K-way sibling rollouts of the same task) hit the same GPU prefix cache.
        msgs = body.get("messages")
        if isinstance(msgs, list) and msgs:
            anchor = msgs[: min(2, len(msgs))]
            digest = hashlib.blake2b(
                json.dumps(anchor, sort_keys=True, ensure_ascii=False).encode("utf-8"),
                digest_size=8,
            ).hexdigest()
            return f"anchor_{digest}"
        prompt = body.get("prompt")
        if isinstance(prompt, str) and prompt:
            digest = hashlib.blake2b(prompt[:1024].encode("utf-8"), digest_size=8).hexdigest()
            return f"prompt_{digest}"
        return f"anon_{uuid.uuid4().hex[:12]}"

    def pick_backend(self, session_id: str) -> Tuple[int, str]:
        if len(self.backends) == 1:
            return 0, self.backends[0]
        idx = self.session_to_idx.get(session_id)
        if idx is None:
            # Assign new session to backend with fewest currently active in-flight requests
            # (tie-break by fewest bound sessions).
            counts_by_idx = CounterMap(self.session_to_idx, len(self.backends))
            idx = min(range(len(self.backends)), key=lambda i: (self.active_reqs[i], counts_by_idx[i]))
            self.session_to_idx[session_id] = idx
        return idx, self.backends[idx]


def CounterMap(mapping: Dict[str, int], n: int) -> List[int]:
    out = [0] * n
    for v in mapping.values():
        if 0 <= v < n:
            out[v] += 1
    return out


# ------------------------------------------------------------------------------
# Linux /proc, NUMA, Disk, NVML, and Docker Cgroup Helpers
# ------------------------------------------------------------------------------

class HostTelemetryCollector:
    def __init__(self, exclude_container_substrings: Optional[List[str]] = None) -> None:
        self.exclude_substrings = exclude_container_substrings or ["vllm"]
        self.nvml_handles: List[Tuple[int, Any]] = []
        self.excluded_container_ids: set[str] = set()
        if HAS_NVML:
            try:
                pynvml.nvmlInit()
                count = pynvml.nvmlDeviceGetCount()
                for i in range(count):
                    self.nvml_handles.append((i, pynvml.nvmlDeviceGetHandleByIndex(i)))
            except Exception as exc:
                print(f"[recorder] NVML init warning: {exc}", file=sys.stderr)
                self.nvml_handles = []
        self._gpu_pool = (
            ThreadPoolExecutor(max_workers=len(self.nvml_handles), thread_name_prefix="nvml")
            if self.nvml_handles
            else None
        )

    def refresh_excluded_containers(self) -> None:
        """Identify engine containers (e.g., vLLM) so sandbox_cgroups only sums task sandboxes."""
        try:
            out = subprocess.check_output(
                ["docker", "ps", "--no-trunc", "--format", "{{.ID}}\t{{.Names}}\t{{.Image}}"],
                text=True,
                timeout=3.0,
                stderr=subprocess.DEVNULL,
            )
            excluded: set[str] = set()
            for line in out.strip().splitlines():
                parts = line.split("\t")
                if len(parts) >= 3:
                    cid, name, img = parts[0], parts[1].lower(), parts[2].lower()
                    if any(sub in name or sub in img for sub in self.exclude_substrings):
                        excluded.add(cid)
            self.excluded_container_ids = excluded
        except Exception:
            pass

    def sample_gpus(self) -> List[Dict[str, Any]]:
        if self._gpu_pool is None:
            return []
        # PCIe throughput reads can block for tens of milliseconds per device.
        # Read devices concurrently so eight GPUs still fit in a 100 ms tick.
        samples = self._gpu_pool.map(self._sample_gpu, self.nvml_handles)
        return [sample for sample in samples if sample is not None]

    def _sample_gpu(self, device: Tuple[int, Any]) -> Optional[Dict[str, Any]]:
        idx, handle = device
        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            try:
                tx_kb = pynvml.nvmlDeviceGetPcieThroughput(handle, pynvml.NVML_PCIE_UTIL_TX_BYTES)
                rx_kb = pynvml.nvmlDeviceGetPcieThroughput(handle, pynvml.NVML_PCIE_UTIL_RX_BYTES)
            except Exception:
                tx_kb, rx_kb = None, None
            try:
                power_w = round(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0, 2)
            except Exception:
                power_w = None
            try:
                sm_clock = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
            except Exception:
                sm_clock = None
            return {
                "gpu_idx": idx,
                "util_gpu_pct": int(util.gpu),
                "util_mem_pct": int(util.memory),
                "fb_used_mib": int(mem.used // (1024 * 1024)),
                "fb_free_mib": int(mem.free // (1024 * 1024)),
                "pcie_tx_kb_s": tx_kb,
                "pcie_rx_kb_s": rx_kb,
                "power_w": power_w,
                "sm_clock_mhz": sm_clock,
            }
        except Exception:
            return None

    def sample_host_proc(self) -> Tuple[Dict[str, Any], Dict[str, int], Dict[str, int], Dict[str, Any], Dict[str, Any]]:
        cpu_info: Dict[str, Any] = {}
        mem_info: Dict[str, int] = {}
        vm_info: Dict[str, int] = {}
        numa_info: Dict[str, Any] = {}
        disk_info: Dict[str, Any] = {}

        if sys.platform != "linux":
            return cpu_info, mem_info, vm_info, numa_info, disk_info

        try:
            with open("/proc/stat", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("cpu "):
                        parts = [int(x) for x in line.split()[1:]]
                        cpu_info["user_jiffies"] = parts[0] + parts[1]
                        cpu_info["system_jiffies"] = parts[2] + (parts[5] if len(parts) > 5 else 0) + (parts[6] if len(parts) > 6 else 0)
                        cpu_info["idle_jiffies"] = parts[3]
                        cpu_info["iowait_jiffies"] = parts[4] if len(parts) > 4 else 0
                    elif line.startswith("procs_running "):
                        cpu_info["procs_running"] = int(line.split()[1])
                    elif line.startswith("procs_blocked "):
                        cpu_info["procs_blocked_io"] = int(line.split()[1])
            with open("/proc/loadavg", "r", encoding="utf-8") as f:
                cpu_info["loadavg_1m"] = float(f.read().split()[0])
        except Exception:
            pass

        wanted_mem = {"MemTotal", "MemAvailable", "MemFree", "Buffers", "Cached", "Dirty", "Writeback", "AnonPages", "Shmem", "Slab"}
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    key, rest = line.split(":", 1)
                    if key in wanted_mem:
                        mem_info[key] = int(rest.strip().split()[0])
        except Exception:
            pass

        wanted_vm = {
            "pgfault", "pgmajfault", "pgpgin", "pgpgout", "pswpin", "pswpout",
            "numa_hit", "numa_miss", "numa_foreign", "numa_interleave", "numa_local", "numa_other",
            "allocstall_normal", "allocstall_movable", "oom_kill",
        }
        try:
            with open("/proc/vmstat", "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) == 2 and parts[0] in wanted_vm:
                        vm_info[parts[0]] = int(parts[1])
        except Exception:
            pass

        try:
            for node_dir in sorted(glob.glob("/sys/devices/system/node/node[0-9]*")):
                node_name = os.path.basename(node_dir)
                n_entry: Dict[str, int] = {}
                numastat_p = os.path.join(node_dir, "numastat")
                if os.path.exists(numastat_p):
                    with open(numastat_p, "r", encoding="utf-8") as f:
                        for line in f:
                            parts = line.split()
                            if len(parts) == 2:
                                n_entry[parts[0]] = int(parts[1])
                meminfo_p = os.path.join(node_dir, "meminfo")
                if os.path.exists(meminfo_p):
                    with open(meminfo_p, "r", encoding="utf-8") as f:
                        for line in f:
                            if "MemUsed:" in line or "MemFree:" in line or "FilePages:" in line:
                                parts = line.replace(":", "").split()
                                if len(parts) >= 4:
                                    n_entry[f"{parts[2]}_kib"] = int(parts[3])
                numa_info[node_name] = n_entry
        except Exception:
            pass

        try:
            with open("/proc/diskstats", "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) < 14:
                        continue
                    dev = parts[2]
                    # Track physical NVMe / SCSI / VirtIO block devices (skip partitions like nvme0n1p1 and loop*)
                    if (
                        (dev.startswith("nvme") and "p" not in dev[5:])
                        or (dev.startswith(("sd", "vd", "xvd")) and not dev[-1].isdigit())
                    ):
                        disk_info[dev] = {
                            "reads_completed": int(parts[3]),
                            "sectors_read": int(parts[5]),
                            "read_ms": int(parts[6]),
                            "writes_completed": int(parts[7]),
                            "sectors_written": int(parts[9]),
                            "write_ms": int(parts[10]),
                            "ios_in_progress": int(parts[11]),
                            "io_ms": int(parts[12]),
                        }
        except Exception:
            pass

        return cpu_info, mem_info, vm_info, numa_info, disk_info

    def sample_sandbox_cgroups(self, disabled: bool = False) -> Dict[str, int]:
        agg = {
            "active_sandbox_count": 0,
            "total_cpu_usage_usec": 0,
            "total_cpu_throttled_usec": 0,
            "total_mem_current_bytes": 0,
            "total_mem_anon_bytes": 0,
            "total_mem_file_bytes": 0,
            "total_io_rbytes": 0,
            "total_io_wbytes": 0,
        }
        if disabled or sys.platform != "linux":
            return agg

        # Support both systemd cgroup v2 (`docker-<id>.scope`) and cgroupfs v2 (`/sys/fs/cgroup/docker/<id>`)
        patterns = [
            "/sys/fs/cgroup/system.slice/docker-*.scope",
            "/sys/fs/cgroup/docker/*",
        ]
        seen_ids: set[str] = set()
        for pat in patterns:
            for cg_dir in glob.glob(pat):
                if not os.path.isdir(cg_dir):
                    continue
                base = os.path.basename(cg_dir)
                cid = base.removeprefix("docker-").removesuffix(".scope")
                if len(cid) < 12 or cid in seen_ids or cid in self.excluded_container_ids:
                    continue
                seen_ids.add(cid)
                agg["active_sandbox_count"] += 1

                cpu_stat = os.path.join(cg_dir, "cpu.stat")
                if os.path.exists(cpu_stat):
                    try:
                        with open(cpu_stat, "r", encoding="utf-8") as f:
                            for line in f:
                                k, v = line.split()
                                if k == "usage_usec":
                                    agg["total_cpu_usage_usec"] += int(v)
                                elif k in ("throttled_usec", "throttled_time"):
                                    agg["total_cpu_throttled_usec"] += int(v)
                    except Exception:
                        pass

                mem_cur = os.path.join(cg_dir, "memory.current")
                if os.path.exists(mem_cur):
                    try:
                        with open(mem_cur, "r", encoding="utf-8") as f:
                            agg["total_mem_current_bytes"] += int(f.read().strip())
                    except Exception:
                        pass

                mem_stat = os.path.join(cg_dir, "memory.stat")
                if os.path.exists(mem_stat):
                    try:
                        with open(mem_stat, "r", encoding="utf-8") as f:
                            for line in f:
                                k, v = line.split()
                                if k == "anon":
                                    agg["total_mem_anon_bytes"] += int(v)
                                elif k == "file":
                                    agg["total_mem_file_bytes"] += int(v)
                    except Exception:
                        pass

                io_stat = os.path.join(cg_dir, "io.stat")
                if os.path.exists(io_stat):
                    try:
                        with open(io_stat, "r", encoding="utf-8") as f:
                            for line in f:
                                for tok in line.split()[1:]:
                                    if tok.startswith("rbytes="):
                                        agg["total_io_rbytes"] += int(tok.split("=", 1)[1])
                                    elif tok.startswith("wbytes="):
                                        agg["total_io_wbytes"] += int(tok.split("=", 1)[1])
                    except Exception:
                        pass
        return agg

    def shutdown(self) -> None:
        if self._gpu_pool is not None:
            self._gpu_pool.shutdown(wait=True)
        if HAS_NVML and self.nvml_handles:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


# ------------------------------------------------------------------------------
# Prometheus Text Exposition Parser
# ------------------------------------------------------------------------------

def parse_prometheus_text(text: str) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "}" in line:
            brace_end = line.rfind("}")
            key = line[: brace_end + 1].strip()
            rest = line[brace_end + 1 :].split()
            if not rest:
                continue
            val_str = rest[0]
        else:
            tokens = line.split()
            if len(tokens) < 2:
                continue
            key, val_str = tokens[0], tokens[1]
        try:
            val = float(val_str)
            if val == val and val not in (float("inf"), float("-inf")):  # skip NaN/Inf
                metrics[key] = val
        except ValueError:
            continue
    return metrics


# ------------------------------------------------------------------------------
# SSE Delta Reassembler (for clients requesting `stream: false`)
# ------------------------------------------------------------------------------

class ChatSSEAccumulator:
    """Accumulates streamed OpenAI SSE chunks into both timing arrays and a full ChatCompletion object."""

    def __init__(self) -> None:
        self.id: str = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        self.model: str = ""
        self.created: int = int(time.time())
        self.role: str = "assistant"
        self.content_parts: List[str] = []
        self.reasoning_parts: List[str] = []
        self.reasoning_field_name: str = "reasoning_content"
        self.tool_calls_by_idx: Dict[int, Dict[str, Any]] = {}
        self.finish_reason: Optional[str] = None
        self.usage: Optional[Dict[str, Any]] = None
        self.chunk_mono_ns: List[int] = []
        self.chunk_token_deltas: List[int] = []
        self.t_first_token_mono_ns: Optional[int] = None
        self._prev_completion_tokens: int = 0

    def feed_sse_json(self, obj: Dict[str, Any], now_mono_ns: int) -> None:
        if obj.get("id"):
            self.id = obj["id"]
        if obj.get("model"):
            self.model = obj["model"]
        if obj.get("created"):
            self.created = obj["created"]

        usage = obj.get("usage")
        cur_comp_tokens: Optional[int] = None
        if isinstance(usage, dict) and usage:
            self.usage = usage
            if isinstance(usage.get("completion_tokens"), int):
                cur_comp_tokens = usage["completion_tokens"]

        choices = obj.get("choices")
        emitted_content = False
        if isinstance(choices, list) and choices:
            ch0 = choices[0]
            if ch0.get("finish_reason"):
                self.finish_reason = ch0["finish_reason"]
            delta = ch0.get("delta")
            if isinstance(delta, dict):
                if delta.get("role"):
                    self.role = delta["role"]
                c = delta.get("content")
                if c:
                    self.content_parts.append(c)
                    emitted_content = True
                for rkey in ("reasoning_content", "reasoning"):
                    rc = delta.get(rkey)
                    if rc:
                        self.reasoning_field_name = rkey
                        self.reasoning_parts.append(rc)
                        emitted_content = True
                tcs = delta.get("tool_calls")
                if isinstance(tcs, list) and tcs:
                    emitted_content = True
                    for tc in tcs:
                        idx = int(tc.get("index", 0))
                        slot = self.tool_calls_by_idx.setdefault(
                            idx,
                            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        if tc.get("type"):
                            slot["type"] = tc["type"]
                        fn = tc.get("function")
                        if isinstance(fn, dict):
                            if fn.get("name"):
                                slot["function"]["name"] += fn["name"]
                            if fn.get("arguments"):
                                slot["function"]["arguments"] += fn["arguments"]
            elif isinstance(ch0.get("text"), str) and ch0["text"]:
                self.content_parts.append(ch0["text"])
                emitted_content = True

        if emitted_content:
            if self.t_first_token_mono_ns is None:
                self.t_first_token_mono_ns = now_mono_ns
            self.chunk_mono_ns.append(now_mono_ns)
            if cur_comp_tokens is not None and cur_comp_tokens >= self._prev_completion_tokens:
                delta_tok = max(1, cur_comp_tokens - self._prev_completion_tokens)
                self._prev_completion_tokens = cur_comp_tokens
            else:
                delta_tok = 1
            self.chunk_token_deltas.append(delta_tok)

    def to_chat_completion_response(self) -> Dict[str, Any]:
        msg: Dict[str, Any] = {
            "role": self.role,
            "content": "".join(self.content_parts) if self.content_parts else None,
        }
        if self.reasoning_parts:
            msg[self.reasoning_field_name] = "".join(self.reasoning_parts)
        if self.tool_calls_by_idx:
            msg["tool_calls"] = [self.tool_calls_by_idx[k] for k in sorted(self.tool_calls_by_idx)]
        resp: Dict[str, Any] = {
            "id": self.id,
            "object": "chat.completion",
            "created": self.created,
            "model": self.model,
            "choices": [
                {
                    "index": 0,
                    "message": msg,
                    "finish_reason": self.finish_reason or ("tool_calls" if self.tool_calls_by_idx else "stop"),
                }
            ],
        }
        if self.usage is not None:
            resp["usage"] = self.usage
        return resp

    def extract_tool_names(self) -> List[str]:
        names: List[str] = []
        for idx in sorted(self.tool_calls_by_idx):
            n = self.tool_calls_by_idx[idx].get("function", {}).get("name")
            if n:
                names.append(n)
        return names


# ------------------------------------------------------------------------------
# Main Recorder Service
# ------------------------------------------------------------------------------

class RecorderApp:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.out_dir = Path(args.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        backends = [b.strip() for b in args.backends.split(",") if b.strip()]
        self.router = SessionStickyRouter(backends)
        self.host_collector = HostTelemetryCollector()

        self.req_writer = RollingGzipJsonlWriter(self.out_dir, "requests", args.max_shard_mib)
        self.prom_writer = RollingGzipJsonlWriter(self.out_dir, "vllm_prom", args.max_shard_mib)
        self.sys_writer = RollingGzipJsonlWriter(self.out_dir, "sys_metrics", args.max_shard_mib)
        self.sandbox_writer = RollingGzipJsonlWriter(self.out_dir, "sandbox_events", args.max_shard_mib)
        self.replay_writer = (
            RollingGzipJsonlWriter(self.out_dir, "replay_corpus", args.max_shard_mib)
            if args.save_replay_corpus
            else None
        )

        self.http_client: Optional[ClientSession] = None
        self.bg_tasks: List[asyncio.Task[Any]] = []
        self._stop_event = asyncio.Event()

    async def on_startup(self, app: web.Application) -> None:
        connector = TCPConnector(limit=0, ttl_dns_cache=300)
        timeout = ClientTimeout(total=1800, connect=30, sock_read=1800)
        self.http_client = ClientSession(connector=connector, timeout=timeout)
        if not self.args.disable_container_telemetry:
            self.host_collector.refresh_excluded_containers()

        self.bg_tasks.append(asyncio.create_task(self._sys_metrics_loop()))
        self.bg_tasks.append(asyncio.create_task(self._vllm_prom_loop()))
        if not self.args.disable_container_telemetry:
            self.bg_tasks.append(asyncio.create_task(self._docker_events_loop()))
        self.bg_tasks.append(asyncio.create_task(self._periodic_flush_loop()))

    async def on_cleanup(self, app: web.Application) -> None:
        self._stop_event.set()
        for t in self.bg_tasks:
            t.cancel()
        await asyncio.gather(*self.bg_tasks, return_exceptions=True)
        if self.http_client is not None:
            await self.http_client.close()
        self.host_collector.shutdown()
        for w in (self.req_writer, self.prom_writer, self.sys_writer, self.sandbox_writer, self.replay_writer):
            if w is not None:
                w.close()

    async def handle_health(self, request: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "exp_id": self.args.exp_id, "backends": self.router.backends})

    async def handle_passthrough(self, request: web.Request) -> web.StreamResponse:
        assert self.http_client is not None
        target_url = f"{self.router.backends[0]}{request.rel_url}"
        raw_body = await request.read()
        fwd_headers = {
            k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")
        }
        async with self.http_client.request(
            request.method, target_url, headers=fwd_headers, data=raw_body if raw_body else None
        ) as resp:
            body = await resp.read()
            out_headers = {
                k: v
                for k, v in resp.headers.items()
                if k.lower() not in ("transfer-encoding", "content-encoding", "content-length")
            }
            return web.Response(status=resp.status, headers=out_headers, body=body)

    async def handle_completions(self, request: web.Request) -> web.StreamResponse:
        assert self.http_client is not None
        t_send_mono_ns = time.monotonic_ns()
        wall_send_unix_ns = time.time_ns()
        req_id = str(uuid.uuid4())

        raw_bytes = await request.read()
        try:
            body = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            return web.json_response({"error": f"Invalid JSON request: {exc}"}, status=400)

        client_wants_stream = bool(body.get("stream", False))
        is_chat = request.path.endswith("/chat/completions")
        upstream_stream = client_wants_stream or (self.args.force_upstream_stream and is_chat)

        session_id = self.router.extract_session_id(request.headers, body)
        turn_idx = self.router.session_turn_counter[session_id]
        self.router.session_turn_counter[session_id] += 1
        prev_done_ns = self.router.session_last_done_ns.get(session_id)
        pause_ms_since_prev = (
            round((t_send_mono_ns - prev_done_ns) / 1e6, 3) if prev_done_ns is not None else 0.0
        )

        # Save original request body for deterministic container-free replay (`exp01c/d`) if enabled
        if self.replay_writer is not None:
            self.replay_writer.write(
                {
                    "schema_version": SCHEMA_VERSION,
                    "exp_id": self.args.exp_id,
                    "req_id": req_id,
                    "session_id": session_id,
                    "turn_idx": turn_idx,
                    "pause_ms_since_prev_turn": max(0.0, pause_ms_since_prev),
                    "t_send_mono_ns": t_send_mono_ns,
                    "endpoint": request.path,
                    "request_body": body,
                }
            )

        upstream_body = dict(body)
        if upstream_stream:
            upstream_body["stream"] = True
            stream_opts = dict(upstream_body.get("stream_options") or {})
            stream_opts["include_usage"] = True
            upstream_body["stream_options"] = stream_opts

        backend_idx, backend_base = self.router.pick_backend(session_id)
        target_url = f"{backend_base}{request.rel_url}"
        fwd_headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in ("host", "content-length", "accept-encoding")
        }
        fwd_headers["Accept-Encoding"] = "identity"

        prompt_char_len = len(raw_bytes)
        acc = ChatSSEAccumulator()
        t_first_byte_mono_ns: Optional[int] = None
        http_status = 500
        err_msg: Optional[str] = None

        self.router.active_reqs[backend_idx] += 1
        try:
            async with self.http_client.post(
                target_url,
                headers=fwd_headers,
                data=json.dumps(upstream_body, ensure_ascii=False).encode("utf-8"),
            ) as up_resp:
                http_status = up_resp.status

                if http_status != 200 or not upstream_stream:
                    resp_bytes = await up_resp.read()
                    t_first_byte_mono_ns = time.monotonic_ns()
                    t_done_mono_ns = t_first_byte_mono_ns
                    if http_status != 200:
                        err_msg = resp_bytes[:512].decode("utf-8", errors="replace")
                    else:
                        try:
                            parsed = json.loads(resp_bytes.decode("utf-8"))
                            acc.usage = parsed.get("usage")
                            choices = parsed.get("choices") or []
                            if choices:
                                acc.finish_reason = choices[0].get("finish_reason")
                        except Exception:
                            pass
                    self._record_request(
                        req_id=req_id,
                        backend_idx=backend_idx,
                        backend_base=backend_base,
                        session_id=session_id,
                        model=str(body.get("model", "")),
                        client_stream=client_wants_stream,
                        http_status=http_status,
                        t_send_mono_ns=t_send_mono_ns,
                        t_first_byte_mono_ns=t_first_byte_mono_ns,
                        t_done_mono_ns=t_done_mono_ns,
                        wall_send_unix_ns=wall_send_unix_ns,
                        acc=acc,
                        prompt_char_len=prompt_char_len,
                        error=err_msg,
                    )
                    return web.Response(
                        status=http_status,
                        content_type=up_resp.content_type or "application/json",
                        body=resp_bytes,
                    )

                # Upstream is SSE stream (`http_status == 200`)
                stream_resp: Optional[web.StreamResponse] = None
                if client_wants_stream:
                    stream_resp = web.StreamResponse(
                        status=200,
                        headers={
                            "Content-Type": "text/event-stream; charset=utf-8",
                            "Cache-Control": "no-cache",
                            "Connection": "keep-alive",
                        },
                    )
                    await stream_resp.prepare(request)

                sse_buf = b""
                async for chunk in up_resp.content.iter_any():
                    now_ns = time.monotonic_ns()
                    if t_first_byte_mono_ns is None:
                        t_first_byte_mono_ns = now_ns
                    if stream_resp is not None:
                        await stream_resp.write(chunk)

                    sse_buf += chunk
                    while b"\n" in sse_buf:
                        raw_line, sse_buf = sse_buf.split(b"\n", 1)
                        line = raw_line.strip()
                        if not line.startswith(b"data:"):
                            continue
                        payload = line[5:].strip()
                        if not payload or payload == b"[DONE]":
                            continue
                        try:
                            evt_obj = json.loads(payload.decode("utf-8"))
                            acc.feed_sse_json(evt_obj, now_ns)
                        except Exception:
                            continue

                t_done_mono_ns = time.monotonic_ns()
                self.router.session_last_done_ns[session_id] = t_done_mono_ns
                self._record_request(
                    req_id=req_id,
                    backend_idx=backend_idx,
                    backend_base=backend_base,
                    session_id=session_id,
                    model=str(body.get("model") or acc.model),
                    client_stream=client_wants_stream,
                    http_status=http_status,
                    t_send_mono_ns=t_send_mono_ns,
                    t_first_byte_mono_ns=t_first_byte_mono_ns,
                    t_done_mono_ns=t_done_mono_ns,
                    wall_send_unix_ns=wall_send_unix_ns,
                    acc=acc,
                    prompt_char_len=prompt_char_len,
                    error=None,
                )

                if stream_resp is not None:
                    await stream_resp.write_eof()
                    return stream_resp
                return web.json_response(acc.to_chat_completion_response(), status=200)

        except Exception as exc:
            t_done_mono_ns = time.monotonic_ns()
            self._record_request(
                req_id=req_id,
                backend_idx=backend_idx,
                backend_base=backend_base,
                session_id=session_id,
                model=str(body.get("model", "")),
                client_stream=client_wants_stream,
                http_status=599,
                t_send_mono_ns=t_send_mono_ns,
                t_first_byte_mono_ns=t_first_byte_mono_ns,
                t_done_mono_ns=t_done_mono_ns,
                wall_send_unix_ns=wall_send_unix_ns,
                acc=acc,
                prompt_char_len=prompt_char_len,
                error=str(exc),
            )
            return web.json_response({"error": str(exc)}, status=502)
        finally:
            self.router.active_reqs[backend_idx] = max(0, self.router.active_reqs[backend_idx] - 1)

    def _record_request(
        self,
        *,
        req_id: str,
        backend_idx: int,
        backend_base: str,
        session_id: str,
        model: str,
        client_stream: bool,
        http_status: int,
        t_send_mono_ns: int,
        t_first_byte_mono_ns: Optional[int],
        t_done_mono_ns: int,
        wall_send_unix_ns: int,
        acc: ChatSSEAccumulator,
        prompt_char_len: int,
        error: Optional[str],
    ) -> None:
        usage = acc.usage or {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        prompt_details = usage.get("prompt_tokens_details") or {}
        cached_tokens = prompt_details.get("cached_tokens")

        t_ttft_ns = acc.t_first_token_mono_ns or t_first_byte_mono_ns
        ttft_ms = round((t_ttft_ns - t_send_mono_ns) / 1e6, 3) if t_ttft_ns is not None else None
        e2e_ms = round((t_done_mono_ns - t_send_mono_ns) / 1e6, 3)
        tool_names = acc.extract_tool_names()

        self.req_writer.write(
            {
                "schema_version": SCHEMA_VERSION,
                "req_id": req_id,
                "exp_id": self.args.exp_id,
                "backend_instance_id": backend_idx,
                "backend_url": backend_base,
                "session_id": session_id,
                "model": model,
                "stream": client_stream,
                "http_status": http_status,
                "t_send_mono_ns": t_send_mono_ns,
                "t_first_byte_mono_ns": t_first_byte_mono_ns,
                "t_first_token_mono_ns": acc.t_first_token_mono_ns,
                "t_done_mono_ns": t_done_mono_ns,
                "wall_send_unix_ns": wall_send_unix_ns,
                "ttft_ms": ttft_ms,
                "e2e_ms": e2e_ms,
                "chunk_mono_ns": acc.chunk_mono_ns,
                "chunk_token_deltas": acc.chunk_token_deltas,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cached_tokens": cached_tokens,
                "finish_reason": acc.finish_reason,
                "has_tool_call": bool(tool_names) or acc.finish_reason == "tool_calls",
                "tool_names": tool_names,
                "prompt_char_len": prompt_char_len,
                "error": error,
            }
        )

    # --------------------------------------------------------------------------
    # Background Sampling Loops
    # --------------------------------------------------------------------------

    async def _sys_metrics_loop(self) -> None:
        interval_s = max(0.02, self.args.sys_interval_ms / 1000.0)
        tick = 0
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            mono_ns = time.monotonic_ns()
            wall_ns = time.time_ns()
            if tick % 50 == 0 and not self.args.disable_container_telemetry:
                await asyncio.to_thread(self.host_collector.refresh_excluded_containers)
            tick += 1

            # Keep blocking driver calls off the HTTP/SSE event loop so they do
            # not delay forwarding or timestamping the model's token chunks.
            gpus = await asyncio.to_thread(self.host_collector.sample_gpus)
            cpu_info, mem_info, vm_info, numa_info, disk_info = self.host_collector.sample_host_proc()
            cg_info = self.host_collector.sample_sandbox_cgroups(self.args.disable_container_telemetry)

            self.sys_writer.write(
                {
                    "schema_version": SCHEMA_VERSION,
                    "mono_ns": mono_ns,
                    "wall_unix_ns": wall_ns,
                    "gpus": gpus,
                    "host_cpu": cpu_info,
                    "host_mem_kib": mem_info,
                    "host_vmstat": vm_info,
                    "numa_nodes": numa_info,
                    "disks": disk_info,
                    "sandbox_cgroups": cg_info,
                }
            )
            elapsed = time.monotonic() - t0
            await asyncio.sleep(max(0.005, interval_s - elapsed))

    async def _vllm_prom_loop(self) -> None:
        assert self.http_client is not None
        interval_s = max(0.1, self.args.prom_interval_ms / 1000.0)
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            for idx, base_url in enumerate(self.router.backends):
                s0_ns = time.monotonic_ns()
                wall_ns = time.time_ns()
                try:
                    async with self.http_client.get(f"{base_url}/metrics", timeout=ClientTimeout(total=2.0)) as resp:
                        if resp.status == 200:
                            txt = await resp.text()
                            scrape_ms = round((time.monotonic_ns() - s0_ns) / 1e6, 2)
                            port = int(base_url.rsplit(":", 1)[-1].split("/")[0]) if ":" in base_url.split("//")[-1] else 8000
                            self.prom_writer.write(
                                {
                                    "schema_version": SCHEMA_VERSION,
                                    "mono_ns": s0_ns,
                                    "wall_unix_ns": wall_ns,
                                    "instance_id": idx,
                                    "port": port,
                                    "scrape_latency_ms": scrape_ms,
                                    "metrics": parse_prometheus_text(txt),
                                }
                            )
                except Exception:
                    continue
            elapsed = time.monotonic() - t0
            await asyncio.sleep(max(0.02, interval_s - elapsed))

    async def _docker_events_loop(self) -> None:
        if sys.platform != "linux":
            return
        while not self._stop_event.is_set():
            proc: Optional[asyncio.subprocess.Process] = None
            try:
                proc = await asyncio.create_subprocess_exec(
                    "docker",
                    "events",
                    "--filter",
                    "type=container",
                    "--format",
                    "{{json .}}",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                assert proc.stdout is not None
                async for raw_line in proc.stdout:
                    now_mono_ns = time.monotonic_ns()
                    now_wall_ns = time.time_ns()
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        evt = json.loads(line)
                    except Exception:
                        continue
                    actor = evt.get("Actor") or {}
                    attrs = actor.get("Attributes") or {}
                    cid = actor.get("ID", "")
                    action = str(evt.get("Action") or evt.get("status") or "")
                    cname = attrs.get("name", "")
                    image = attrs.get("image", "")

                    overlay_bytes: Optional[int] = None
                    if action in ("die", "stop") and cid:
                        overlay_bytes = await asyncio.to_thread(_inspect_overlay_upper_bytes, cid)

                    self.sandbox_writer.write(
                        {
                            "schema_version": SCHEMA_VERSION,
                            "mono_ns": now_mono_ns,
                            "wall_unix_ns": now_wall_ns,
                            "docker_time_ns": evt.get("timeNano"),
                            "event_type": evt.get("Type", "container"),
                            "action": action,
                            "container_id": cid[:12] if cid else "",
                            "container_name": cname,
                            "image": image,
                            "attributes": {
                                "exitCode": attrs.get("exitCode"),
                                "execID": attrs.get("execID"),
                            },
                            "overlay_upper_bytes": overlay_bytes,
                        }
                    )
            except asyncio.CancelledError:
                if proc is not None and proc.returncode is None:
                    proc.terminate()
                raise
            except Exception:
                await asyncio.sleep(2.0)

    async def _periodic_flush_loop(self) -> None:
        while not self._stop_event.is_set():
            await asyncio.sleep(5.0)
            for w in (self.req_writer, self.prom_writer, self.sys_writer, self.sandbox_writer, self.replay_writer):
                if w is not None:
                    w.flush()


def _inspect_overlay_upper_bytes(container_id: str) -> Optional[int]:
    try:
        upper_dir = subprocess.check_output(
            ["docker", "inspect", "--format", "{{.GraphDriver.Data.UpperDir}}", container_id],
            text=True,
            timeout=2.0,
            stderr=subprocess.DEVNULL,
        ).strip()
        if upper_dir and os.path.isdir(upper_dir):
            du_out = subprocess.check_output(
                ["du", "-sb", upper_dir], text=True, timeout=3.0, stderr=subprocess.DEVNULL
            ).strip()
            return int(du_out.split()[0])
    except Exception:
        return None
    return None


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Unified Telemetry Recorder & OpenAI Streaming Proxy")
    p.add_argument("--exp-id", required=True, help="Experiment identifier (e.g. exp01a_live_sandbox_c16)")
    p.add_argument("--out-dir", required=True, help="Directory for output *.jsonl.gz shards")
    p.add_argument("--host", default="127.0.0.1", help="Proxy listen host (use 0.0.0.0 if containers call host)")
    p.add_argument("--port", type=int, default=18800, help="Proxy listen port")
    p.add_argument(
        "--backends",
        default="http://127.0.0.1:18000",
        help="Comma-separated list of backend vLLM base URLs (e.g. http://127.0.0.1:18000,http://127.0.0.1:18001)",
    )
    p.add_argument("--sys-interval-ms", type=int, default=100, help="System/GPU/cgroup sampling interval in ms")
    p.add_argument("--prom-interval-ms", type=int, default=500, help="vLLM /metrics scrape interval in ms")
    p.add_argument("--max-shard-mib", type=int, default=DEFAULT_MAX_SHARD_MIB, help="Max compressed shard size in MiB")
    p.add_argument("--disable-container-telemetry", action="store_true",
                   help="Native runs: skip Docker discovery/events; preserve zero-valued sandbox fields")
    p.add_argument(
        "--save-replay-corpus",
        action="store_true",
        help="Record sanitized request payloads & inter-turn tool pauses to replay_corpus_partNNN.jsonl.gz",
    )
    p.add_argument(
        "--no-force-upstream-stream",
        dest="force_upstream_stream",
        action="store_false",
        help="Disable upstream SSE streaming conversion for non-streaming client requests",
    )
    p.set_defaults(force_upstream_stream=True)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    recorder = RecorderApp(args)

    app = web.Application(client_max_size=128 * 1024 * 1024)
    app.on_startup.append(recorder.on_startup)
    app.on_cleanup.append(recorder.on_cleanup)

    app.router.add_get("/health", recorder.handle_health)
    app.router.add_get("/recorder/health", recorder.handle_health)
    app.router.add_post("/v1/chat/completions", recorder.handle_completions)
    app.router.add_post("/v1/completions", recorder.handle_completions)
    app.router.add_route("*", "/{tail:.*}", recorder.handle_passthrough)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    runner = web.AppRunner(app, access_log=None)
    loop.run_until_complete(runner.setup())
    site = web.TCPSite(runner, host=args.host, port=args.port)
    loop.run_until_complete(site.start())
    print(
        f"[recorder] Listening on http://{args.host}:{args.port} -> backends={recorder.router.backends} out={args.out_dir}",
        flush=True,
    )

    stop_sig = asyncio.Event()

    def _request_stop() -> None:
        stop_sig.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_stop)
        except NotImplementedError:
            # Windows fallback when running local unit checks
            signal.signal(sig, lambda *_: loop.call_soon_threadsafe(_request_stop))

    try:
        loop.run_until_complete(stop_sig.wait())
    except KeyboardInterrupt:
        pass
    finally:
        print("[recorder] Flushing and closing shards...", flush=True)
        loop.run_until_complete(runner.cleanup())
        loop.close()


if __name__ == "__main__":
    main()

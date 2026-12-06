# Data Contract (`DATA_CONTRACT.md`)

> **Invariant Status**: STRICT.
> Remote agents MAY adapt OS-specific collection paths (e.g., `cgroup` v1 vs. v2 mount points, NVMe device names, network interface names) inside `collectors/recorder.py` if required by the host kernel, **provided the output directory layout, file naming, clock domain, and JSON schemas below remain 100% unchanged**.

---

## 1. Directory Layout & File Size Guardrails

All recorded artifacts for one full execution session live under:

```text
data/<host_tag>_<gpu_model>_<utc_YYYYMMDD_HHMMSS>/
├── hardware_spec.json                 # Host CPU/NUMA/RAM/Disk/GPU/Docker/Kernel snapshot
├── PROGRESS.json                      # Machine-readable milestone & per-exp status tracker
├── RUN_NOTES.md                       # Chronological log of host-specific adaptations & anomalies
├── locked_tasks.txt                   # Exact frozen Terminal-Bench task names verified by oracle warmup
├── smoke/                             # Milestone 3 verification run (2 tasks)
└── <exp_id>/                          # e.g., exp01_mock_replay, exp01_live_sandbox, ...
    ├── exp_manifest.json              # Exact vLLM launch cmd, env vars, NUMA bindings, start/end timestamps
    ├── requests_part000.jsonl.gz      # Per-LLM-request & per-stream-chunk nanosecond trace
    ├── vllm_prom_part000.jsonl.gz     # Periodic raw vLLM /metrics snapshots
    ├── sandbox_events_part000.jsonl.gz# Container lifecycle & exec events
    └── sys_metrics_part000.jsonl.gz   # Aligned GPU + Host OS/NUMA + Container cgroup timeseries
```

### Hard Size Rules (GitHub Compatibility)
1. **Single File Hard Ceiling**: Every committed file under `data/` MUST be **`<= 45 MiB`** compressed (`47,185,920` bytes) — well below GitHub's `50 MiB` warning and `100 MiB` hard pre-receive block.
2. **Rolling Shards**: `collectors/recorder.py` automatically rolls `*_part000.jsonl.gz` -> `*_part001.jsonl.gz` once compressed bytes reach `45 MiB`.
3. **No Raw Engine Stdout Blobs**: Keep verbose `vllm` container stdout/stderr in an untracked local scratch path (e.g., `raw_logs/<exp_id>/`); if a crash occurs, copy only the last 500 lines into `data/<run_id>/<exp_id>/crash_tail.log`.

---

## 2. Unified Clock Domain

Every record across all four `.jsonl.gz` streams MUST carry BOTH:
- `mono_ns` (`int`): `time.monotonic_ns()` (`CLOCK_MONOTONIC` in nanoseconds on the host). **This is the primary join key across GPU, vLLM, Host OS, and Docker container events.**
- `wall_unix_ns` (`int`): `time.time_ns()` (`CLOCK_REALTIME` in nanoseconds, for cross-referencing external logs).

---

## 3. Stream Schemas

### 3.1 `requests_partNNN.jsonl.gz` (One JSON object per LLM API call)
Captured transparently by the `recorder.py` HTTP/SSE reverse proxy sitting between the Agent Harness (`harbor` / replay driver) and backend `vLLM` instance(s).

```json
{
  "schema_version": "1.0",
  "req_id": "uuid4-string",
  "exp_id": "exp01_live_sandbox",
  "backend_instance_id": 0,
  "backend_url": "http://127.0.0.1:18000",
  "session_id": "task_or_trajectory_id_if_present",
  "model": "Qwen/Qwen4-35B-A3B-FP8",
  "stream": true,
  "http_status": 200,
  "t_send_mono_ns": 142000100200300,
  "t_first_byte_mono_ns": 142000450100200,
  "t_first_token_mono_ns": 142000452000900,
  "t_done_mono_ns": 142002890000100,
  "wall_send_unix_ns": 1796580000123456789,
  "ttft_ms": 351.8,
  "e2e_ms": 2889.8,
  "chunk_mono_ns": [142000452000900, 142000468100200, 142000483900400],
  "chunk_token_deltas": [1, 3, 2],
  "prompt_tokens": 18432,
  "completion_tokens": 246,
  "cached_tokens": 16384,
  "finish_reason": "tool_calls",
  "has_tool_call": true,
  "tool_names": ["bash"],
  "prompt_char_len": 64210,
  "error": null
}
```
*Note*: We deliberately do NOT store full prompt/response raw text inside `requests_partNNN.jsonl.gz` by default (unless `--record-payload-hashes` stores block hashes for replay in `exp01`), keeping trace sizes compact while preserving exact nanosecond per-chunk arrival arrays (`chunk_mono_ns`) and MTP multi-token burst sizes (`chunk_token_deltas`). When `--save-replay-corpus` is enabled during trajectory recording, sanitized request payloads are saved separately to `replay_corpus_partNNN.jsonl.gz` for deterministic replay.

---

### 3.2 `vllm_prom_partNNN.jsonl.gz` (Sampled every `500 ms`)
Unfiltered numeric parse of each vLLM instance's `/metrics` Prometheus endpoint.

```json
{
  "schema_version": "1.0",
  "mono_ns": 142000500000000,
  "wall_unix_ns": 1796580000500000000,
  "instance_id": 0,
  "port": 18000,
  "scrape_latency_ms": 1.4,
  "metrics": {
    "vllm:num_requests_running": 14.0,
    "vllm:num_requests_waiting": 2.0,
    "vllm:gpu_cache_usage_perc": 0.784,
    "vllm:prefix_cache_queries_total": 1240.0,
    "vllm:prefix_cache_hits_total": 1088.0,
    "vllm:num_preemptions_total": 3.0
  }
}
```
*Note*: Every metric exposed by `vllm/vllm-openai:qwen4` (including all `spec_decode` / MTP counters, KV cache metrics, and latency histograms) is stored verbatim inside the `metrics` dictionary.

---

### 3.3 `sandbox_events_partNNN.jsonl.gz` (Event-driven via `docker events` + container inspect)
Captures exact nanosecond boundaries of every sandbox container operation on the host.

```json
{
  "schema_version": "1.0",
  "mono_ns": 142000612345678,
  "wall_unix_ns": 1796580000612345678,
  "docker_time_ns": 1796580000612100000,
  "event_type": "container",
  "action": "start",
  "container_id": "a1b2c3d4e5f6",
  "container_name": "harbor-task-compile-compcert-01",
  "image": "ghcr.io/...",
  "attributes": {
    "exitCode": null,
    "execID": null
  },
  "overlay_upper_bytes": 48234496
}
```

---

### 3.4 `sys_metrics_partNNN.jsonl.gz` (Sampled every `100 ms`)
Aligned hardware & OS telemetry across GPUs, Host CPU/RAM/NUMA/Disk, and aggregated Sandbox Containers.

```json
{
  "schema_version": "1.0",
  "mono_ns": 142000600000000,
  "wall_unix_ns": 1796580000600000000,
  "gpus": [
    {
      "gpu_idx": 0,
      "util_gpu_pct": 82,
      "util_mem_pct": 64,
      "fb_used_mib": 71420,
      "fb_free_mib": 9960,
      "pcie_tx_kb_s": 4821000,
      "pcie_rx_kb_s": 9140200,
      "power_w": 542.1,
      "sm_clock_mhz": 1980
    }
  ],
  "host_cpu": {
    "user_jiffies": 1092831,
    "system_jiffies": 291823,
    "idle_jiffies": 8819201,
    "iowait_jiffies": 48291,
    "loadavg_1m": 48.2,
    "procs_running": 39,
    "procs_blocked_io": 4
  },
  "host_mem_kib": {
    "MemTotal": 1056784320,
    "MemAvailable": 612390120,
    "Cached": 284910200,
    "Dirty": 1420100,
    "Writeback": 82100,
    "AnonPages": 148291000
  },
  "host_vmstat": {
    "pgfault": 99281723,
    "pgmajfault": 1204,
    "pgpgin": 48192012,
    "pgpgout": 91827312,
    "numa_hit": 881928311,
    "numa_miss": 19283712,
    "numa_foreign": 19283712,
    "numa_local": 881900100,
    "numa_other": 19311923
  },
  "numa_nodes": {
    "node0": {"numa_hit": 450000000, "numa_miss": 1200000, "MemUsed_kib": 180200100},
    "node1": {"numa_hit": 431928311, "numa_miss": 18083712, "MemUsed_kib": 142000100}
  },
  "disks": {
    "nvme0n1": {"reads_completed": 192831, "sectors_read": 9182731, "read_ms": 81920, "writes_completed": 482910, "sectors_written": 88291022, "write_ms": 291820, "ios_in_progress": 12}
  },
  "sandbox_cgroups": {
    "active_sandbox_count": 32,
    "total_cpu_usage_usec": 8918273912,
    "total_cpu_throttled_usec": 19283100,
    "total_mem_current_bytes": 68719476736,
    "total_mem_anon_bytes": 25769803776,
    "total_mem_file_bytes": 42949672960,
    "total_io_rbytes": 549755813888,
    "total_io_wbytes": 274877906944
  }
}
```

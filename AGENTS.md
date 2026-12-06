# Autonomous Benchmark Execution Runbook (`AGENTS.md`)

You are executing an unattended systems benchmark suite on a remote multi-GPU Linux server.
Your **sole objective** is to execute the controlled experiment matrix in [`configs/exp_matrix.yaml`](./configs/exp_matrix.yaml) using `vLLM` + `Qwen/Qwen4-35B-A3B-FP8` + `Harbor` (`Terminal-Bench`), capture lossless raw telemetry via [`collectors/recorder.py`](./collectors/recorder.py), and push the raw datasets back via `git push`.

> **NON-GOALS (Read Carefully)**:
> - **DO NOT** perform statistical data analysis, write conclusions, or generate plots/charts.
> - **DO NOT** invent complex wrapper shell frameworks; execute clean commands directly and adapt pragmatically to the host environment.

---

## 1. Boundary Between Autonomy and Strict Invariants

### Where You Have Full Autonomy (Adapt to the Remote Host)
1. **Storage Placement**: Inspect `df -h` and `lsblk`. Place model weights (`~60.2 GB`), datasets, scratch logs, and (if `/` has `< 150 GB` free) Docker data storage onto a fast local NVMe/data mount with `>= 250 GB` free space.
2. **Fastest Download Channels**: Test connectivity and throughput before downloading. Freely choose direct Hugging Face (`hf` + `hf_transfer`), `HF_ENDPOINT=https://hf-mirror.com`, `ModelScope` (`modelscope download --model Qwen/Qwen4-35B-A3B-FP8`), pre-existing shared cluster directories (`/data`, `/mnt`, `/models`, `/scratch`), or configured Docker registry mirrors.
3. **Host Topology & Ports**: Inspect `nvidia-smi topo -m`, `numactl -H`, `lscpu`, and `ss -tulpn` to pick free ports and construct concrete GPU/NUMA bindings (`--gpus`, `--cpuset-cpus`, `--cpuset-mems`) matching each experiment's `numa_policy`.
4. **OS Telemetry Path Adaptation**: If this Linux distribution mounts `cgroup` v1/v2 or block device stats under non-standard paths, you may adjust the host reader helpers inside `collectors/recorder.py` **only if** the output JSON schema, units, and file naming in [`DATA_CONTRACT.md`](./DATA_CONTRACT.md) remain 100% identical. Record any code edit in `RUN_NOTES.md`.

### Hard Scientific Invariants (NEVER Violate)
1. **Model & Engine**: Must serve `Qwen/Qwen4-35B-A3B-FP8` with `vLLM` (`vllm/vllm-openai:qwen4` image preferred; `TP=1` per instance). Keep all required flags in `configs/exp_matrix.yaml` fixed across every run.
2. **Zero Mid-Experiment Image Pulls/Builds**: All task sandbox Docker images MUST be pulled/built and cached locally *before* any timed run begins. Never delete cached task images between runs (only remove stopped/exited containers).
3. **Frozen Task Set**: Once `data/<run_id>/locked_tasks.txt` is frozen in Milestone 2, every experiment must draw strictly from that locked list.
4. **GitHub File Size Guardrail**: Before every `git commit`, verify `find data/ -type f -size +49M` returns **nothing** (GitHub hard-blocks files `> 100 MiB`). Never stage model weights, container tarballs, or raw unsharded logs.

---

## 2. Gated Execution Milestones

Set a unique run directory identifier once at the beginning:
`RUN_ID="<short_hostname>_<gpu_short_name>_<UTC_YYYYMMDD_HHMMSS>"` (e.g., `node04_8xH100_20261206_140000`), and store all outputs under `data/$RUN_ID/`.

### Milestone 1: Host Reconnaissance & Initial Git Heartbeat
1. Inspect and save full host specifications into `data/$RUN_ID/hardware_spec.json` (include outputs or structured summaries of `nvidia-smi -L`, `nvidia-smi topo -m`, `lscpu`, `numactl -H`, `/proc/meminfo`, `lsblk`, `df -h`, `uname -a`, and `docker info`).
2. Note total Host RAM carefully: each `Qwen4-35B-A3B-FP8` vLLM instance offloads a `~20.5 GB` Per-Layer N-gram Embedding (PLE) table to Host RAM (`DP=8` requires `~164 GB` Host RAM for PLE alone, plus sandbox container memory).
3. Create `data/$RUN_ID/PROGRESS.json` and `data/$RUN_ID/RUN_NOTES.md`.
4. **Gate 1**: Commit and `git push` `data/$RUN_ID/` immediately to confirm remote Git write access works before spending time on large downloads.

---

### Milestone 2: Offline Asset Pre-staging & Oracle Container Warmup
1. **Model Weights**: Locate on local shared storage or download `Qwen/Qwen4-35B-A3B-FP8` (`~60.2 GB`). Verify every `.safetensors` file listed in `model.safetensors.index.json` is present and complete on disk.
2. **vLLM Image & Collector Env**: Pull `vllm/vllm-openai:qwen4`. Set up a Python environment (via `uv` or `venv`) with `harbor` (`uv tool install harbor` or `pip install harbor`) and [`collectors/requirements.txt`](./collectors/requirements.txt).
3. **Dataset & Zero-Token Sandbox Image Pre-warming**:
   - Resolve the `Terminal-Bench` dataset following [`configs/task_selection.yaml`](./configs/task_selection.yaml).
   - Select 20 candidate CLI/build/test-heavy tasks and run Harbor's built-in `oracle` mode (`harbor run ... --agent oracle`) across them.
   - This pulls/builds all task Docker images and proves each task container boots and passes reference verification on this host without using any LLM tokens.
   - If any task fails `oracle` due to broken external URLs or missing arch packages, swap it out now until you have **20 clean tasks passing `oracle` with locally cached Docker images**.
   - Write the final sorted 20 task names (one per line) to `data/$RUN_ID/locked_tasks.txt`, remove temporary `oracle` containers (`docker ps -aq` cleanup, keeping images!), and `git commit && git push`.

---

### Milestone 3: Smoke Validation & Locking `kv_cache_dtype` (2 Tasks)
1. Launch **1** `vLLM` instance on GPU 0 (e.g., host port `18000`) using the invariants in `configs/exp_matrix.yaml`:
   - Try `--kv-cache-dtype nvfp4` first. If Hopper SM90 (`H100`/`H200`/`H20`) raises an unsupported kernel error for `nvfp4`, switch to `--kv-cache-dtype fp8`. **Once validated here, lock this exact `kv_cache_dtype` for ALL subsequent experiments.**
   - Wait until `GET http://127.0.0.1:18000/health` returns `200` and `/metrics` is reachable.
2. Start `collectors/recorder.py`:
   ```bash
   python collectors/recorder.py \
     --exp-id smoke \
     --out-dir "data/$RUN_ID/smoke" \
     --host 0.0.0.0 \
     --port 18800 \
     --backends "http://127.0.0.1:18000" \
     --save-replay-corpus
   ```
3. Point Harbor's OpenAI endpoint to the recorder proxy (`http://127.0.0.1:18800/v1`, or the Docker bridge IP `http://172.17.0.1:18800/v1` if the agent process itself runs inside a container) using model `openai/Qwen/Qwen4-35B-A3B-FP8` (or Harbor's OpenAI-compatible provider convention). Run the first **2** tasks from `locked_tasks.txt` with concurrency `2`.
4. Send `SIGINT`/`SIGTERM` to `recorder.py` and wait for it to print `Flushing and closing shards...`.
5. **Gate 3 (Must Verify Before Proceeding)**:
   - Decompress and inspect sample lines (`gzip -dc ... | head -n 3`) from `requests_part000.jsonl.gz`, `vllm_prom_part000.jsonl.gz`, `sys_metrics_part000.jsonl.gz`, `sandbox_events_part000.jsonl.gz`, and `replay_corpus_part000.jsonl.gz`.
   - Confirm: `http_status == 200`, `ttft_ms` is non-null, `chunk_mono_ns` is non-empty, `gpus` reports NVML stats (including `pcie_rx_kb_s`/`pcie_tx_kb_s`), and `sandbox_cgroups.active_sandbox_count` became `> 0` during execution.
   - Clean up containers, commit `data/$RUN_ID/smoke/`, and `git push`.

---

### Milestone 4: Sequential Matrix Execution (`exp01a` through `exp04c`)
Iterate through every experiment in [`configs/exp_matrix.yaml`](./configs/exp_matrix.yaml) in order. For **each** `exp_id`:

1. **Clean Isolation Reset**:
   - Stop and remove all previous `vllm` and task sandbox containers (`docker ps -aq | xargs -r docker rm -f`). Do **not** remove Docker images.
   - Start fresh `vLLM` instance(s) (`1..DP` instances on ports `18000 .. 18000+DP-1`, 1 GPU per instance) so GPU KV cache, GDN state slots, and Prometheus counters always start from a clean zero baseline. Wait until `/health` is ready on all `DP` ports.
2. **Apply Experiment-Specific Controls**:
   - **`numa_policy`**:
     - `os_default`: No CPU/memory node pinning.
     - `colocate_same_socket`: Pin **both** the `vLLM` container (`GPU 0`'s local NUMA node, typically Node 0) **and** Harbor's task containers (via Docker `--cpuset-cpus` / `--cpuset-mems` or parent systemd/cgroup slice) onto that **same** NUMA socket's CPUs and memory node.
     - `split_vllm_node0_sandboxes_node1`: Pin `vLLM` (and its Host-RAM PLE allocation) strictly to `GPU 0`'s local NUMA Node 0, and pin all Harbor task sandbox containers strictly to a **different** NUMA socket (Node 1).
     - `numa_local_per_gpu_vllm`: Pin each `vLLM` instance $i$ to GPU $i$'s affine NUMA node (`nvidia-smi topo -m`); leave Harbor sandbox containers unpinned across the host.
   - **`mode == "trace_replay_no_containers"` (`exp01c`, `exp01d`)**:
     - Verify `docker ps` shows **only** the `vLLM` container (zero task sandboxes).
     - Start `recorder.py` pointing to `http://127.0.0.1:18000`, then run:
       ```bash
       python collectors/replayer.py \
         --corpus-dir "data/$RUN_ID/<replay_from_exp>" \
         --proxy-url "http://127.0.0.1:18800" \
         --concurrency <n_concurrent>
       ```
   - **`k_attempts_per_task` (`exp03a/b/c`)**:
     - Launch `K` parallel rollouts (`1`, `4`, `8`) per selected task so sibling branches start concurrently (`total_episodes_target = 32`, `n_concurrent = 32`), using Harbor's multi-attempt flag (`-k` / `--n-attempts`) or parallel Harbor invocations sharing the exact task prompts.
   - **High-Concurrency Safety (`exp04b/c`)**:
     - Before `c64` / `c128`, check `ulimit -n`, `/proc/sys/kernel/pid_max`, `/proc/sys/fs/inotify/max_user_instances`, and available Host RAM (after `DP * 20.5 GB` PLE footprint). Raise sysctl/ulimits if permitted; if hardware RAM or unprivileged limits still cap safe container count below `128`, run at the maximum stable concurrency (e.g., `96` or `80`) and record the exact effective concurrency in `exp_manifest.json` and `RUN_NOTES.md`.
3. **Record `exp_manifest.json`**:
   - Save exact start/end timestamps, exact `docker run` commands for `vLLM`, NUMA cpuset strings, Harbor CLI args, exit status, and episode counts into `data/$RUN_ID/<exp_id>/exp_manifest.json`.
4. **Graceful Stop, Size Check & Incremental Push (Mandatory After EVERY `exp_id`)**:
   - Stop `recorder.py` cleanly via `SIGINT`/`SIGTERM` so gzip streams close validly (`gzip -t data/$RUN_ID/<exp_id>/*.gz`).
   - Check `find "data/$RUN_ID/<exp_id>" -type f -size +49M` (must be empty).
   - Update `data/$RUN_ID/PROGRESS.json` and `RUN_NOTES.md`.
   - `git add "data/$RUN_ID" && git commit -m "data($RUN_ID): complete <exp_id>" && git push` (retry `git push` with backoff if transient network error occurs).
   - If a single experiment encounters an unrecoverable failure after one targeted fix attempt, log the failure details + last 300 lines of logs in `data/$RUN_ID/<exp_id>/crash_tail.log`, push it, and **continue to the next experiment in the matrix**.

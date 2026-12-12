# Run notes: n116-104-236_8xH100_20261207_021421

- UTC start: 2026-12-07T02:14:21.311023+00:00
- Requested execution branch: `zjc/test`, created from `origin/main` at `dc125d3cfc5201fc20285ed1c0ec5775bea59df0`.
- Read `README.md`, `AGENTS.md`, `DATA_CONTRACT.md`, `configs/exp_matrix.yaml`, and `configs/task_selection.yaml`.
- Host exposes eight NVIDIA H100 80GB HBM3 GPUs, initially idle (5 MiB used each), two NUMA nodes, and 1838.3 GiB RAM total / 839.0 GiB available at snapshot. GPU 0–3 map to NUMA 0; GPU 4–7 map to NUMA 1.
- Root filesystem has under 150 GB free. `/opt/tmp` is backed by `/dev/nvme3n2p1` and has 838.6 GiB free; proposed location for model, dataset, scratch, Python environments, and Docker data is `/opt/tmp/qwen4-vllm-sandbox-bench`.
- This shell is inside a Kubernetes pod (`/proc/self/cgroup`); no Docker executable or Docker socket was found. No host runtime or existing workloads were modified.
- Gate 1 preliminary HTTPS push dry-run failed because no GitHub HTTPS credential was supplied. Checking the already configured SSH agent as a bounded alternative.
- Lightweight metadata probes succeeded (HTTP 200) for the exact model on Hugging Face, hf-mirror, and ModelScope, and for the required `vllm/vllm-openai:qwen4` image tag. No weights or images were downloaded before Gate 1.
- No experiment or oracle warmup has run. No task list or KV cache dtype has been locked.
- Runtime checks: cgroup v2 is mounted read-only; CAP_SYS_ADMIN and CAP_NET_ADMIN are absent from the capability bounding set. `sudo unshare --mount true` fails with Operation not permitted. User namespaces are available, but a Docker runtime supporting the required GPU/NUMA/cgroup controls has not been validated. Installing only the Docker client would not provide an engine.
- SSH to GitHub port 22 timed out; configured SSH agent socket does not exist. Checking GitHub SSH-over-443 with existing default identities, without changing host trust settings or displaying private keys.
- Codex GitHub plugin discovery was attempted as another route but returned an expired connector-session credential (HTTP 401).
- 2026-12-07T02:15:43.801053+00:00: GitHub SSH-over-443 also timed out. Gate 1 remains blocked by Git authentication/connectivity.
- The pod memory limit is 1636.0 GiB, with about 298.2 GiB of unaccounted headroom at the preflight snapshot (before reclaim); host-wide MemAvailable alone is insufficient for the exp04 concurrency decision.
- Stop before Milestone 2 per Gate 1. Resume after configuring GitHub write authentication and a supported Docker/GPU execution environment; first push the local `zjc/test` branch, then proceed to asset prestaging and oracle warmup. All 12 matrix experiments remain not started.
- 2026-12-07T02:24:37.842264+00:00: User requested GitHub collaboration using the account associated with `zhujc_done@163.com` and asked to reuse the native Python environment. Set repository-local commit email only; existing global Git identity was left as configured. GitHub CLI installed from the official release with SHA256 verification; browser authorization is pending. An email setting is not GitHub authentication.
- Both `/usr/bin/python3` and `/opt/tiger/venv/bin/python` lack vLLM and Harbor. Native NUMA bind probe succeeded. Native vLLM serving can be evaluated as a documented deployment adaptation, but removing task sandboxes would change the container-interference experiment and fail the required sandbox telemetry gate.
- Corrected storage placement after a write probe: `/opt/tmp` is read-only despite ample free space. Created and verified writable asset directory `/opt/tiger/data/log/qwen4-vllm-sandbox-bench` on the same NVMe filesystem. No model weights or task images have been downloaded.
- 2026-12-07T02:33:44.036202+00:00: GitHub browser/device authorization completed successfully as `ZhuJc-done`. Configured the GitHub CLI credential helper. Repository API reports `pull=true`, `push=false`; Gate 1 now requires repository write permission rather than machine login.
- 2026-12-07T09:24:24.815363+00:00: User explicitly instructed no pushes for now and to proceed with other experiment requirements. Gate 1 remote-write prerequisite and incremental push requirements are waived for this local execution. Continue preserving local commits, raw telemetry, and all scientific invariants; do not run git push until the user authorizes it again.
- 2026-12-07T09:36:23.645273+00:00: Installed isolated CPython 3.12.13 / Harbor 0.28.0 / collector environment under `/opt/tiger/data/log/qwen4-vllm-sandbox-bench/envs/harbor`. Downloaded all 89 `terminal-bench@2.0` tasks. Saved 20 deterministic candidates to `task_candidates.json`; they are NOT oracle-verified and no `locked_tasks.txt` was created.
- Installed static Docker 29.10.1 binaries in the experiment asset directory and apt packages uidmap/rootlesskit/slirp4netns (apt also upgraded login/passwd to its candidate security revision). RootlessKit failed before daemon startup: `newuidmap: write to uid_map failed: Operation not permitted`. Standard daemon/socket absent; cgroup v2 read-only. An actual Harbor oracle attempt for compile-compcert exited 1 before executing any episode. No task images were built/pulled and no external workloads were stopped.
- Confirmed all 33 ModelScope weight hashes and sizes match the pinned Hugging Face revision `4d35041fcd017a5608bd83bb65388757919d029c` (60,165,780,266 bytes total). Model metadata downloaded. HF, mirror, ModelScope and vLLM wheel probes transferred about 80–90 KB/s; direct probes timed out. Interrupted stalled Xet and vLLM downloads, then bounded an HTTP retry. No complete weight shards or functional vLLM install yet.
- Native CUDA functional checks passed on all eight H100s using the pre-existing PyTorch 2.9.1 (CUDA 13.1). These are environment checks, not model-performance results.
- Collector adaptation: on this host sequential NVML PCIe reads took about 330 ms per eight-GPU sweep; original raw sampling median was 336.429 ms instead of the configured 100 ms. Changed `collectors/recorder.py` to use one bounded thread per GPU, preserve device order and all JSON fields/units, and run the blocking sweep outside the HTTP event loop. Twenty-second real-hardware verification recorded 199 full eight-GPU samples: median 100.389 ms, maximum 101.958 ms; every PCIe field present. Preserved both before/after raw telemetry.
- Tested collector streaming and forced-stream/non-streaming response reconstruction against an explicitly synthetic local SSE endpoint: both HTTP 200, non-null TTFT, 20 chunks per request, valid gzip shards. These artifacts live in `collector_synthetic_stream_preflight` and MUST NOT be treated as Qwen/Terminal-Bench results or exp01 replay input.
- No Milestone 3 smoke tasks or matrix experiments started; frozen task set and KV dtype remain unset. User's no-push instruction remains active.
- 2026-12-07T09:45:36.035203+00:00: User explicitly requests native dependency installation/testing only, no Docker startup, and permits command-scoped proxy use or internal oniond model mirror. This overrides earlier container deployment instructions for the current work. Preserve original matrix configuration and identify native adaptations separately; continue no-push policy.

## Internal mirror and native dependency setup

Installed onion-ai-data 2.4.6 from the mirror homepage’s signed Debian bookworm apt repository. Exact Qwen4 FP8 model (33 safetensors shards, 60,165,780,266 bytes) exists in internal cache. Direct TOS endpoint selected by oniond did not respond on this host; switched to the same homepage’s HF_ENDPOINT=http://huggingface-proxy-sg.byted.org. Download uses immutable HF revision and aria2 per-file SHA256 verification. Proxy changes are command-scoped only. Qwen4-capable vLLM nightly pinned at 643dfc8a61e2060e9ea1d5d1fb9a7cd5af959fbd, targeted for installation into the local native virtualenv. No containers started.

Native environment installed: Python 3.12.13, vLLM 0.35.0rc1.dev391+g643dfc8a6, PyTorch 2.14.0+cu130, Transformers 5.25.1. uv pip check passed. GPU0 CUDA matrix multiplication passed. vLLM native binary and Qwen4 registry/config/tokenizer preflight passed. The vLLM adapter maps qwen4_moe to Qwen4ExpConfig; bare Transformers AutoConfig does not yet recognize qwen4_moe, so the vLLM adapter is required. EngineConfig accepts NVFP4, context 131072, MTP3 and host Engram offload. Runtime validation pending. HF pinned URLs returned HTTP 500 for shards 19 and 33; retrying the mirror main URLs with the original immutable SHA256 values. All 22 metadata/tokenizer files matched their upstream git/LFS hashes.

All 33 weight shards completed and independently rehashed against pinned Hugging Face LFS SHA256 values; model.safetensors.index.json references exactly those 33 verified files. Total weight bytes: 60,165,780,266. Native GPU0 vLLM started with full repository invariants and NVFP4. Startup/serving results pending.

Native vLLM loaded model plus MTP weights (39.13 GiB GPU memory). This vLLM nightly automatically NUMA-binds EngineCore to GPU0’s node with --cpunodebind=0 --preferred=0 even when no explicit pinning is passed; recorded as an effective default. Future os_default-controlled runs must account for --no-numa-bind. Initial startup compiles FlashInfer kernels locally; no benchmark timer is running during compilation.

Native smoke passed with NVFP4: health/metrics HTTP200; 2 concurrent native tool episodes, 4 streaming LLM requests, 2 valid qwen4 bash tool calls and correct final answers. Recorder captured non-null TTFT and chunks on all 4 requests, 8 GPUs with PCIe stats, MTP Prometheus counters, valid gzip, and zero sandboxes as expected for native mode. This does not satisfy original Harbor Gate 3. Continuing bounded native c16/c32 concurrency validation on the same warm engine, explicitly outside the controlled matrix.

## Native validation results

- Native smoke: 2/2 tool roundtrips passed, 4/4 streaming LLM requests HTTP200.
- Native c16: 16/16 tool roundtrips passed, 32/32 streaming requests HTTP200; request timestamps confirm peak concurrency 16. Initial client launch raced recorder startup; all connections were refused before any model request. Preserved failed preflight records and reran after explicit proxy health check.
- Native c32: 32/32 tool roundtrips passed, 64/64 streaming requests HTTP200; request timestamps confirm peak concurrency 32.
- Original collectors/replayer.py: replayed native c16 corpus (16 sessions/32 turns); 32 successful, zero errors.
- All 132 requests have TTFT and non-empty chunk timestamps; all gzip shards decode. Host/GPU telemetry includes all 8 GPUs and PCIe counters; vLLM/MTP metrics are present. Sandbox counts are correctly zero.
- These are bounded functional/concurrency checks using printf/Python arithmetic, one warm TP1/DP1 engine and the validated NVFP4 dtype. They are not Terminal-Bench scores, sustained performance measurements, a clean-restart comparison, or completion of any original matrix experiment. No oracle-frozen task list was fabricated.
- After validation, recorder processes were stopped gracefully and vLLM was sent SIGTERM. Local commits only; no git push. Model and dependencies remain on the NVMe asset directory.

## Native matrix authorization and adaptation (2026-12-07)

User explicitly authorized container-free related experiments. The separate native matrix retains DP/concurrency/NUMA/K controls, uses frozen deterministic C++ build/test workloads and records native process telemetry separately. Docker fields remain zero; original Terminal-Bench results remain not run. See NATIVE_EXPERIMENTS.md. Twenty reference tasks and two model trajectories passed. Recorder adds an opt-in --disable-container-telemetry switch without changing existing output schemas. Native matrix fixes OMP_NUM_THREADS=1 and disables implicit vLLM NUMA binding so explicit policies can be compared. No push is authorized.

## Native matrix completion (2026-12-07)

All 12 native combinations have passed execution and telemetry validation. The first matrix completed 12 runs; K=1 had 31/32 passed episodes and DP=8 had 138/140. All HTTP requests in those partial runs succeeded. Three model responses incorrectly claimed that the test phase was not available despite the request containing that phase. Those raw runs are preserved.

The native client now exposes a stable [build, test] enum across tool rounds. Complete groups 3 and 4 were repeated with this change in native_matrix_stable_tools; all six passed. Groups 1/2 retain the original native protocol. Cross-version performance comparisons must account for differing tool definitions; this is not a single uniform prompt protocol across all 12. The frozen C++ tasks, engine flags, sampling and NUMA policies were unchanged.

Selected passed runs contain 556 episodes including 60 replay sessions, 1668 successful streamed requests and 992 actual build/test subprocesses. Observed peak HTTP concurrency matches each configured concurrency, including 128 on DP=8. Both task NUMA placements and all explicitly bound engine nodes were verified from /proc. The 20 native reference tasks passed before execution. Full runs used fresh engines and no containers, installs or downloads during the timed workload.

Final integrity check passed on 149 preserved gzip shards, including pilot, reference, partial and repeated runs. File SHA256 hashes are in native_shard_sha256.json. All services on ports 18000–18007 and 18800 are stopped; each GPU is back to 5 MiB idle usage. Enclosing cgroup OOM/oom_kill counts stayed zero; file-cache reclaim occurred during DP=8 startup and is retained in cgroup snapshots. No statistical performance analysis or plots were produced. No git push was performed.

## 中文实验说明补充（2026-12-07）

按用户要求，将 NATIVE_RESULTS.md 与仓库 NATIVE_EXPERIMENTS.md 改为中文，补齐硬件／cgroup、模型参数、固定负载、12 组矩阵、原始计时口径、失败与协议修正、数量口径和局限。表格逐项核对了各组 exp_manifest.json 与 native_final_validation.json；首次及复测数量核对了 episodes.json 和 requests 分片。明确区分执行校验与性能结论、HTTP 峰值与持续解码并发、SSE chunk 与 token、原生参考执行与 Harbor oracle。所有原始数据、程序、实验状态均保持生成时内容；本次只更新说明文档，未重跑实验、未推送。

## 提交前整理与审阅（2026-12-12）

用户要求保留 README／数据契约要求的关键运行数据，先 review，再整理为一个 commit 并推送。本次只新增审阅文档、离线文件校验与历史源码归档，保留全部首次运行、失败、参考执行、预检和复测；不修改原始 JSON、gzip 分片、实验代码或历史进度，不重跑实验、不改写分支历史、不提交或推送。原 AGENTS.md 的自动推送步骤继续由用户指示覆盖。

当前 GitHub 登录为 `ZhuJc-done`，仓库 API 返回 `READ`；提交身份为 `zhujiacheng.1001 <zhujc_done@163.com>`。远程仅有 `main`（`dc125d3`），本地 `zjc/test` 停在 `cb80a0f`，已有 28 个实验提交。后续 review 通过后再保留本地备份并合并为一个提交，推送前仍需确认目标仓库写权限。

当前主机名 `n116-107-156`，原记录主机为 `n116-104-236`；原资产目录在当前机器不存在。采集数据已保留在仓库，不把历史安装成功状态当成当前环境可用性。

全部原始流共 181 个 gzip 分片，其中两个矩阵目录共 149 个。协议 A/B 和前期采集器源码由历史 commit 恢复，按实验冻结哈希核对，以免未来合并提交后只能看到 B 版代码。当前矩阵驱动在实验后修正过整批退出码，实际运行版本在源码快照中分别保留。文件清单和本次校验另存 `review_manifest.json`、`review_validation.json`，不覆盖 12 月 7 日的校验记录。

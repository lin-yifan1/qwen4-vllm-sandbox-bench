# Qwen4 + vLLM + Terminal-Bench Sandbox Profiling Suite

Self-contained benchmark harness designed for autonomous remote execution on multi-GPU servers (8x H100 / H200 / H20). Captures nanosecond-aligned (`CLOCK_MONOTONIC_NS`) raw telemetry across **GPU (NVML + PCIe)**, **vLLM (`Qwen/Qwen4-35B-A3B-FP8` + Host-RAM 20.5B PLE + MTP)**, **Host OS / NUMA / NVMe**, and **Docker Sandbox Cgroups / OverlayFS**.

## Repository Structure

- [`AGENTS.md`](./AGENTS.md) / [`CLAUDE.md`](./CLAUDE.md): Milestone-gated natural-language runbook for the remote agent.
- [`DATA_CONTRACT.md`](./DATA_CONTRACT.md): Strict output directory layout and `.jsonl.gz` schemas (`<= 45 MiB` auto-sharded for GitHub).
- [`configs/exp_matrix.yaml`](./configs/exp_matrix.yaml): Locked vLLM invariants and 4 controlled experiment groups (`exp01`–`exp04`).
- [`configs/task_selection.yaml`](./configs/task_selection.yaml): Deterministic 20-task `Terminal-Bench` selection & `oracle` pre-warming rules.
- [`collectors/recorder.py`](./collectors/recorder.py): Transparent OpenAI streaming proxy (with session-sticky DP routing & SSE chunk-timestamp extraction) + aligned `100ms`/`500ms` host/GPU/Prometheus/Docker event recorder.
- [`collectors/replayer.py`](./collectors/replayer.py): Container-free multi-turn trajectory replayer for `exp01c`/`exp01d` baseline isolation.

## Quick Start

1. Push this repository to a GitHub remote accessible by your GPU server:
   ```bash
   git remote add origin <YOUR_GITHUB_REPO_URL>
   git push -u origin main
   ```
2. On the remote GPU server, clone the repo (with push credentials / deploy key configured) and launch your coding agent inside the repo directory with:
   > "请完整阅读仓库根目录的 `AGENTS.md`、`DATA_CONTRACT.md` 和 `configs/exp_matrix.yaml`，严格按照 Milestone 1 到 Milestone 4 顺序完成预热、冒烟校验与全部矩阵实验，每完成一个阶段或单组实验立即 `git commit` 并 `git push` 原始数据，无需做数据分析和画图。"
3. Pull incremental results locally at any time via `git pull` under `data/<run_id>/`.

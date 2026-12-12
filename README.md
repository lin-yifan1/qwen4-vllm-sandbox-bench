# Qwen4 + vLLM + Terminal-Bench Sandbox Profiling Suite

Self-contained benchmark harness designed for autonomous remote execution on multi-GPU servers (8x H100 / H200 / H20). Captures nanosecond-aligned (`CLOCK_MONOTONIC_NS`) raw telemetry across **GPU (NVML + PCIe)**, **vLLM (`Qwen/Qwen4-35B-A3B-FP8` + Host-RAM 20.5B PLE + MTP)**, **Host OS / NUMA / NVMe**, and **Docker Sandbox Cgroups / OverlayFS**.

## Repository Structure

- [`AGENTS.md`](./AGENTS.md) / [`CLAUDE.md`](./CLAUDE.md): Milestone-gated natural-language runbook for the remote agent.
- [`DATA_CONTRACT.md`](./DATA_CONTRACT.md): Strict output directory layout and `.jsonl.gz` schemas (`<= 45 MiB` auto-sharded for GitHub).
- [`configs/exp_matrix.yaml`](./configs/exp_matrix.yaml): Locked vLLM invariants and 4 controlled experiment groups (`exp01`–`exp04`).
- [`configs/task_selection.yaml`](./configs/task_selection.yaml): Deterministic 20-task `Terminal-Bench` selection & `oracle` pre-warming rules.
- [`collectors/recorder.py`](./collectors/recorder.py): Transparent OpenAI streaming proxy (with session-sticky DP routing & SSE chunk-timestamp extraction) + aligned `100ms`/`500ms` host/GPU/Prometheus/Docker event recorder.
- [`collectors/replayer.py`](./collectors/replayer.py): Container-free multi-turn trajectory replayer for `exp01c`/`exp01d` baseline isolation.
- [`NATIVE_EXPERIMENTS.md`](./NATIVE_EXPERIMENTS.md)：本机进程实验的中文说明；任务使用 C++ 编译／测试负载，独立记录进程资源，不产生 Terminal-Bench 成绩或容器／OverlayFS 测量。配置见 [`configs/native_exp_matrix.yaml`](./configs/native_exp_matrix.yaml)，本次执行细节、结果与局限见 [`中文实验记录`](./data/n116-104-236_8xH100_20261207_021421/NATIVE_RESULTS.md)。
- [`RESULTS_REVIEW.md`](./RESULTS_REVIEW.md)：本机实验结果概览，包含实验配置、关键数量、失败与复测、主要局限和原始数据入口。

## Quick Start

1. Push this repository to a GitHub remote accessible by your GPU server:
   ```bash
   git remote add origin <YOUR_GITHUB_REPO_URL>
   git push -u origin main
   ```
2. On the remote GPU server, clone the repo (with push credentials / deploy key configured) and launch your coding agent inside the repo directory with:
   > "请完整阅读仓库根目录的 `AGENTS.md`、`DATA_CONTRACT.md` 和 `configs/exp_matrix.yaml`，严格按照 Milestone 1 到 Milestone 4 顺序完成预热、冒烟校验与全部矩阵实验，每完成一个阶段或单组实验立即 `git commit` 并 `git push` 原始数据，无需做数据分析和画图。"
3. Pull incremental results locally at any time via `git pull` under `data/<run_id>/`.

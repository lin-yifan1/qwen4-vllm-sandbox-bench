# 本机进程实验说明

本机模式根据用户在 2026 年 12 月 7 日的要求执行：直接使用已有环境，不额外启动模型或任务容器，禁止推送 Git。已完成的中文结果、每组配置和局限见 `data/n116-104-236_8xH100_20261207_021421/NATIVE_RESULTS.md`。

当前记录覆盖原设计的四类对照和 12 个 DP／并发组合，但任务改为确定性 C++ 合成负载。**它不能标记原版 Harbor／Terminal-Bench 矩阵已完成，也不产生 Terminal-Bench 成绩。** 本机工作目录和进程组用于组织任务，不提供容器隔离；现有开发环境本身仍受其 cgroup 约束。

## 实验入口和固定条件

| 文件 | 职责 |
|---|---|
| `configs/exp_matrix.yaml` | 原始模型参数和采样要求；本次沿用其中的推理参数 |
| `configs/native_exp_matrix.yaml` | 12 个本机实验组合 |
| `collectors/native_matrix.py` | 分组启动新模型、运行负载或回放、校验、关闭服务并本地提交 |
| `collectors/native_workload.py` | 固定三轮模型／工具流程、本机命令执行、进程采集 |
| `workloads/native_cpp/prepare.py` | 生成确定性 C++ 编译、排序、内存和文件校验负载 |
| `collectors/recorder.py` | 会话路由、请求时间、GPU／主机和 Prometheus 采集 |
| `collectors/replayer.py` | 回放历史请求和轮间等待，不启动真实工具负载 |

模型固定为 `Qwen/Qwen4-35B-A3B-FP8`，每个实例 `TP=1`，KV 类型为已验证的 `nvfp4`。MTP 为 3 个推测 token，前缀缓存开启，模型长度上限 131072，显存利用率配置 0.88；采样为 `temperature=0.6`、`top_p=0.95`、每轮最多 8192 tokens。所有正式本机组固定 `OMP_NUM_THREADS=1`。准确启动参数和环境覆盖以各组 `exp_manifest.json` 为准。

每组重新启动全部模型实例，避免沿用进程内 KV/GDN 状态；保留 JIT 和页缓存，不做整机缓存清空。模型健康检查通过后才启动计时负载，最多两个模型同时加载。DP=2／4／8 是多个独立单卡后端，代理按活动请求数分配新会话，同一会话后续请求保持在同一后端。

vLLM 显式设置 `--no-numa-bind`，关闭其隐式自动绑定。指定节点时在进程外使用 `numactl --cpunodebind=N --membind=N`。本机 GPU 0–3 对应节点 0，GPU 4–7 对应节点 1；这个映射写在驱动里，不能不检查就移植到另一台机器。

## 固定任务与通过条件

20 个变体保存在运行目录的 `locked_tasks.json`。它们共享同一 C++ 模板，改变数据种子、模块数和内存遍历轮数。每个实例有独立新目录，8–11 个模块加一个主文件，用 `make -j2` 编译；测试进行排序校验、256 MiB 内存的 12–24 轮更新和逐元素校验，以及 32 MiB 文件的写入、`fsync`、读回校验与删除。

正式运行前，20 个变体先通过直接命令执行的参考校验，不使用模型；这不是 Harbor 的 oracle。正式成功流程有三次模型请求：调用编译工具、调用测试工具、报告结果。只执行代码中已定义的 `/usr/bin/make -j2` 和 `./native_check`，不运行模型自由生成的 shell，不让模型修复代码。

执行器检查阶段、命令退出码、测试 JSON 状态／种子以及最终回答是否含 `PASS`。最终回答的自然语言解释没有独立语义评分。运行期间不进行安装或下载；构建文件和完整引擎日志放在数据盘。

K=1 循环使用 20 个变体形成 32 个会话；K=4 使用前 8 个变体，K=8 使用前 4 个变体，分别各开 4／8 路。K=1 中也有重复提示。相同任务分支有相同初始提示，但独立会话可能路由到不同 GPU；没有显式 KV fork 或最佳答案选择。因此这组同时改变了分支数、任务构成和提示重复比例。

## 数据结构与采样口径

原有请求、Prometheus 和系统 JSON 字段保持不变。`--disable-container-telemetry` 禁用 Docker 发现和事件采集，保留值为 0 的 sandbox 字段。这些字段不是任务资源用量；真实任务另存以下流：

| 流 | 内容 |
|---|---|
| `native_events` | 工作目录创建、进程开始／退出、命令及目录、输出、结果；附单调时钟和墙钟 |
| `native_process_metrics` | 目标每 100 ms 扫描任务根进程及后代；PID／启动时刻、CPU ticks、RSS 字节、`/proc/PID/io`、CPU／内存允许节点 |
| `native_responses` | 会话、阶段、原始 SSE 响应事件与时间 |

本机事件和进程流使用 `schema_version: native-1.0`；`native_responses` 的单条记录直接含 `session_id`、`phase`、`mono_ns`、`sse`，没有额外版本字段。进程采样每 10 次附 NUMA map 页计数和策略。短命进程可能漏采，RSS 汇总会重复计算共享页，不能替代容器 cgroup 的记账。

主机／GPU 的目标间隔为 100 ms，Prometheus 目标轮询间隔为 500 ms，均不是实时性保证。各后端 `/metrics` 依次获取，时间并不完全同步。代理的首个输出时间可能对应推理或工具调用；一个 SSE chunk 可能包含多个 token，chunk 间隔不能直接当作逐 token ITL。缺少逐 chunk usage 时，当前记录器把该 chunk 的 token 增量记作 1。

`engine_processes_ready.json` 保留模型就绪时的进程及节点快照；`exp_manifest.json` 保留准确命令、阶段时间、cgroup 前后状态、退出码与校验结果。原始引擎日志留在数据盘，仓库保留最后 300 行。

## 工具协议版本和失败保留

首次协议 A 在编译／测试两轮分别只开放 `build`／`test`。首次 12 组中有两个部分失败组：K=1 为 31／32 通过，8 卡组为 138／140 通过。三个失败实例都在测试轮返回了“没有 test 工具”的文字；请求记录中实际提供了 `test`。这些是任务流程失败，HTTP 请求均成功，失败数据没有被删除。

协议 B 在两轮均开放稳定的 `[build, test]` 声明，执行器仍检查当前应执行的阶段。用协议 B 完整重跑 K 对照和 GPU 扩展共六组，全部通过，放在 `native_matrix_stable_tools/`。第一、二类最终仍使用 `native_matrix/` 的 A 版本；不能把 A、B 当成统一协议的一次完整试验，也不能把复测后的通过记录当作首次成功率。

两个目录分别保留任务参数和 `workload_hashes.json`。C++ 负载未改，第二版沿用第一次 20 个参考执行结果，并在 `oracle/reference.json` 记录引用；不是重新做了 20 次参考执行。当前客户端已经是 B 版本，第一次 A 目录的冻结 hash 会拒绝它；复现 A 应使用对应历史代码版本。

## 重跑入口及当前机器依赖

以下是**命令模板**，不是要求覆盖已完成结果。驱动依赖现有运行目录里的 `native_smoke/exp_manifest.json`，用它构造模型命令；仅有矩阵 YAML 并不足以从空目录开始运行。开始新实验前需准备独立输出目录、冻结任务与代码 hash、通过参考检查，并重新检查 GPU／NUMA／cgroup／路径和端口。

```bash
/opt/tiger/data/log/qwen4-vllm-sandbox-bench/envs/harbor/bin/python \
  /home/tiger/lyf/qwen4-vllm-sandbox-bench/collectors/native_matrix.py \
  --run-dir "/home/tiger/lyf/qwen4-vllm-sandbox-bench/data/<run_id>" \
  --asset-root /opt/tiger/data/log/qwen4-vllm-sandbox-bench \
  --matrix-subdir native_matrix_stable_tools \
  --experiments native03a_rollout_k1 native03b_rollout_k4 native03c_rollout_k8 \
                native04a_dp2_c32 native04b_dp4_c64 native04c_dp8_c128
```

环境目录名为 `envs/harbor`，本机驱动只是复用其中的 Python 和采集依赖，没有调用 Harbor 任务执行器。驱动跳过已经标记通过的组合，拒绝覆盖已有实验目录；重跑必须使用新的数据目录并匹配冻结记录。每组关闭服务、检查数据大小并提交本地 Git，代码没有推送步骤。

## 使用结果前的限制

当前是约 7.6–18.9 秒负载窗口的执行校验，没有统计重复、随机顺序、置信区间或长期稳定性测试，也没有吞吐、TTFT／ITL 分位数的性能结论。回放不保留绝对到达时刻且输出可能变化；NUMA 对照同时影响 CPU 与内存资源；4 卡到 8 卡还增加了第二个 NUMA 节点。cgroup 中已有负载和缓存，8 卡阶段观察到缓存回收而没有 OOM。

对照解释还受任务同质化、K 组任务构成变化、采样误差、代理开销、页缓存和前缀缓存放置影响。完整细节、数量口径和原始证据索引，以本次运行目录中的中文 `NATIVE_RESULTS.md` 为准。

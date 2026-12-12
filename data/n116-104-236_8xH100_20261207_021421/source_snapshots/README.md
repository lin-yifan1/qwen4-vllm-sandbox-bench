# 实验源码归档

这些文件于 2026-12-12 从本地 Git 历史逐字节导出，用于在后续合并提交后继续核对实验实现。它们不是新实验或更新后的测量数据。

| 目录 | 来源 commit | 对应记录 |
|---|---|---|
| `original_collector/` | `dc125d3` | 最早的串行 NVML 采样预检 |
| `native_preflight/` | `63839ca` | 并行采集验证、合成 SSE 检查和早期模型 smoke／c16／c32／回放 |
| `protocol_a/` | `2967256` | `native_matrix/` 的参考执行、两任务预检和首次 12 组 |
| `protocol_b/` | `2fc7892` | `native_matrix_stable_tools/` 的 6 组复测 |

每个矩阵快照保存驱动、工具客户端、采集器、回放器、负载生成器、配置和采集器依赖。早期测试客户端已保存在原 `native_smoke/client.py` 和 `native_load/client.py`，不再重复复制。

`provenance.json` 记录历史来源、快照路径和 SHA256，同时保存整理前全部 440 个非 Markdown 运行文件的 SHA256。协议 A/B 的工作负载哈希与各自原始 `workload_hashes.json` 一致。历史 commit ID 是来源说明；远端仅保留合并提交时也可以直接核对归档文件。

当前入口 `collectors/native_matrix.py` 在采集结束后修正了整批失败的退出码；A/B 快照保留的是修正前实际执行版本。原始工具响应、时间戳、实验状态和失败记录均保持原样。

快照用于审计和恢复对应版本，不能直接从此子目录启动实验：代码原先以仓库根目录解析相对路径，并依赖原模型／Python 环境、硬件拓扑及输出目录。离线检查使用仓库根目录的 `tools/verify_result_bundle.py`。

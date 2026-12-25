<div align="center">

# 在 24× A800 上服务 Kimi K3.1（2.8T MoE）— k31q + DFlash2 + 流水线并行

**[English](./README.md) | [简体中文](./README.zh-CN.md)**

![GPU](https://img.shields.io/badge/GPU-24%C3%97A800--80G-2f6fdb) ![Context](https://img.shields.io/badge/context-393K_tokens-0f9d58) ![Throughput](https://img.shields.io/badge/peak_633_tok%2Fs_total_(c16)-e8710a) ![License](https://img.shields.io/badge/license-MIT-blue)

一套生产级配方、补丁集与基准测试纪律，用于在 **官方 MXFP4 部署路径无法支持的 A800（SM80）节点**上服务**月之暗面 Kimi K3.1**——包括上游明确不支持yet的"流水线并行之上的投机解码"。

全文按以下结构组织：**问题 → 缺件 → 做法 → 数据 → 验证邀约。**

</div>

---

## TL;DR

下表所有数字均为 **24 卡生产口径**（TP8×PP3，3 节点，39/39/15 切分），12-24 对在线服务实测——原始 `bench-results/c01–c20.json` 留存在集群上。

| 指标 | 数值（24 卡生产） |
|---|---|
| 单流解码 | 短 prompt **35.7 tok/s**（DFlash2）· 单请求解码峰值 **64.8 tok/s**（128K 上下文） |
| 聚合吞吐，16 路（峰值） | 生成 **118.4 tok/s** / 总计 **633 tok/s**（含输入） |
| 聚合吞吐，20 路稳态 | **115.2 / 616 tok/s** · 首字延迟中位数 2.7 s |
| 长上下文 | **393K** · 384K needle 实测通过 |
| 长上下文 TTFT | 64K 冷启动 **22.3 s** · 262K（131K 未命中）**62.9 s** |
| 质量 | **MMLU 5-shot 90.70%±1.20**（lm-eval）· AIME 2025 **96.7%**（采样平均判分口径） |

> 哪个参数真正提升吞吐，是在 **16 卡双节点调优口径**（12-16~12-21，16 路生成峰值 267.8 tok/s）里用同轮 A/B 裁决出来的——含回滚项的完整记录见 [`docs/tuning-log.md`](docs/tuning-log.md)。16 卡与 24 卡口径不可直接互比，上文每条数字都标注了所属口径。

![Throughput vs concurrency](assets/throughput-concurrency.svg)

## 1 · 问题

在 Ampere 上服务 Kimi-K3 级 MoE（93 层、896 专家、KDA+MLA 混合架构），三个上游缺口会叠加在一起：

1. **官方 checkpoint 装不下、也跑不起来。** MXFP4 版本约 1.56 TB——算上 KV pool 已超 16× A800-80G（1.28 TB 显存），且其 kernel 只对 Hopper/Blackwell（SM90/SM120）放行。
2. **流水线并行 × 投机解码不被支持。** PP 是 16–24 卡跨 2–3 节点最自然的切分方式，但上游（vLLM ≤ 0.15，有文档明示）在 PP 下禁用投机解码，draft-over-PP 至今仍是未决 issue（[vllm-project/vllm#63158](https://github.com/vllm-project/vllm/issues/63158)）。缺了它，draft 模型只增加延迟、不贡献吞吐。
3. **bf16 KV 封顶了容量。** bf16 KV cache 全集群只能装约 138 万 tokens——这是所有调优开始前的并发上限。

| | 官方 MXFP4 路径 | 本仓库（k31q v2） |
|---|---|---|
| 权重占用 | ~1,561 GB | **~691 GB** |
| 装进 16× A800-80G | ✗ | **✓**（KV pool 20 GiB/卡 + 160 GiB CPU offload） |
| SM80 kernel | ✗（SM90/SM120 gate） | **✓** backport marlin MoE + MLA attention |
| 投机解码 | ✗ PP 下不支持（≤0.15） | **✓** DFlash2 draft（n=4，block rejection）跑在 PP 末级 |
| 最大上下文 | — | **393,216 tokens** |

![Cluster topology](assets/architecture.svg)

### 生产演进

| 阶段 | 拓扑 | 时间 | 角色 |
|---|---|---|---|
| 调优战役 | TP8×PP2，2 节点，**16 卡** | 12-16 → 12-21 | 同轮 A/B 裁决所有生产参数（16 路生成峰值 267.8 tok/s）；记录见 [`docs/tuning-log.md`](docs/tuning-log.md) |
| **现役生产** | TP8×PP3，3 节点，**24 卡**，层切分 39/39/15 | 12-21 → 今 | 在线服务；并发曲线（35.7→633 tok/s）、长上下文 TTFT（64K 22.3s / 262K 62.9s）测于此 |

多加的节点换来更大的 KV 池余量（20 GiB × 24），支撑 20 路稳态负载；同一套补丁、同一套调优配方，两种配置通吃。

## 2 · 缺件

以下每一件在上游都没有 Ampere 可用的形态，全部靠补丁补齐：

- **SM80 MoE + attention kernel。** marlin MoE gate 只放行 `SM90/SM120`；MLA extend/decode kernel（含 `Lk == 160` head-dim 分支）需要 SM80 几何修复。
- **Ampere 上的 MLA fp8 KV。** `fp8_ds_mla` 布局是**纯存储态**的——页在读取时反量化，不需要任何原生 fp8 运算——但上游没有 SM80 路径。同一论据正在 vLLM 侧推进：[vllm-project/vllm#59016](https://github.com/vllm-project/vllm/issues/59016)（RFC：sm80/sm86 上 MLA 的 software-dequant fp8 KV）。
- **能在 PP 下存活的投机解码。** PP 下的 draft 微批会把每请求 draft tokens 切错（`num_draft_tokens_per_req`）；CUDA graph capture 默认只覆盖 batch 1。
- **运维粘合层。** 端口释放竞态、孤儿容器、形同虚设的就绪检查——都不起眼，但每一件都在承重。

## 3 · 做法

针对 SGLang 0.5.23 PyPI wheel 的 12 个补丁，全部在 [`patches/`](patches/)：

| 补丁 | ~行数 | 作用 |
|---|---:|---|
| `srt_mem_cache_memory_pool.py` | 3,944 | KDA+MLA 混合 KV/state 池、fp8_ds_mla、分层 offload |
| `srt_models_kimi_k3.py` | 3,365 | K3.1 模型接线：24 层 gated-MLA + 69 层 KDA |
| `srt_arg_groups_overrides.py` | 3,122 | 新模型参数面 |
| `kernels_ops_attention_extend_attention.py` | 1,324 | SM80 上的 MLA prefill 几何 |
| `kernels_ops_attention_decode_attention.py` | 1,201 | MLA decode（含 Lk==160 分支） |
| `srt_layers_quantization_mxfp4.py` | 1,208 | MXFP4 MoE marlin 路径 |
| `srt_configs_model_config.py` | 1,625 | 注册 `kimi_k31` 架构 |
| `srt_multimodal_processors_kimi_k3.py` | 144 | vision processor |
| `srt_configs_hybrid_arch.py` | 95 | 混合架构配置 |
| `srt_layers_quantization_mxfp4_marlin_moe.py` | 73 | **SM90/SM120 gate 放宽 → SM80** |
| `srt_configs_kimi_k3.py` | 34 | config 默认值 |
| `kernels_ops_attention_kda_fused_decode.py` | 13 | KDA 融合 decode kernel |

加上保住生产安全的运维纪律：

- **看门狗 + 自动重启**：崩溃 → 自动拉起 → 自动 bench 冒烟，全程留痕
- **转正闸门**：变更必须先在同协议 A/B 中胜出 + 看门狗绿灯，才进生产
- **证据分级**：本 README 里每个数字都能追溯到集群上保留的原始 `bench-result.txt` / `.jsonl`

## 4 · 数据

两套基准协议，原始日志全部保留。收益只有在同轮 A/B 胜出后才转正；失败候选一律回滚，也列在表里。

![Tuning chain](assets/tuning-chain.svg)

**协议 A**（vLLM `benchmark_serving`，16 路，64 prompts × 512 进/256 出）：`205.35 → 244.23 → 254.73 → 267.80 tok/s`
**协议 B**（20 路稳态，ABBA 控制）：`360 → 509–515 tok/s`，A 腿复跑（351）证实收益是真实的、不是时间漂移。

| 步骤 | 变更 | 结果（协议 A） | 裁决 |
|---|---|---:|---|
| baseline-original | socket 绑定 + 16 路 | 205.35 | 保留 |
| exp3 | max-num-batched-tokens 3072→6144，KV pool 24→20 GiB/卡 | 244.23 | **保留**（TTFT 11,220→930 ms） |
| exp5 | prefix retention 9216 | 254.73 | **保留** |
| iter5 | CUDA graph capture sizes [1..16] | 267.80 | **保留** |
| iter7 | DBO `pp-p2p-overlap` | — | **保留**（step-time 闸门 −10%） |
| draft d8/d6 | draft NUM_TOKENS 11→8/6 | 251.20 / 249.06 | 回滚 |
| accept-weight 0.60 | 投机解码接受权重 | 242.51 | 回滚 |
| MBT 8192 | max-num-batched-tokens | 229.81 | 回滚（6144 才是甜点） |

### 延迟与长上下文

![Latency and long-context](assets/latency-context.svg)

- **384K needle 测试 PASS**——在 300,629 tokens 处精确命中哨兵（冷 148.5 s / 热 4.8 s）
- 64K 冷 prompt 首字延迟：**22.3 s**；262K（131K 未命中）：**62.9 s**（prefix cache 跳过一半 prefill；测于 12-23，同为 24 卡 PP3 但投机方法当时还是 DSpark n=11，现役已切 DFlash2 n=4）
- 全程质量抽查：**AIME 2025 96.7%（29/30）**、**MMLU 5-shot 90.70%±1.20**（lm-eval harness）

## 5 · 验证邀约

复现所有数字所需的材料都在仓库里：

- **基准协议**：[`docs/bench-protocol.md`](docs/bench-protocol.md)——固定 prompt、固定采样、同轮 A/B 规则
- **驱动脚本**：[`scripts/bench/`](scripts/bench/)——13 个基准/转正脚本，含端口竞态与孤儿容器处理
- **调优日志**：[`docs/tuning-log.md`](docs/tuning-log.md)——上面每一步，含负结果
- **SM80 踩坑**：[`docs/findings-sm80.md`](docs/findings-sm80.md) 与 [`docs/sm80-blockers.md`](docs/sm80-blockers.md)——Ampere 上什么会坏、为什么

如果你也在 A800/SM80 上服务 Kimi-K3 级模型、撞上了 §2 里的任何一个缺口，欢迎提 issue——这些补丁只在一个集群上验证过，独立复现正是我们想看到的。引擎侧 fp8-KV-for-MLA 的讨论在 [vllm-project/vllm#59016](https://github.com/vllm-project/vllm/issues/59016) 继续。

## 鸣谢

站在巨人的肩膀上：

- **[darkmaniac7](https://huggingface.co/darkmaniac7)** —— **k31q v2** 量化权重（约 691 GB 混合精度 checkpoint）的作者，本部署正是围绕它构建。量化质量归功于他；本仓库只负责把它服务起来的工程部分。
- **fiore-lab** —— EXL3 转换工作与 k31q 生态背后的兼容性分析；其公开的 top-1 一致率方法论（98.46% vs 参考实现）是我们组织质量对比的锚点。
- **[月之暗面 Moonshot AI](https://moonshotai.github.io/Kimi-K3/thoughts.html)** —— 开源 Kimi K3 权重与技术报告，并提供 KVV 验证工具链。
- **SGLang 与 vLLM 社区** —— 本补丁集所修改的地基；lm-eval-harness 与 inspect-ai 评测工具。

所用权重：社区 k31q v2 版本（darkmaniac7）、EXL3 3-bit 转换（fiore-lab）、原版权重（月之暗面）。请查阅并遵守各自对应的模型许可。

## 许可

MIT —— 见 [LICENSE](LICENSE)。补丁修改自上游 SGLang；其代码适用上游许可。

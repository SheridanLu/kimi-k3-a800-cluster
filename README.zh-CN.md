<div align="center">

# 在 16× A800 上服务 Kimi K3.1（2.8T MoE）— k31q + DSpark + 流水线并行

**[English](./README.md) | [简体中文](./README.zh-CN.md)**

![GPU](https://img.shields.io/badge/GPU-16%C3%97A800--80G-2f6fdb) ![Context](https://img.shields.io/badge/上下文-393K_tokens-0f9d58) ![Throughput](https://img.shields.io/badge/聚合吞吐-509%E2%80%93515_tok%2Fs_(c20)-e8710a) ![License](https://img.shields.io/badge/许可-MIT-blue)

一套生产级配方、补丁集与基准测试纪律，用于在**官方 MXFP4 部署路径无法支持的 A800（SM80）节点**上服务 **月之暗面 Kimi K3.1** —— 包括上游明确尚未支持的"流水线并行之上跑投机解码"。

</div>

---

## 一图速览（TL;DR）

| 指标 | 调优前 | 调优后 | 提升 |
|---|---:|---:|---|
| 单流解码（tok/s） | 9.4 | **58.6** | **6.3×** |
| 中位 TTFT，16 路（ms） | 11,220 | **930** | **12.1×** |
| 聚合吞吐，20 路稳态（tok/s） | 360 | **509–515** | **+40%** |
| 聚合吞吐，16 路调优链（tok/s） | 205.4 | **267.8** | **+30%** |
| 长上下文 | — | **393K** | 384K needle 实测通过 |
| 精度保持 | — | **AIME 96.7% · MMLU 90.70%** | 全程无回退 |

![关键提升](assets/headline-speedups.svg)

![集群拓扑](assets/architecture.svg)

## 结果

### 每一步都实测，每一分收益都留痕

两套基准口径，原始日志全部留档。收益只在同轮 A/B 跑赢现役配置后才转正；失败候选一律回滚，且全部列出。

![调优链](assets/tuning-chain.svg)

**口径 A**（vLLM `benchmark_serving`，16 路，64 prompts × 512 入 / 256 出）：`205.35 → 244.23 → 254.73 → 267.80 tok/s`
**口径 B**（20 路稳态，ABBA 交叉对照）：`360 → 509–515 tok/s`，A 段复测（351）证实提升是真实的，不是时间漂移。

### 调优步骤到底改了什么

| 步骤 | 改动 | 结果（口径 A） | 裁决 |
|---|---|---:|---|
| baseline-original | 网卡绑定 + 16 路 | 205.35 | 保留 |
| exp3 | MBT 3072→6144，KV 池 24→20 GiB/GPU | 244.23 | **转正**（TTFT 11,220→930 ms） |
| exp5 | prefix retention 9216 | 254.73 | **转正** |
| iter5 | CUDA graph capture sizes [1..16] | 267.80 | **转正** |
| iter7 | DBO `pp-p2p-overlap` | — | **转正**（step-time 门槛 −10%） |
| draft d8/d6 | draft NUM_TOKENS 11→8/6 | 251.20 / 249.06 | 回滚 |
| accept-weight 0.60 | 投机解码接受权重 | 242.51 | 回滚 |
| MBT 8192 | max-num-batched-tokens | 229.81 | 回滚（甜点是 6144） |

### 延迟与长上下文

![延迟与长上下文](assets/latency-context.svg)

- **384K needle 测试 PASS** —— 在 300,629 token 处精确命中哨兵（冷 148.5 s / 热 4.8 s）
- 64K 冷提示 TTFT：**22.3 s**；262K 且 131K 未命中：**62.9 s**（prefix cache 跳过一半 prefill）
- 全调优过程精度：**AIME 2025 96.7%（29/30）**、**MMLU 5-shot 90.70%±1.20**（lm-eval 官方口径）

## 为什么这件事不平凡

官方 MXFP4 权重约 1.56 TB —— 算上 KV cache 根本装不进 16× A800（1.28 TB 显存），且其 kernel 只对 Hopper/Blackwell 放行。我们的路径：

| | 官方 MXFP4 路径 | 本仓库（k31q v2） |
|---|---|---|
| 权重占用 | ~1,561 GB | **~691 GB** |
| 装进 16× A800-80G | ✗ | **✓**（KV 池 20 GiB/GPU + 160 GiB CPU offload） |
| SM80 kernel | ✗（仅放行 SM90/SM120） | **✓** 移植 marlin MoE + MLA attention |
| 投机解码 | ✗ PP 之上不支持（≤0.15） | **✓** DSpark 草稿模型挂在 PP 末级 |
| 最大上下文 | — | **393,216 tokens** |

### 相对上游（SGLang 0.5.23）改了什么

12 个补丁，全部在 [`patches/`](patches/)，基于 PyPI wheel：

| 补丁 | ~行数 | 作用 |
|---|---:|---|
| `srt_mem_cache_memory_pool.py` | 3,944 | KDA+MLA 混合 KV/状态池、fp8_ds_mla、分级 offload |
| `srt_models_kimi_k3.py` | 3,365 | K3.1 模型接线：24 层 gated-MLA + 69 层 KDA |
| `srt_arg_groups_overrides.py` | 3,122 | 新模型参数面 |
| `kernels_ops_attention_extend_attention.py` | 1,324 | SM80 上的 MLA prefill 几何修正 |
| `kernels_ops_attention_decode_attention.py` | 1,201 | MLA decode，含 Lk==160 分支 |
| `srt_layers_quantization_mxfp4.py` | 1,208 | MXFP4 MoE marlin 路径 |
| `srt_configs_model_config.py` | 1,625 | 注册 `kimi_k31` 架构 |
| `srt_multimodal_processors_kimi_k3.py` | 144 | 视觉 processor |
| `srt_configs_hybrid_arch.py` | 95 | 混合架构配置 |
| `srt_layers_quantization_mxfp4_marlin_moe.py` | 73 | **把 SM90/SM120 gate 放宽到 SM80** |
| `srt_configs_kimi_k3.py` | 34 | 配置默认值 |
| `kernels_ops_attention_kda_fused_decode.py` | 13 | KDA 融合 decode kernel |

此外还有和 kernel 同样重要的运维胶水：服务 watchdog、端口真释放竞态修复、孤儿容器清理、真正会检查就绪状态的 ready-check。

## 运维纪律

- **Watchdog + 自动重启**：崩溃 → 自动重启 → 自动跑 smoke 基准，全程留日志
- **转正门槛**：改动只有先赢下同口径 A/B、watchdog 全绿，才进生产
- **证据分级**：README 里每个数字都能追溯到集群上留档的原始 `bench-result.txt` / `.jsonl`

## 仓库结构

```
├── patches/sglang-k31q-pp/     # 上述 12 个补丁（在线服务路径）
├── patches/sglang-sm80-mxfp4/  # 早期 SM80 MXFP4 战役（backport、attention、投机解码）
├── scripts/bench/              # 13 个基准/转正驱动脚本（A/B 纪律）
├── docs/                       # 调优日志、基准协议、SM80 发现与阻塞项
└── assets/                     # 图表（SVG，中英双语）
```

## 鸣谢

站在巨人的肩膀上：

- **[darkmaniac7](https://huggingface.co/darkmaniac7)** —— **k31q v2** 量化权重（约 691 GB 混合精度 checkpoint）的作者，本部署正是围绕它构建。量化质量归功于他；本仓库只负责把它服务起来的工程部分。
- **fiore-lab** —— EXL3 转换工作与 k31q 生态背后的兼容性分析；其公开的 top-1 一致率方法论（对参考 98.46%）是我们构建质量对比框架的锚点。
- **[月之暗面 Moonshot AI](https://moonshotai.github.io/Kimi-K3/thoughts.html)** —— 开源 Kimi K3 权重与技术报告，并提供 KVV 验证工具链。
- **SGLang 与 vLLM 社区** —— 本补丁集所修改的地基；lm-eval-harness 与 inspect-ai 提供评测工具。

所使用权重：社区 k31q v2 版本（darkmaniac7）、EXL3 3-bit 转换（fiore-lab）、原版权重（月之暗面）。请查阅并遵守各自对应的模型许可。

## 许可

MIT —— 见 [LICENSE](LICENSE)。补丁修改了上游 SGLang；上游代码适用其原有许可。

</div>

# `qwen4_fast`

**Zero-Python C++17 + Blackwell `sm_120a` CUDA inference engine for `Qwen4-35B-A3B-NVFP4` + `DFlash2` on a single RTX 5090.**  
**零 Python、纯 C++17 + Blackwell `sm_120a` CUDA 推理引擎，在单卡 RTX 5090 上极致加速 `Qwen4-35B-A3B-NVFP4` + `DFlash2`。**

> **Two verified precision tiers in one binary:**  
> **单二进制内置两档完整验证的精度模式：**
> - **`--fp6` (Zero-Loss Flagship, 100% Exact BF16 `lm_head`)**: **`1,527 tok/s` peak · `1,276 tok/s` avg** across all 164 HumanEval problems (**`93.90%`**, `+1.22%` over BF16 ref!) · **`1,051 tok/s` avg** on GSM8K-200 (**`98.50%`**) · **`2.97 ms` `T=1`**  
>   **`--fp6`（零损旗舰档，100% 比特精确 BF16 `lm_head`）**：HumanEval-164 全部 164 题实测 **峰值 `1,527 tok/s` · 平均 `1,276 tok/s`**（通过率 **`93.90%`**，较 BF16 基准 **`+1.22%`**）· GSM8K-200 **平均 `1,051 tok/s`**（**`98.50%`**）· **`T=1` 仅 `2.97 ms`**
> - **`--fp4` (Max-Speed Tier)**: **`1,631 tok/s` peak · `1,374 tok/s` avg** across all 164 HumanEval problems · **`1,088 tok/s` avg** on GSM8K-200 · **`2.68 ms` `T=1`** (`372 tok/s` no-spec!) · **`4.16 ms` `T=8`** · **`335 µs` DFlash2**  
>   **`--fp4`（极速档）**：HumanEval-164 全量 **峰值 `1,631 tok/s` · 平均 `1,374 tok/s`** · GSM8K-200 **平均 `1,088 tok/s`** · **`T=1` 仅 `2.68 ms`**（无投机自回归 `372 tok/s`）· **`T=8` 仅 `4.16 ms`** · **DFlash2 草稿仅 `335 µs`**

![qwen4_fast RTX 5090 Real-Time Benchmark](assets/qwen4_fast_rtx5090_benchmark.gif)

---

## Verified Single-Stream RTX 5090 Results / 单卡 RTX 5090 单流实测结果

All numbers measured on **`1× NVIDIA GeForce RTX 5090`** (32 GB GDDR7, `25.25–25.50 / 31.36 GiB` VRAM used, `~6 GiB` free, 575 W, CUDA 13.2, deterministic greedy `temp=0`). Full logs & surgical ablations in [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) and [`benchmarks/`](benchmarks/).  
所有数据均在 **`1× NVIDIA GeForce RTX 5090`**（32 GB GDDR7，显存占用 `25.25–25.50 / 31.36 GiB`，剩余 `~6 GiB`，575 W，CUDA 13.2，确定性贪心 `temp=0`）上实测；完整原始日志与消融实验见 [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) 及 [`benchmarks/`](benchmarks/)。

| Metric (`1× RTX 5090`, Single-Stream Greedy) / 指标 | **`--fp4`** *(Max-Speed / 极速档)* | **`--fp6`** *(Flagship / 零损旗舰)* | **Unquantized `REF`** *(未量化基准)* | **`qwengine`** *(Open SOTA)* | **Perence V24** *(Closed / 闭源)* |
|---|---:|---:|---:|---:|---:|
| **HumanEval-164 `pass@1`** | `150/164 (91.46%)` | **`154/164 (93.90%, +1.22% Δ!)`** | `152/164 (92.68%)` | — | — |
| **HumanEval-164 Speed (avg / p95 / peak) 速度** | **`1,374.4`** / `1,535.3` / **`1,631.1 tok/s`** | **`1,275.9`** / `1,430.9` / **`1,527.1 tok/s`** | `1,197.0` / `1,322.0` / `1,399.3 tok/s` | `700–1,400+` *(peak)* | `1,083` *(internal)* |
| **GSM8K-200 Exact Match 准确率** | `195/200 (97.50%)` *(`197` w/ `--moe-w4a4`)* | **`197/200 (98.50%, -0.50% Δ)`** | `198/200 (99.00%)` | — | — |
| **GSM8K-200 Speed (avg / peak) 速度** | **`1,088.3`** / **`1,454.2 tok/s`** *(`1,538` w/ W4A4)* | **`1,051.0`** / **`1,394.8 tok/s`** | `971.0` / `1,278.7 tok/s` | — | — |
| **`T=1` Target Graph (`nospec`) 单步延迟** | **`2.685 ms`** (`372.4 tok/s`) | **`2.973 ms`** (`336.4 tok/s`) | `3.311 ms` | `3.080 ms` | — |
| **`T=8` Target Verify Graph 验证延迟** | **`4.156 ms`** (`240.6/s`) | **`4.589 ms`** | `4.609 ms` | `~4.15 ms` | `4.960 ms` |
| **`DFlash2` Draft Block (`K=8`) 草稿延迟** | **`335 µs`** | **`335 µs`** | `340 µs` | `~350–390 µs` | `397.2 µs` |
| **Context Ingest (`acc=5`) 上下文写入** | **`25 µs`** | **`25 µs`** | `25 µs` | — | `57.0 µs` |
| **`MEGA` Step (`Draft+Ver` / `Full+RB`) 全步** | **`4.435 ms` / `4.492 ms`** *(`4.180 / 4.405` w/ W4A4)* | `4.717 ms` / `4.696 ms` | `4.801 ms` | `4.543 ms` | `~5.41 ms` |
| **`LM Head` (`B=1` / `B=8` COLD) 词表头** | `183 µs` / `183 µs` *(NVFP4)* | **`300 µs` / `330 µs`** *(100% Exact BF16!)* | `298 µs` / `323 µs` *(Exact BF16)* | — | — |
| **Spec Parity (`nospec == dflash2 == hybrid`) 一致性** | **`10/10` (`256/256`, `0`-token diff)** | **`10/10` (`256/256`, `0`-token diff)** | **`10/10` (`256/256`, `0`-token diff)** | `0`-diff reported | Closed |

> **Honest Scope Note**: `qwen4_fast` is purpose-built for lowest-latency single-stream decode (`<= 4K` context, BF16 KV cache, stock 575 W RTX 5090). For long-context prefill (`8K–256K`), **Basalt** (`18k–23k tok/s` prefill) leads; for high-concurrency multi-stream serving, **vLLM / SGLang** lead.  
> **适用范围说明**：`qwen4_fast` 专为极限低延迟单流解码优化（`<= 4K` 上下文、BF16 KV Cache、默认 575 W RTX 5090）。若需要 `8K–256K` 超长上下文预填充，**Basalt**（`18k–23k tok/s`）表现更优；若需要高并发多路服务，建议使用 **vLLM / SGLang**。

---

## Key Architecture Highlights (Blackwell `sm_120a`) / 核心架构亮点

1. **100% Bit-Exact BF16 `lm_head` in `299–300 µs` (`jmeans-MXFP6`)**  
   **`299–300 µs` 实现 100% 比特精确 BF16 `lm_head`（`jmeans-MXFP6`）**
   - Scans Qwen4's `248,320`-row vocabulary in native Blackwell **`sm_120a` MXFP6 (`e2m3`)** (`397 MB`, `1,328 GB/s`) using mathematically sound Cauchy-Schwarz upper bounds (`99.992%` pruned at `B=1` -> only `~19` survivors verified in exact BF16!).  
     使用 Blackwell 原生 **`sm_120a` MXFP6 (`e2m3`)**（仅 `397 MB`，带宽 `1,328 GB/s`）结合严格柯西-施瓦茨上界扫描全部 `248,320` 词表，`B=1` 剪枝率达 **`99.992%`**，仅对约 `19` 个候选执行精确 BF16 验证。
   - Delivers **`100.000%` bit-exact BF16 argmax** (`1/1` & `8/8`) with **zero accuracy bleed**.  
     保证 **`100.000%` 比特精确 BF16 argmax**（`1/1` 与 `8/8` 零误差），彻底杜绝量化 `lm_head` 掉点。

2. **Two Verified On-GPU Quantized Tiers (Zero Custom Checkpoints Required)**  
   **启动时 GPU 在线量化双档模式（无需额外权重文件）**
   - **`--fp6`**: On-GPU startup quantization of all 30 GDN + 10 QSA projections to native Blackwell **MXFP6 (`e2m3`)** (`1,288 → 1,006 MB`) + **Block-32 UE8M0 MXFP8 Shared Expert** (`252 → 124 MB`, 64× finer scaling than per-row FP8 -> lifted HumanEval-164 to **`154/164 = 93.90%`**!) + **FP16-TC NVFP4 MoE** + **100% Exact BF16 `jmeans-MXFP6` `lm_head`**.  
     **`--fp6`**：启动时将 30 层 GDN + 10 层 QSA 投影在线量化为原生 Blackwell **MXFP6 (`e2m3`)**（`1,288 → 1,006 MB`），共享专家采用 **Block-32 UE8M0 MXFP8**（比按行 FP8 粒度细 64 倍，将 HumanEval-164 提升至 **`154/164 = 93.90%`**），搭配 **FP16-TC NVFP4 MoE** 与 **100% 精确 BF16 `jmeans-MXFP6` `lm_head`**。
   - **`--fp4`**: Native Blackwell **NVFP4 (`e2m1`)** GDN/QSA (`1,288 → 724 MB`) + **Block-32 MXFP8 Shared** + **FP16-TC NVFP4 MoE** + **NVFP4 `lm_head`** (`183 µs`, `1,567 GB/s`). Also supports opt-in **`--moe-w4a4`** (native `mma_m16n8k64_nvfp4` W4A4 MoE -> `4.180 ms` draft+verify, `197/200` GSM8K!).  
     **`--fp4`**：GDN/QSA 投影量化为原生 Blackwell **NVFP4 (`e2m1`)**（`1,288 → 724 MB`），搭配 **Block-32 MXFP8 共享专家**、**FP16-TC NVFP4 MoE** 与 **NVFP4 `lm_head`**（`183 µs`，`1,567 GB/s`）；另提供可选 **`--moe-w4a4`**（原生 `mma_m16n8k64_nvfp4` W4A4 MoE，草稿+验证低至 `4.180 ms`，GSM8K `197/200`）。

3. **Blackwell FP16-TC NVFP4 MoE (`mma_m16n8k16_f16`)**  
   **Blackwell FP16 张量核 NVFP4 MoE**
   - Startup warp-transposed 64B NVFP4 experts (`ZERO` extra VRAM) with exact FP32 group-16 dequant (`2,490 GB/s` effective L2+GDDR7). Gate B ablation proved FP16-TC MoE beats W4A4 MoE on BOTH HumanEval accuracy (`154` vs `149`) and real-world throughput (`1,374` vs `1,339 tok/s` via higher DFlash2 acceptance and zero extra quant launch).  
     启动时就地完成 64B Warp 转置（零额外显存）并执行精确 FP32 分组-16 反量化（L2+GDDR7 等效带宽 `2,490 GB/s`）；消融实验表明 FP16-TC MoE 在 HumanEval 精度（`154` vs `149`）与实测吞吐（`1,374` vs `1,339 tok/s`，更高 DFlash2 接受率且省去 40 次激活量化启动）上全面胜出 W4A4 MoE。

4. **Zero-Atomic Static CUDA Mega-Graphs + Full Hardware PDL**  
   **零原子操作静态 CUDA Mega-Graph + 全链路硬件级 PDL**
   - Full `commit + rollback + DFlash2 draft + B=8 target verify` captured into a single static Mega-Graph with `30`-layer GDN + Layer-1 zero-copy UVA Engram/PLE rollback 100% overlapped on `stream_aux`, 16-split 1-wave HC `W_down`, 128-CTA zero-split HC `W_up`, and Blackwell `griddepcontrol` PDL chaining (`335 µs` DFlash2 draft, `25 µs` ingest).  
     将完整的 `提交 + 回滚 + DFlash2 草稿 + B=8 验证` 捕获为单个静态 Mega-Graph：30 层 GDN 与第 1 层零拷贝 UVA Engram/PLE 状态回滚在 `stream_aux` 上 100% 隐藏于草稿计算背后，结合 16-Split 单波次 HC `W_down`、128-CTA 零拆分 HC `W_up` 及 Blackwell `griddepcontrol` 硬件 PDL 流水线（DFlash2 仅 `335 µs`，写入仅 `25 µs`）。

---

## Quickstart (`1× RTX 5090`, CUDA 13.2+) / 快速开始

### 1. Download & Pack Official Community Weights (~45s total, zero custom HF model needed!)
### 1. 下载并打包社区原版权重（全程约 45 秒，无需额外自定义 HF 权重）
```bash
pip install huggingface_hub safetensors transformers datasets tiktoken xgrammar
python3 -c '
from huggingface_hub import snapshot_download
snapshot_download("local-inference-lab/Qwen4-35B-A3B-NVFP4", local_dir="/root/models/qwen4_nvfp4")
snapshot_download("RadixArk/Qwen4-35B-A3B-Dflash2", local_dir="/root/models/dflash2")
'
python3 tools/pack_weights.py
```

### 2. Compile (Blackwell `sm_120a`) / 编译（Blackwell `sm_120a`）
```bash
nvcc -O3 -std=c++17 -gencode=arch=compute_120a,code=sm_120a \
  -Xcompiler -fopenmp -lineinfo \
  csrc/engine.cu -o qwen4_fast -lcudart
```

### 3. Profile & Run Both Tiers / 性能剖析与双档评测
```bash
# Tier 1: --fp6 (Zero-Loss Flagship — 93.90% HumanEval-164, 100% Exact BF16 lm_head)
# 第一档 --fp6（零损旗舰：93.90% HumanEval-164，100% 精确 BF16 lm_head）
./qwen4_fast --fp6 --profile
python3 tools/eval_engine.py 256 --all --fp6

# Tier 2: --fp4 (Max Speed — 1,374 avg / 1,631 peak tok/s, 2.68 ms T=1, 4.16 ms T=8)
# 第二档 --fp4（极速模式：均速 1,374 / 峰值 1,631 tok/s，T=1 2.68 ms，T=8 4.16 ms）
./qwen4_fast --fp4 --profile
python3 tools/eval_engine.py 256 --all --fp4

# Opt-in W4A4 NVFP4-TC MoE (--fp4 --moe-w4a4 -> 4.180 ms draft+verify, 98.5% GSM8K)
# 可选 W4A4 NVFP4-TC MoE（草稿+验证 4.180 ms，GSM8K 98.5%）
./qwen4_fast --fp4 --moe-w4a4 --profile

# Full Gate B Accuracy Suite (HumanEval-164 + GSM8K-200)
# 完整 Gate B 精度验证（HumanEval-164 + GSM8K-200）
python3 tools/eval_accuracy.py --suite all --configs REF,FLAGSHIP,FP6_EXACT,FP4_TURBO
```

---

## Repository Structure / 代码结构

- [`csrc/engine.cu`](csrc/engine.cu) — Full zero-Python engine, static CUDA Mega-Graphs, UVA zero-copy PLE loader, profiler & CLI  
  零 Python 推理引擎主程序、静态 CUDA Mega-Graph、UVA 零拷贝 PLE 加载器、剖析器与命令行入口
- [`csrc/kernels_w18.cuh`](csrc/kernels_w18.cuh) — Wave 18 native Blackwell `sm_120a` MXFP6 (`e2m3`) & NVFP4 GDN/QSA, Block-32 MXFP8 Shared Expert, W4A4 NVFP4-TC MoE, 16-split HC `W_down`, and 128-CTA zero-split HC `W_up`  
  Wave 18 原生 Blackwell `sm_120a` MXFP6/NVFP4 投影、Block-32 MXFP8 共享专家、W4A4 MoE、16-Split HC `W_down` 及 128-CTA 零拆分 HC `W_up` 核函数
- [`csrc/kernels_tc.cuh`](csrc/kernels_tc.cuh), [`csrc/kernels_w15.cuh`](csrc/kernels_w15.cuh), [`csrc/kernels_w16.cuh`](csrc/kernels_w16.cuh) — Blackwell `sm_120a` MXFP8/NVFP4/FP16-TC GEMM, MoE, HyperConnections, and `jmeans-MXFP6` exact `lm_head` kernels  
  Blackwell `sm_120a` MXFP8/NVFP4/FP16-TC GEMM、MoE、HyperConnections 及 `jmeans-MXFP6` 精确词表头核函数
- [`csrc/kernels_ops.cuh`](csrc/kernels_ops.cuh), [`csrc/kernels_dflash2.cuh`](csrc/kernels_dflash2.cuh) — PDL-chained fused GDN recurrence, QSA attention, Engram/PLE dilated conv, DFlash2 drafter  
  支持硬件 PDL 串行的融合 GDN 递推、QSA 注意力、Engram/PLE 空洞卷积及 DFlash2 草稿模型核函数
- [`tools/pack_weights.py`](tools/pack_weights.py) — Fast `.q4b` 64-byte-aligned binary packer (~20s)  
  高速 `.q4b` 64 字节对齐二进制权重打包脚本（约 20 秒）
- [`tools/eval_engine.py`](tools/eval_engine.py) & [`tools/eval_accuracy.py`](tools/eval_accuracy.py) — Gate A (`0`-diff parity) & Gate B (HumanEval-164 + GSM8K-200) verification harnesses  
  Gate A（0-diff 确定性一致性）与 Gate B（HumanEval-164 + GSM8K-200）自动化评测套件
- [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md) & [`benchmarks/`](benchmarks/) — Full raw RTX 5090 logs, experiment ledger (`autoresearch_log.tsv`), and per-problem JSON results  
  完整 RTX 5090 原始基准日志、实验记录台账（`autoresearch_log.tsv`）与逐题 JSON 结果

## License / 开源协议

Apache 2.0 — see [LICENSE](LICENSE).  
采用 Apache 2.0 协议，详见 [LICENSE](LICENSE)。

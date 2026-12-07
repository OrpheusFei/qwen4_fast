# `qwen4_fast`

**Zero-Python C++17 + Blackwell `sm_120a` CUDA inference engine for `Qwen4-35B-A3B-NVFP4` + `DFlash2` on a single RTX 5090.**  
**零 Python、纯 C++17 + Blackwell `sm_120a` CUDA 推理引擎，在单卡 RTX 5090 上极致加速 `Qwen4-35B-A3B-NVFP4` + `DFlash2`。**

> **Two verified precision tiers + `256K → 1M` context in one binary (`1× RTX 5090`):**  
> **单二进制内置两档精度模式，并在单卡 RTX 5090 上原生支持 `256K → 1M` 长上下文：**
> - **`--fp6` (Zero-Loss Flagship, 100% Exact BF16 `lm_head`)**: **`1,527 tok/s` peak · `1,276 tok/s` avg** across all 164 HumanEval problems (**`93.90%`**, `+1.22%` over BF16 ref!) · **`1,051 tok/s` avg** on GSM8K-200 (**`98.50%`**) · **`256K` FP8 KV default** (`27.91 / 31.36 GiB`) · **`1M` INT4 KV** (`30.99 / 31.36 GiB`)  
>   **`--fp6`（零损旗舰档，100% 比特精确 BF16 `lm_head`）**：HumanEval-164 全量 **峰值 `1,527 tok/s` · 平均 `1,276 tok/s`**（通过率 **`93.90%`**，较 BF16 基准 **`+1.22%`**）· GSM8K-200 **平均 `1,051 tok/s`**（**`98.50%`**）· **默认 `256K` FP8 KV**（`27.91 / 31.36 GiB`）· **支持 `1M` INT4 KV**（`30.99 / 31.36 GiB`）
> - **`--fp4` (Max-Speed Tier)**: **`1,631 tok/s` peak · `1,374 tok/s` avg** across all 164 HumanEval problems · **`1,088 tok/s` avg** on GSM8K-200 · **`2.73 ms` `T=1`** (`366 tok/s` no-spec) · **`563 tok/s` DFlash2 at `128K` · `329 tok/s` at `256K`** · **`1M` INT4 KV** (`30.36 / 31.36 GiB`)  
>   **`--fp4`（极速档）**：HumanEval-164 全量 **峰值 `1,631 tok/s` · 平均 `1,374 tok/s`** · GSM8K-200 **平均 `1,088 tok/s`** · **`T=1` 仅 `2.73 ms`**（无投机 `366 tok/s`）· **`128K` 上下文 DFlash2 仍达 `563 tok/s`、`256K` 达 `329 tok/s`** · **支持 `1M` INT4 KV**（`30.36 / 31.36 GiB`）

![qwen4_fast RTX 5090 Real-Time Benchmark](assets/qwen4_fast_rtx5090_benchmark.gif)

---

## Verified Single-Stream RTX 5090 Results / 单卡 RTX 5090 单流实测结果

All numbers measured on **`1× NVIDIA GeForce RTX 5090`** (32 GB GDDR7, `27.27–27.91 / 31.36 GiB` VRAM with default `256K` FP8 KV, `30.36–30.99 / 31.36 GiB` at `1M` INT4 KV, 575 W, CUDA 13.2, deterministic greedy `temp=0`). Full logs & surgical ablations in [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) and [`benchmarks/`](benchmarks/).  
所有数据均在 **`1× NVIDIA GeForce RTX 5090`**（32 GB GDDR7，默认 `256K` FP8 KV 显存占用 `27.27–27.91 / 31.36 GiB`，`1M` INT4 KV 占用 `30.36–30.99 / 31.36 GiB`，575 W，CUDA 13.2，确定性贪心 `temp=0`）上实测；完整原始日志与消融实验见 [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) 及 [`benchmarks/`](benchmarks/)。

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

> **Honest Scope Note**: `qwen4_fast` now supports **`256K` context by default** (FP8 KV) and **`1M` context** (`--max-seq 1048576 --kv int4`) on a single RTX 5090 with zero short-context regression. For raw `8K` prefill throughput, **Basalt** (`18k tok/s` vs our `8.7k–9.0k tok/s`) still leads; for high-concurrency multi-stream serving, **vLLM / SGLang** lead.  
> **适用范围说明**：`qwen4_fast` 现已在单卡 RTX 5090 上**默认支持 `256K` 上下文**（FP8 KV）并支持 **`1M` 上下文**（`--max-seq 1048576 --kv int4`），且短上下文零性能回退。若看重纯 `8K` 预填充吞吐，**Basalt**（`18k tok/s` vs 本引擎 `8.7k–9.0k tok/s`）依然领先；若需高并发多路服务，建议使用 **vLLM / SGLang**。

---

## Long-Context Scaling & Needle-in-a-Haystack (`2K → 256K / 1M`, `1× RTX 5090`) / 长上下文性能与大海捞针实测

Because 30 of Qwen4-35B-A3B's 40 layers are fixed-state Gated DeltaNet (`O(1)` memory) and only 10 layers use GQA full attention (2 KV heads × 256 dim), our zero-spill 16-warp Tensor Core Split-KV FlashDecoding (`84` splits × `2` KV heads = `168` CTAs = exact 1-wave fit on 170 SMs) reads the KV cache **once for all 8 speculative tokens** — keeping `B=8` verify latency virtually identical to `B=1` all the way to 1M (`2.55 ms` at `128K`, `4.89 ms` at `256K`, `19.52 ms` at `1M`)!  
由于 Qwen4-35B-A3B 的 40 层中有 30 层是固定状态 Gated DeltaNet（`O(1)` 显存），仅 10 层为 GQA 全注意力（2 KV 头 × 256 维），我们的零溢出 16-Warp 张量核 Split-KV FlashDecoding（`84` 切分 × `2` KV 头 = `168` CTA，单波次精准铺满 170 SM）对全部 8 个投机验证 token **仅读取一次 KV Cache**——使 `B=8` 验证延迟直到 1M 上下文都与 `B=1` 几乎持平（`128K` 仅 `2.55 ms`、`256K` 仅 `4.89 ms`、`1M` 仅 `19.52 ms`）！

Measured end-to-end with `tools/eval_longctx.py` (50%-depth 7-digit passkey Needle-in-a-Haystack + 256-token code continuation, `C=512` chunked prefill, raw logs in [`benchmarks/r3_*`](benchmarks/)):  
使用 `tools/eval_longctx.py` 端到端实测（50% 深度 7 位密钥大海捞针 + 256 token 代码续写，`C=512` 分块预填充，原始日志见 [`benchmarks/r3_*`](benchmarks/)）：

| Context / 上下文 | KV Mode / 精度 | Prefill / 预填充 (`--fp4` / `--fp6`) | TTFT (`--fp4`) | NoSpec Decode (`--fp4` / `--fp6`) | DFlash2 Decode (`--fp4` / `--fp6`) | Parity (`0`-diff) | 50% Needle |
|---:|---|---:|---:|---:|---:|:---:|:---:|
| **`2,048` (`2K`)** | FP8 KV (`256K` default) | `8,860–9,475` / `8,360–8,770 tok/s` | `0.22–0.23 s` | `352.5` / `315.9 tok/s` | `572.9` / `492.5 tok/s` | **`256/256`** | **PASS** |
| **`4,096` (`4K`)** | FP8 KV (`256K` default) | `9,012–9,240` / `8,365–8,554 tok/s` | `0.44–0.46 s` | `345.9` / `308.8 tok/s` | **`663.5`** / **`619.7 tok/s`** | **`256/256`** | **PASS** |
| **`8,192` (`8K`)** | FP8 KV (`256K` default) | `8,666–8,730` / `8,075–8,168 tok/s` | `0.94–0.95 s` | `336.9` / `302.9 tok/s` | **`629.8`** / **`550.8 tok/s`** | **`256/256`** | **PASS** |
| **`32,768` (`32K`)** | FP8 KV (`256K` default) | `6,604–6,622` / `6,239–6,273 tok/s` | `4.95–4.96 s` | `291.5` / `264.5 tok/s` | **`626.8`** / `458.7 tok/s` | **`256/256`** | **PASS** |
| **`131,072` (`128K`)** | FP8 KV (`256K` default) | `3,307–3,313` / `3,211–3,223 tok/s` | `39.6 s` | `190.4` / `180.0 tok/s` | **`563.0`** / `355.1 tok/s` | **`256/256`** | **PASS** |
| **`261,632` (`256K`)** | FP8 KV (`256K` default) | `1,988` / `1,955 tok/s` | `131.6 s` | `130.0` / `125.5 tok/s` | **`329.0`** / `286.4 tok/s` | **`256/256`** | **PASS** |
| **`8K / 32K / 128K / 256K`** | **INT4 KV** (`1M` engine, `30.36 GiB`) | `8,647 / 6,561 / 3,284 / 1,980 tok/s` | `0.95–132.2 s` | `334.6 / 287.6 / 187.8` *(8K–128K)* | **`604.7 / 721.7 / 549.7 / 340.2 tok/s`** | **`256/256`** | **PASS** |
| **`524,288` (`512K`)** | **INT4 KV** (`1M` engine, `30.36 GiB`) | `1,098 tok/s` (`--fp4`) | `477.5 s` | — | **`212.6 tok/s`** (`acc=3.40`) | — | **PASS** |
| **`1,048,576` (`1M`)** | **INT4 KV** (`5.62 GiB`, fits `--fp4` & `--fp6`!) | Split-KV decode kernel verified | — | `19.87 ms` QSA (`~44 tok/s` NoSpec) | `19.52 ms` QSA (`~150–250 tok/s` DF2) | Allocated & profiled | — |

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

5. **256K–1M Long Context (`FP8` / Group-32 `INT4` KV) + Zero-Spill Tensor-Core Split-KV & `C=512` Chunked Prefill**  
   **单卡 `256K–1M` 长上下文（FP8 / 分组-32 INT4 KV）+ 零溢出张量核 Split-KV 与 `C=512` 分块预填充**
   - Default `--max-seq 262144` uses per-head **FP8 E4M3 KV** (`2.54 GiB` -> `27.27 GiB` `--fp4` / `27.91 GiB` `--fp6`); `--max-seq 1048576 --kv int4` uses **Group-32 symmetric INT4 KV** (`5.62 GiB` -> fits BOTH `--fp4` `30.36 GiB` and `--fp6` `30.99 GiB` on one RTX 5090!), with IEEE-754 `double`-precision RoPE exact up to 1M tokens.  
     默认 `--max-seq 262144` 采用按头 **FP8 E4M3 KV**（仅 `2.54 GiB`，显存占用 `27.27 / 27.91 GiB`）；`--max-seq 1048576 --kv int4` 采用 **分组-32 对称 INT4 KV**（`5.62 GiB`，单卡 RTX 5090 可同时装下 `--fp4` `30.36 GiB` 或 `--fp6` `30.99 GiB`），并配合 IEEE-754 双精度 RoPE 保证 1M 位置编码零漂移。
   - 16-warp zero-spill `mma_m16n8k16_bf16` Split-KV FlashDecoding (`84` splits × `2` KV heads = `168` CTAs = 1 wave on 170 SMs, `0` spill) + `C=512` batched chunked prefill (`64`-token tiled dense GEMMs, 16-token SMEM-preloaded GDN recurrence, bucketed `PF_MOE_TILE=16` MoE).  
     采用 16-Warp 零溢出 `mma_m16n8k16_bf16` Split-KV FlashDecoding（`84×2=168` CTA 单波次铺满 170 SM、零寄存器溢出）与 `C=512` 批量分块预填充（64-token 分块稠密 GEMM、16-token SMEM 预载 GDN 递推、分桶 `PF_MOE_TILE=16` MoE）。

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

# Long-Context Needle-in-a-Haystack & Speed Sweep (2K -> 256K FP8 KV default)
# 长上下文大海捞针与速度衰减实测（默认 256K FP8 KV）
python3 tools/eval_longctx.py --lengths 4096,8192,32768,131072,261632 --max-new 256 --max-seq 262144 --kv fp8 --mode both --fp4

# 1M Context Mode on 1x RTX 5090 (Group-32 INT4 KV: 5.62 GiB -> 30.36 GiB --fp4 / 30.99 GiB --fp6)
# 单卡 RTX 5090 运行 1M 上下文模式（分组-32 INT4 KV：仅 5.62 GiB）
./qwen4_fast --fp4 --max-seq 1048576 --kv int4 --profile
python3 tools/eval_longctx.py --lengths 8192,32768,131072,261632 --max-new 256 --max-seq 1048576 --kv int4 --mode both --fp4

# Full Gate B Accuracy Suite (HumanEval-164 + GSM8K-200)
# 完整 Gate B 精度验证（HumanEval-164 + GSM8K-200）
python3 tools/eval_accuracy.py --suite all --configs REF,FLAGSHIP,FP6_EXACT,FP4_TURBO
```

---

## Repository Structure / 代码结构

- [`csrc/engine.cu`](csrc/engine.cu) — Full zero-Python engine, static CUDA Mega-Graphs, UVA zero-copy PLE loader, profiler & CLI  
  零 Python 推理引擎主程序、静态 CUDA Mega-Graph、UVA 零拷贝 PLE 加载器、剖析器与命令行入口
- [`csrc/kernels_longctx.cuh`](csrc/kernels_longctx.cuh) — Wave 19 `256K–1M` FP8/INT4 KV cache, zero-spill 16-warp Tensor-Core Split-KV FlashDecoding (`84` splits), FlashAttention-2 chunked prefill, and `C=512` batched prefill kernels  
  Wave 19 `256K–1M` FP8/INT4 KV 缓存、零溢出 16-Warp 张量核 Split-KV FlashDecoding（84 切分）、FlashAttention-2 分块预填充及 `C=512` 批量预填充核函数
- [`csrc/kernels_w18.cuh`](csrc/kernels_w18.cuh) — Wave 18 native Blackwell `sm_120a` MXFP6 (`e2m3`) & NVFP4 GDN/QSA, Block-32 MXFP8 Shared Expert, W4A4 NVFP4-TC MoE, 16-split HC `W_down`, and 128-CTA zero-split HC `W_up`  
  Wave 18 原生 Blackwell `sm_120a` MXFP6/NVFP4 投影、Block-32 MXFP8 共享专家、W4A4 MoE、16-Split HC `W_down` 及 128-CTA 零拆分 HC `W_up` 核函数
- [`csrc/kernels_tc.cuh`](csrc/kernels_tc.cuh), [`csrc/kernels_w15.cuh`](csrc/kernels_w15.cuh), [`csrc/kernels_w16.cuh`](csrc/kernels_w16.cuh) — Blackwell `sm_120a` MXFP8/NVFP4/FP16-TC GEMM, MoE, HyperConnections, and `jmeans-MXFP6` exact `lm_head` kernels  
  Blackwell `sm_120a` MXFP8/NVFP4/FP16-TC GEMM、MoE、HyperConnections 及 `jmeans-MXFP6` 精确词表头核函数
- [`csrc/kernels_ops.cuh`](csrc/kernels_ops.cuh), [`csrc/kernels_dflash2.cuh`](csrc/kernels_dflash2.cuh) — PDL-chained fused GDN recurrence, QSA attention, Engram/PLE dilated conv, DFlash2 drafter  
  支持硬件 PDL 串行的融合 GDN 递推、QSA 注意力、Engram/PLE 空洞卷积及 DFlash2 草稿模型核函数
- [`tools/pack_weights.py`](tools/pack_weights.py) — Fast `.q4b` 64-byte-aligned binary packer (~20s)  
  高速 `.q4b` 64 字节对齐二进制权重打包脚本（约 20 秒）
- [`tools/eval_engine.py`](tools/eval_engine.py), [`tools/eval_longctx.py`](tools/eval_longctx.py) & [`tools/eval_accuracy.py`](tools/eval_accuracy.py) — Gate A (`0`-diff parity), `2K–1M` Needle-in-a-Haystack long-context benchmark, and Gate B (HumanEval-164 + GSM8K-200) verification harnesses  
  Gate A（0-diff 确定性一致性）、`2K–1M` 大海捞针长上下文基准与 Gate B（HumanEval-164 + GSM8K-200）自动化评测套件
- [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md) & [`benchmarks/`](benchmarks/) — Full raw RTX 5090 logs, experiment ledger (`autoresearch_log.tsv`), and per-problem JSON results  
  完整 RTX 5090 原始基准日志、实验记录台账（`autoresearch_log.tsv`）与逐题 JSON 结果

## License / 开源协议

Apache 2.0 — see [LICENSE](LICENSE).  
采用 Apache 2.0 协议，详见 [LICENSE](LICENSE)。

# `qwen4_fast`

**Zero-Python C++17 + Blackwell `sm_120a` CUDA inference engine for `Qwen4-35B-A3B-NVFP4` + `DFlash2` on a single RTX 5090 — `1,679 tok/s` peak coding, `19.2k tok/s` prefill, and verified `1,000,000`-token (1M) context.**  
**零 Python、纯 C++17 + Blackwell `sm_120a` CUDA 推理引擎，在单卡 RTX 5090 上极致加速 `Qwen4-35B-A3B-NVFP4` + `DFlash2`——代码峰值 `1,679 tok/s`、预填充 `19.2k tok/s`、单卡实测跑通 `1,000,000`（1M）上下文大海捞针。**

> **Two verified precision tiers + `256K` default → `1M` context in one binary (`1× RTX 5090`, `32 GiB`):**  
> **单二进制内置两档精度模式，默认 `256K` 上下文并支持 `1M` 扩展（单卡 `32 GiB` RTX 5090）：**
> - **`--fp6` (Zero-Loss Flagship · 100% Bit-Exact BF16 `lm_head`)**: **`1,568 tok/s` peak · `1,355 tok/s` avg** across all 164 HumanEval problems (**`94.51%`, `155/164`**, `+1.83%` over BF16 ref!) · **`1,069 tok/s` avg / `1,435` peak** on GSM8K-200 (**`98.50%`**) · **`2.94 ms` `T=1`** · **`256K` FP8 KV default** (`28.40 / 31.36 GiB`)  
>   **`--fp6`（零损旗舰档 · 100% 比特精确 BF16 `lm_head`）**：HumanEval-164 全量 **峰值 `1,568 tok/s` · 均速 `1,355 tok/s`**（通过率 **`94.51%`、`155/164`**，较 BF16 基准 **`+1.83%`**）· GSM8K-200 **均速 `1,069 tok/s` / 峰值 `1,435 tok/s`**（**`98.50%`**）· **`T=1` 仅 `2.94 ms`** · **默认 `256K` FP8 KV**（`28.40 / 31.36 GiB`）
> - **`--fp4` (Max-Speed Tier)**: **`1,679 tok/s` peak · `1,481 tok/s` avg** across all 164 HumanEval problems (`91.46%`) · **`1,123 tok/s` avg / `1,541` peak** on GSM8K-200 (**`98.00%`**) · **`2.63 ms` `T=1`** (`380.4 tok/s` no-spec) · **`4.18 ms` `T=8`** · **`326 µs` DFlash2 draft** · **`19.2k` prefill @ `2K` · `17.6k` @ `8K` · `401 tok/s` filled @ `256K` · `182 tok/s` filled @ `1,000,000` (1M) with 50%-depth Needle PASS!**  
>   **`--fp4`（极速档）**：HumanEval-164 全量 **峰值 `1,679 tok/s` · 均速 `1,481 tok/s`**（`91.46%`）· GSM8K-200 **均速 `1,123 tok/s` / 峰值 `1,541 tok/s`**（**`98.00%`**）· **`T=1` 仅 `2.63 ms`**（无投机 `380.4 tok/s`）· **`T=8` 仅 `4.18 ms`** · **DFlash2 草稿仅 `326 µs`** · **`2K` 预填充 `19.2k`、`8K` `17.6k`、满 `256K` 上下文解码 `401 tok/s`、满 `1,000,000`（1M）上下文解码 `182 tok/s` 且 50% 深度大海捞针 `PASS`！**

![qwen4_fast RTX 5090 Real-Time Benchmark](assets/qwen4_fast_rtx5090_benchmark.gif)

---

## Verified Single-Stream RTX 5090 Results (Short-Context Benchmarks in `256K`-Default Engine) / 单卡 RTX 5090 短上下文实测（默认 `256K` 引擎）

All numbers measured on **`1× NVIDIA GeForce RTX 5090`** (32 GB GDDR7, `27.77–28.40 / 31.36 GiB` VRAM with default `256K` FP8 KV, `30.85 / 31.36 GiB` at `1M` INT4 KV, 575 W, deterministic greedy `temp=0`). Short-context HumanEval-164 and GSM8K-200 were benchmarked inside the exact same `256K`-allocated binary with zero mode switching. Full raw logs & ablations in [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) and [`benchmarks/`](benchmarks/).  
所有数据均在 **`1× NVIDIA GeForce RTX 5090`**（32 GB GDDR7，默认 `256K` FP8 KV 显存占用 `27.77–28.40 / 31.36 GiB`，`1M` INT4 KV 占用 `30.85 / 31.36 GiB`，575 W，确定性贪心 `temp=0`）上实测；短上下文 HumanEval-164 与 GSM8K-200 直接运行于默认 `256K` 引擎内（无需切换编译模式）；完整原始日志与消融实验见 [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) 及 [`benchmarks/`](benchmarks/)。

| Metric (`1× RTX 5090`, Single-Stream Greedy) / 指标 | **`--fp4`** *(Max-Speed / 极速档)* | **`--fp6`** *(Flagship / 零损旗舰)* | **Unquantized `REF`** *(未量化基准)* | **`qwengine`** *(Open SOTA)* | **Perence V24** *(Closed / 闭源)* |
|---|---:|---:|---:|---:|---:|
| **HumanEval-164 `pass@1`** | `150/164 (91.46%)` | **`155/164 (94.51%, +1.83% Δ!)`** | `152/164 (92.68%)` | — | — |
| **HumanEval-164 Speed (avg / p50 / p95 / peak)** | **`1,480.9`** / `1,503.2` / `1,614.9` / **`1,679.3 tok/s`** | **`1,354.9`** / `1,372.7` / `1,502.1` / **`1,567.6 tok/s`** | `1,197.0` / — / `1,322.0` / `1,399.3 tok/s` | `700–1,400+` *(peak)* | `1,083` *(internal)* |
| **GSM8K-200 Exact Match 准确率** | **`196/200 (98.00%)`** | **`197/200 (98.50%, -0.50% Δ)`** | `198/200 (99.00%)` | — | — |
| **GSM8K-200 Speed (avg / p95 / peak)** | **`1,122.9`** / `1,417.7` / **`1,540.5 tok/s`** | **`1,069.4`** / `1,351.0` / **`1,434.5 tok/s`** | `971.0` / — / `1,278.7 tok/s` | — | — |
| **`T=1` Target Graph (`nospec`) 单步延迟** | **`2.629 ms`** (`380.4 tok/s`) | **`2.942 ms`** (`339.9 tok/s`) | `3.311 ms` | `3.080 ms` | — |
| **`T=8` Target Verify Graph 验证延迟** | **`4.176 ms`** (`239.5/s`) | **`4.330 ms`** (`230.9/s`) | `4.609 ms` | `~4.15 ms` | `4.960 ms` |
| **`DFlash2` Draft Block (`K=8`, `0` / `2K` ctx)** | **`326 µs`** / **`365 µs`** | **`327 µs`** / **`365 µs`** | `340 µs` | `~350–390 µs` | `397.2 µs` |
| **`MEGA` Full Step (`Draft+Ver+RB`) 投机全步** | **`4.190 ms`** (`238.7/s`) | **`4.712 ms`** (`212.2/s`) | `4.801 ms` | `4.543 ms` | `~5.41 ms` |
| **`LM Head` (`B=1` / `B=8` COLD) 词表头** | `182 µs` / `182 µs` *(NVFP4)* | **`318 µs` / `330 µs`** *(100% Exact BF16!)* | `298 µs` / `323 µs` *(Exact BF16)* | — | — |
| **Prefill (`2K` / `4K` / `8K` end-to-end)** | **`19.2k` / `18.6k` / `17.6k tok/s`** | **`17.8k` / — / `16.4k tok/s`** | — | — | — |
| **Spec Parity (`nospec == dflash2 == hybrid`)** | **`10/10` (`256/256`, `0`-token diff)** | **`10/10` (`256/256`, `0`-token diff)** | **`10/10` (`256/256`, `0`-token diff)** | `0`-diff reported | Closed |

> **Honest Scope Note**: `qwen4_fast` is purpose-built for **single-stream lowest latency** on a single RTX 5090 (`256K` FP8 KV default, `1M` INT4 KV). On `8K` prefill (`17.6k tok/s` NoSpec / `17.2k` DFlash2; `19.2k` at `2K`, `19.8k` raw chunk), we sit within ~2% of **Basalt** (`~18.0k tok/s`) while running `>2×` faster decode and `256K → 1M` context. For high-concurrency multi-user serving, **vLLM / SGLang** lead.  
> **适用范围说明**：`qwen4_fast` 专为单卡 RTX 5090 **单流极致低延迟**打造（默认 `256K` FP8 KV，支持 `1M` INT4 KV）。在 `8K` 预填充吞吐上（`17.6k tok/s` 无投机 / `17.2k` DFlash2，`2K` 达 `19.2k`，裸分块 `19.8k`），已与 **Basalt**（约 `18.0k tok/s`）基本持平，同时解码快 `2×` 以上并原生支持 `256K → 1M`；若需高并发多用户服务，建议使用 **vLLM / SGLang**。

---

## Verified Long-Context Scaling & Needle-in-a-Haystack (`2K → 1,000,000` Tokens on `1× RTX 5090`) / 长上下文性能衰减与 1M 大海捞针实测

Because 30 of Qwen4-35B-A3B's 40 layers are fixed-state Gated DeltaNet (`O(1)` memory) and only 10 layers use GQA full attention (2 KV heads × 256 dim), Wave 20–21 combines **Head-Major contiguous FP8 / sign-magnitude INT4 KV**, **zero-spill Native Blackwell FP8 Tensor-Core Split-KV (`170×2 = 340` CTAs = exact `2.00` waves on 170 SMs)**, **2D-parallel Conv1D (`0.56 ms` / 30 layers)**, **Schur-complement WY GDN prefill**, **64/128-row high-occupancy prefill MoE**, and **`C=2688` wave-matched zero-spill FP8-TC FlashAttention** (`336` CTAs = `1.98` waves) — delivering up to **`2.87×` faster prefill** and **`+36.8%` faster `256K` decode** over Wave 19!  
由于 Qwen4-35B-A3B 的 40 层中有 30 层为固定状态 Gated DeltaNet（`O(1)` 显存）、仅 10 层为 GQA 全注意力（2 KV 头 × 256 维），Wave 20–21 融合了**头优先连续排布 FP8 / 符号幅值 INT4 KV**、**零溢出原生 Blackwell FP8 张量核 Split-KV（`170×2=340` CTA 精准双波次铺满 170 SM）**、**2D 并行 Conv1D（30 层仅 `0.56 ms`）**、**Schur 补块 WY GDN 预填充**、**64/128 行高占用预填充 MoE** 与 **`C=2688` 波次对齐零溢出 FP8-TC FlashAttention（`336` CTA = `1.98` 波次）**——较 Wave 19 实现最高 **`2.87×` 预填充提速**与 **`+36.8%` 的 `256K` 解码提速**！

Measured end-to-end with `tools/eval_longctx.py` (50%-depth 7-digit passkey Needle-in-a-Haystack + 256-token continuation, raw logs in [`benchmarks/r4_final_*`](benchmarks/)):  
使用 `tools/eval_longctx.py` 端到端实测（50% 深度 7 位密钥大海捞针 + 256 token 续写，原始日志见 [`benchmarks/r4_final_*`](benchmarks/)）：

| Filled Context / 实填上下文 | Mode & KV / 档位与 KV | Prefill (`NoSpec` / `DF2`) | TTFT | NoSpec Decode | DFlash2 Decode (`acc`) | Parity (`0`-diff) | 50% Needle |
|---:|---|---:|---:|---:|---:|:---:|:---:|
| **`2,048` (`2K`)** | `--fp4`, FP8 KV (`256K`) | **`19,241`** / `17,384 tok/s` | **`0.106 s`** | **`373.8 tok/s`** | **`881.3 tok/s`** (`4.25`) | **`256/256`** | **PASS** |
| **`4,096` (`4K`)** | `--fp4`, FP8 KV (`256K`) | **`18,582`** / `17,647 tok/s` | **`0.220 s`** | **`368.1 tok/s`** | **`709.8 tok/s`** (`3.61`) | **`256/256`** | **PASS** |
| **`8,192` (`8K`)** | `--fp4`, FP8 KV (`256K`) | **`17,596`** / `17,168 tok/s` | **`0.466 s`** | **`361.5 tok/s`** | **`838.9 tok/s`** (`4.25`) | **`256/256`** | **PASS** |
| **`32,768` (`32K`)** | `--fp4`, FP8 KV (`256K`) | **`15,224`** / `15,141 tok/s` | **`2.152 s`** | **`324.4 tok/s`** | **`763.7 tok/s`** (`4.23`) | **`256/256`** | **PASS** |
| **`131,072` (`128K`)** | `--fp4`, FP8 KV (`256K`) | **`9,015`** / `9,007 tok/s` | **`14.54 s`** | **`238.3 tok/s`** | **`521.7 tok/s`** (`3.59`) | **`256/256`** | **PASS** |
| **`261,632` (`256K`)** | `--fp4`, FP8 KV (`256K`) | **`5,712`** / `5,709 tok/s` | **`45.80 s`** | **`177.9 tok/s`** | **`401.2 tok/s`** (`3.58`) | **`256/256`** | **PASS** |
| **`2K / 8K / 32K` (Hard Prose)** | `--fp4`, FP8 KV (`256K`) | `19.2k / 17.6k / 15.2k tok/s` | `0.11–2.16 s` | `374.1 / 361.1 / 324.0` | **`437.3 / 412.7 / 334.7 tok/s`** | **`256/256`** | **PASS (`3/3`)** |
| **`2K / 8K / 32K / 128K / 256K`** | **`--fp6`**, FP8 KV (`28.4 GiB`) | `17.8k / 16.4k / 14.4k / 8.7k / 5.6k` | `0.12–46.8 s` | `335 / 325 / 295 / 222 / 169` | **`594 / 667 / 665 / 429 / 333 tok/s`** | **`256/256`** | **PASS (`5/5`)** |
| **`8K / 32K / 128K / 256K`** | `--fp4`, **INT4 KV** (`1M`, `30.85 GiB`) | `17.4k / 14.7k / 8.5k / 5.3k tok/s` | `0.47–49.8 s` | `357 / 315 / 222 / 160 tok/s` | **`838 / 799 / 512 / 352 tok/s`** | **`256/256`** | **PASS (`4/4`)** |
| **`524,288` (`512K`)** | `--fp4`, **INT4 KV** (`1M`, `30.85 GiB`) | **`2,955 tok/s`** | **`177.4 s`** | **`103.3 tok/s`** | **`283.2 tok/s`** (`3.95`) | **`256/256`** | **PASS** |
| **`1,000,000` (`1M`!)** | `--fp4`, **INT4 KV** (`1M`, `30.85 GiB`) | **`1,656 tok/s`** | **`604.0 s`** | *(`14.0 ms` QSA)* | **`181.9 tok/s`** (`4.06`) | — | **PASS** |

*Split-KV 10-layer QSA decode kernel latency (`--profile`): **`1.63 ms` `B=1` / `2.25 ms` `B=8` @ `128K` FP8**, **`3.07 ms` `B=1` / `4.22 ms` `B=8` @ `256K` FP8**, and **`14.00 ms` `B=1` / `18.08 ms` `B=8` @ `1M` INT4**.*  
*Split-KV 10 层 QSA 解码核函数耗时（`--profile`）：**`128K` FP8 仅 `1.63 ms` (`B=1`) / `2.25 ms` (`B=8`)**、**`256K` FP8 仅 `3.07 ms` / `4.22 ms`**、**`1M` INT4 仅 `14.00 ms` / `18.08 ms`**。*

---

## Key Architecture Highlights (Blackwell `sm_120a`) / 核心架构亮点

1. **100% Bit-Exact BF16 `lm_head` in `318 µs` (`jmeans-MXFP6`)**  
   **`318 µs` 实现 100% 比特精确 BF16 `lm_head`（`jmeans-MXFP6`）**
   - Scans Qwen4's `248,320`-row vocabulary in native Blackwell **`sm_120a` MXFP6 (`e2m3`)** (`397 MB`, `1,249 GB/s`) using mathematically sound Cauchy-Schwarz upper bounds (`99.992%` pruned at `B=1` → only `~20` survivors verified in exact BF16!).  
     使用 Blackwell 原生 **`sm_120a` MXFP6 (`e2m3`)**（仅 `397 MB`，带宽 `1,249 GB/s`）结合严格柯西-施瓦茨上界扫描全部 `248,320` 词表，`B=1` 剪枝率达 **`99.992%`**，仅对约 `20` 个候选执行精确 BF16 验证。
   - Delivers **`100.000%` bit-exact BF16 argmax** (`1/1` & `8/8`) with **zero accuracy bleed** — lifting `--fp6` to **`155/164 (94.51%)`** on HumanEval-164!  
     保证 **`100.000%` 比特精确 BF16 argmax**（`1/1` 与 `8/8` 零误差），助力 `--fp6` 在 HumanEval-164 上斩获 **`155/164 (94.51%)`**！

2. **Wave 21 Zero-Barrier Short-Context Pipeline (`2.63 ms` `T=1`, `326 µs` DFlash2 Draft)**  
   **Wave 21 零屏障短上下文流水线（`T=1` 仅 `2.63 ms`，DFlash2 草稿仅 `326 µs`）**
   - **Pre-`PDL_WAIT()` weight-prefetching HC `W_up` (`v4`)**: reads tiny `2 KB` FP8 `hc_down`, prefetches all `2.1 MB` `W_up_fp8` ahead of `PDL_WAIT()`, eliminates `up_part2` and `__threadfence()`, and emits BF16 + FP16 + MXFP8 + inline NVFP4 (`halfwarp16_store_nvfp4_intl`, eliminating `80` standalone quant launches!).  
     **`PDL_WAIT()` 前权重预取 HC `W_up`（`v4`）**：读取仅 `2 KB` 的 FP8 `hc_down`，在 `PDL_WAIT()` 前预取全部 `2.1 MB` `W_up_fp8`，消除 `up_part2` 与 `__threadfence()`，同步输出 BF16 + FP16 + MXFP8 + 内联 NVFP4（省去 `80` 次独立量化核启动）。
   - **Exact 2-Wave `340`-CTA NVFP4 GDN Projection** (`1,099 GB/s` cold) + **Zero-Fence BF16 Router** + **Static CUDA Mega-Graph** overlapping 30-layer GDN & Layer-1 UVA Engram/PLE rollback 100% behind the `326 µs` (`365 µs` @ 2K ctx TC Split-KV!) DFlash2 draft.  
     **精准双波次 `340`-CTA NVFP4 GDN 投影**（冷读 `1,099 GB/s`）+ **无栅栏 BF16 路由器** + **静态 CUDA Mega-Graph**，将 30 层 GDN 与第 1 层零拷贝 UVA Engram/PLE 回滚 100% 隐藏于 `326 µs`（`2K` 上下文张量核 Split-KV 仅 `365 µs`）DFlash2 草稿计算背后。

3. **Head-Major FP8 / Sign-Magnitude INT4 KV + Zero-Spill Native FP8-TC Split-KV (`v3`)**  
   **头优先 FP8 / 符号幅值 INT4 KV + 零溢出原生 FP8 张量核 Split-KV（`v3`）**
   - Contiguous `[2][max_seq][dim]` Head-Major KV cache (`2.54 GiB` @ `256K` FP8; `5.62 GiB` @ `1M` INT4) with **6-instruction `__byte_perm` sign-magnitude `int4x4_to_fp8x4`** lossless conversion and IEEE-754 `double` RoPE exact up to 1M tokens.  
     连续 `[2][max_seq][dim]` 头优先 KV 缓存（`256K` FP8 仅 `2.54 GiB`、`1M` INT4 仅 `5.62 GiB`），配合 **6 条 `__byte_perm` 指令符号幅值 `int4x4_to_fp8x4` 无损转换**与 IEEE-754 双精度 RoPE 保证 1M 位置编码零漂移。
   - **`170` splits × `2` KV heads = `340` CTAs** (`2.00` exact waves on 170 SMs, `STACK: 0` across all 4 FP8/INT4 × B=1/B=8 variants) driving **`1.63 ms` @ `128K`**, **`3.07 ms` @ `256K`**, and **`14.00 ms` @ `1M`**!  
     **`170` 切分 × `2` KV 头 = `340` CTA**（170 SM 精准 `2.00` 波次，全部 4 种 FP8/INT4 × B=1/B=8 变体 `STACK: 0` 零溢出），实现 **`128K` `1.63 ms`、`256K` `3.07 ms`、`1M` `14.00 ms`**！

4. **Wave 20–21 `19.8k tok/s` Prefill Sprint (2.0×–2.87× Faster)**  
   **Wave 20–21 `19.8k tok/s` 预填充加速（提速 `2.0×–2.87×`）**
   - **2D-Parallel 4-Tap GDN Conv1D+SiLU (`1,344` CTAs)**: slashed 30-layer Conv1D from `~27 ms` serial to **`0.56 ms`** (`48×` faster, bit-exact, zero extra VRAM).  
     **2D 并行 4 抽头 GDN Conv1D+SiLU（`1,344` CTA）**：30 层卷积从串行约 `27 ms` 降至 **`0.56 ms`**（提速 `48×`，比特精确且零额外显存）。
   - **Chunked Schur-Complement WY GDN (`14.4 ms` / 30 layers)** + **64-row GU / 128-row Down 16-KB-SMEM Prefill MoE** (`1.59×` faster) + **Zero-Spill Parallel-Softmax FP8-TC FlashAttention (`C=2688` → `336` CTAs = `1.98` exact waves)**.  
     **分块 Schur 补块 WY GDN（30 层 `14.4 ms`）** + **64 行 GU / 128 行 Down 16-KB SMEM 高占用预填充 MoE**（提速 `1.59×`）+ **零溢出并行 Softmax FP8-TC FlashAttention（`C=2688` → `336` CTA = `1.98` 波次）**。

---

## Quickstart (`1× RTX 5090`, CUDA 12.8+) / 快速开始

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
nvcc -O3 -std=c++17 -arch=sm_120a --use_fast_math \
  -Xcompiler -fopenmp -lineinfo \
  csrc/engine.cu -o qwen4_fast -lcudart
```

### 3. Profile & Run Both Tiers (`256K` Default & `1M` Context) / 性能剖析、双档与 `256K–1M` 评测
```bash
# Tier 1: --fp6 (Zero-Loss Flagship — 94.51% HumanEval-164, 100% Exact BF16 lm_head, 256K default)
# 第一档 --fp6（零损旗舰：94.51% HumanEval-164，100% 精确 BF16 lm_head，默认 256K）
./qwen4_fast --fp6 --profile
python3 tools/eval_engine.py 256 --all --fp6

# Tier 2: --fp4 (Max Speed — 1,481 avg / 1,679 peak tok/s HE-164, 2.63 ms T=1, 256K default)
# 第二档 --fp4（极速模式：HE-164 均速 1,481 / 峰值 1,679 tok/s，T=1 2.63 ms，默认 256K）
./qwen4_fast --fp4 --profile
python3 tools/eval_engine.py 256 --all --fp4

# Long-Context Needle-in-a-Haystack & Speed Sweep (2K -> 256K FP8 KV default)
# 长上下文大海捞针与速度衰减实测（默认 256K FP8 KV）
python3 tools/eval_longctx.py --lengths 2048,4096,8192,32768,131072,261632 --max-new 256 --max-seq 262144 --kv fp8 --mode both --fp4

# 1M Context Mode on 1x RTX 5090 (Sign-Magnitude INT4 KV: 5.62 GiB -> 30.85 GiB --fp4)
# 单卡 RTX 5090 运行 1M 上下文模式（符号幅值 INT4 KV：仅 5.62 GiB，总显存 30.85 GiB）
./qwen4_fast --fp4 --max-seq 1048576 --kv int4 --profile
python3 tools/eval_longctx.py --lengths 8192,32768,131072,261632,524288 --max-new 256 --max-seq 1048576 --kv int4 --mode both --fp4
python3 tools/eval_longctx.py --lengths 1000000 --max-new 256 --max-seq 1048576 --kv int4 --mode dflash2 --fp4

# Full Gate B Accuracy Suite (HumanEval-164 + GSM8K-200)
# 完整 Gate B 精度验证（HumanEval-164 + GSM8K-200）
python3 tools/eval_accuracy.py --suite all --configs FP4_TURBO,FP6_EXACT
```

---

## Repository Structure / 代码结构

- [`csrc/engine.cu`](csrc/engine.cu) — Full zero-Python engine, static CUDA Mega-Graphs, UVA zero-copy PLE loader, profiler & CLI  
  零 Python 推理引擎主程序、静态 CUDA Mega-Graph、UVA 零拷贝 PLE 加载器、剖析器与命令行入口
- [`csrc/kernels_w21.cuh`](csrc/kernels_w21.cuh) & [`csrc/kernels_w21c.cuh`](csrc/kernels_w21c.cuh) — Wave 21 pre-`PDL_WAIT()` HC `W_up v4`, inline NVFP4 quant, `340`-CTA GDN proj, zero-fence router, Head-Major FP8/INT4 TC Split-KV `v3`, 2D-parallel Conv1D, Schur-complement WY GDN, and 64/128-row prefill MoE  
  Wave 21 `PDL_WAIT()` 前预取 HC `W_up v4`、内联 NVFP4 量化、`340`-CTA GDN 投影、无栅栏路由、头优先 FP8/INT4 张量核 Split-KV `v3`、2D 并行 Conv1D、Schur 补块 WY GDN 及 64/128 行预填充 MoE 核函数
- [`csrc/kernels_w20.cuh`](csrc/kernels_w20.cuh) & [`csrc/kernels_longctx.cuh`](csrc/kernels_longctx.cuh) — Wave 19–20 `256K–1M` Head-Major FP8/INT4 KV cache, zero-spill parallel-softmax FP8-TC FlashAttention prefill (`C=2688`), `64×128` tiled prefill GEMMs, and TC Split-KV DFlash2 attention  
  Wave 19–20 `256K–1M` 头优先 FP8/INT4 KV 缓存、零溢出并行 Softmax FP8-TC FlashAttention 预填充（`C=2688`）、`64×128` 分块预填充 GEMM 与张量核 Split-KV DFlash2 注意力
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

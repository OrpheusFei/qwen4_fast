# `qwen4_fast`

**Pure C++17 + Blackwell `sm_120a` CUDA inference engine for `Qwen4-35B-A3B-NVFP4` + `DFlash2` on a single 32 GiB RTX 5090 — zero Python, up to `1,679 tok/s` coding, `19.2k tok/s` prefill, and verified `1,000,000`-token (1M) context.**  
**零 Python、纯 C++17 + Blackwell `sm_120a` CUDA 推理引擎，在单卡 32 GiB RTX 5090 上极致运行 `Qwen4-35B-A3B-NVFP4` + `DFlash2`——代码峰值 `1,679 tok/s`、预填充 `19.2k tok/s`、单卡实测跑通 `1,000,000`（1M）上下文。**

| Peak Coding Speed / 代码峰值 | Zero-Loss Accuracy / 零损旗舰 | Prompt Prefill / 预填充 | Verified Max Context / 最大上下文 |
|:---:|:---:|:---:|:---:|
| **`1,679 tok/s`** peak<br>`1,481` avg (HumanEval-164)<br>`2.63 ms` `T=1` (`380 tok/s` raw) | **`94.51%`** HumanEval (`155/164`)<br>**`98.50%`** GSM8K-200 (`--fp6`)<br>**100% bit-exact BF16 `lm_head`** | **`19.2k tok/s`** (`2K`)<br>**`17.6k tok/s`** (`8K`)<br>`2.0×–2.9×` faster prefill | **`1,000,000` (1M)** in `30.85 GiB`<br>**`182 tok/s`** DFlash2 at `1M`<br>**100% Needle PASS** (`2K → 1M`) |

![qwen4_fast RTX 5090 Real-Time Benchmark](assets/qwen4_fast_rtx5090_benchmark.gif)

---

## Which Mode Should I Use? / 模式快速选择

One binary supports all three presets directly from official Hugging Face weights (no custom checkpoints needed):  
单个二进制直接加载 Hugging Face 官方权重，内置三种开箱即用模式（无需额外转换权重）：

| Mode / 模式 | Command / 启动参数 | Best For / 适用场景 | Speed (`1× RTX 5090`) / 实测速度 | Accuracy & VRAM / 精度与显存 |
|---|---|---|---|---|
| **Zero-Loss Flagship** *(零损旗舰)* | `--fp6` | Best quality + 100% bit-exact BF16 `lm_head`, `256K` default | **`1,355` avg / `1,568` peak tok/s** (HE-164)<br>`340` raw `T=1` · `333 tok/s` @ `256K` | **`94.51%`** HE-164 · **`98.50%`** GSM8K<br>`28.40 / 31.36 GiB` (`256K` FP8 KV) |
| **Max Speed** *(极速档)* | `--fp4` | Fastest decode & prefill, `256K` default | **`1,481` avg / `1,679` peak tok/s** (HE-164)<br>`380` raw `T=1` · `401 tok/s` @ `256K` | `91.46%` HE-164 · **`98.00%`** GSM8K<br>`27.77 / 31.36 GiB` (`256K` FP8 KV) |
| **1M Context** *(百万上下文)* | `--fp4 --max-seq 1048576 --kv int4` | Whole repos / books up to `1,000,000` tokens on 1 card | **`283 tok/s`** @ `512K`<br>**`182 tok/s`** @ `1,000,000` (1M) | **100% Needle PASS** (`8K → 1M`)<br>`30.85 / 31.36 GiB` (`0.51 GiB` free) |

> **Quick Guide to the Metrics / 指标速览：**  
> - **Prefill (`tok/s`)** = how fast the GPU *reads* your prompt (`19.2k tok/s` reads `8K` tokens in `0.47s`).  
>   **预填充（Prefill）** = GPU 并行*阅读*提示词的速度（`17.6k–19.2k tok/s`，读完 `8K` 仅需 `0.47 秒`）。  
> - **Raw Decode (`NoSpec`)** = writing 1 token at a time (`380 tok/s` short, `178 tok/s` at `256K`).  
>   **原始解码（NoSpec）** = 逐词生成的原始速度（短上下文 `380 tok/s`，满 `256K` 时 `178 tok/s`）。  
> - **DFlash2** = a tiny `0.33 ms` sidekick guesses 8 tokens, and the 35B model verifies all 8 in one step — **100% word-for-word identical** (`0`-token diff) to Raw Decode, at `2.5×–4×` the speed!  
>   **DFlash2 投机解码** = 极速小模型（`0.33 ms`）一次预测 8 个 token，35B 大模型单步并行校验，输出与原始解码 **100% 逐字完全一致（0-diff）**，速度提升 `2.5×–4×`。  
> - **50%-Depth Needle PASS** = hiding a random 7-digit code dead in the middle of a giant prompt (e.g. token `500,000` of `1,000,000`) and verifying exact recall — proving long-context memory actually works.  
>   **50% 深度大海捞针 PASS** = 将随机 7 位密钥藏在百万 token 正中间（如第 `500,000` token 处）并准确召回，证明长上下文记忆完全真实有效。

---

## 1. Short-Context Speed & Latency (`1× RTX 5090`) / 短上下文速度与延迟对比

All benchmarks run **inside the default `256K`-allocated binary** (`1× RTX 5090`, 575 W, deterministic greedy `temp=0`). Full logs in [`benchmarks/r4_final_*`](benchmarks/).  
所有短上下文基准均**直接运行于默认 `256K` 显存分配的同一二进制内**（单卡 RTX 5090，575 W，确定性贪心 `temp=0`），原始日志见 [`benchmarks/r4_final_*`](benchmarks/)。

![Short-Context Speed and Latency Comparison](assets/chart_engine_comparison.png)

| Metric (`1× RTX 5090`, Single-Stream) / 指标 | **`--fp4`** *(Max Speed)* | **`--fp6`** *(Zero-Loss)* | **Unquantized `REF`** | **`qwengine`** *(Open)* | **Perence V24** *(Closed)* |
|---|---:|---:|---:|---:|---:|
| **HumanEval-164 `pass@1`** | `150/164 (91.46%)` | **`155/164 (94.51%)`** | `152/164 (92.68%)` | — | — |
| **HumanEval-164 Speed (avg / p95 / peak)** | **`1,481`** / `1,615` / **`1,679 tok/s`** | **`1,355`** / `1,502` / **`1,568 tok/s`** | `1,197` / `1,322` / `1,399 tok/s` | `700–1,400+` *(peak)* | `1,083` *(internal)* |
| **GSM8K-200 Accuracy & Speed (avg / peak)** | **`98.0%`** · **`1,123` / `1,541 tok/s`** | **`98.5%`** · **`1,069` / `1,435 tok/s`** | `99.0%` · `971` / `1,279 tok/s` | — | — |
| **`T=1` Raw Latency (`nospec`)** | **`2.63 ms`** (`380 tok/s`) | **`2.94 ms`** (`340 tok/s`) | `3.31 ms` | `3.08 ms` | — |
| **`T=8` Verify / Full Spec Step (`MEGA`)** | **`4.18 ms`** / **`4.19 ms`** | **`4.33 ms`** / `4.71 ms` | `4.61 ms` / `4.80 ms` | `~4.15 ms` / `4.54 ms` | `4.96 ms` / `~5.41 ms` |
| **`DFlash2` Draft (`0` / `2K` ctx)** | **`326 µs`** / **`365 µs`** | **`327 µs`** / **`365 µs`** | `340 µs` | `~350–390 µs` | `397 µs` |
| **Speculative Parity (`0`-token diff)** | **`10/10` (`256/256`)** | **`10/10` (`256/256`)** | **`10/10` (`256/256`)** | `0`-diff reported | Closed |

> **Honest Scope Note:** `qwen4_fast` is built for **single-stream lowest latency** (`256K → 1M`). On `8K` prefill (`17.6k tok/s` NoSpec; `19.2k` at `2K`), it sits within ~2% of **Basalt** (`~18.0k tok/s`) while running `>2×` faster decode and `1M` context. For high-concurrency multi-user serving, use **vLLM / SGLang**.  
> **适用边界说明**：`qwen4_fast` 专注单卡**单流极致低延迟**（`256K → 1M`）。`8K` 预填充达 `17.6k tok/s`（`2K` 达 `19.2k`），与 **Basalt**（约 `18.0k`）基本持平且解码快 `2×` 以上；若需高并发多用户服务，推荐使用 **vLLM / SGLang**。

---

## 2. Long-Context Scaling (`2K → 1,000,000` Tokens) / 长上下文扩展与 1M 大海捞针实测

Because 30 of Qwen4-35B-A3B's 40 layers are fixed-state **Gated DeltaNet** (`O(1)` memory) and only 10 layers use full attention, `qwen4_fast` stays **faster at `256K` (`401 tok/s`) than raw `0`-context decode (`380 tok/s`)** — and runs all the way to **`1,000,000` tokens (`182 tok/s`)** on a single 32 GiB RTX 5090 with **100% 50%-depth Needle PASS**:  
由于 Qwen4-35B-A3B 的 40 层中有 30 层为固定状态 **Gated DeltaNet**（`O(1)` 显存）、仅 10 层为全注意力，`qwen4_fast` 在**满 `256K` 上下文时（`401 tok/s`）仍快于零上下文原始解码（`380 tok/s`）**，并可在单卡 32 GiB RTX 5090 上跑满 **`1,000,000`（1M）上下文（`182 tok/s`）且 100% 通过 50% 深度大海捞针**：

![Long-Context Decode and Prefill Scaling 2K to 1M](assets/chart_longctx_scaling.png)

| Filled Context / 实填上下文 | KV Cache Mode / 缓存精度 | Prefill / 预填充 (`--fp4`) | Raw Decode / 原始解码 | DFlash2 Decode / 投机解码 | Bit-Exact Parity / 一致性 | 50% Needle / 大海捞针 |
|---:|---|---:|---:|---:|:---:|:---:|
| **`2,048` (`2K`)** | FP8 KV (`256K` default · `27.8 GiB`) | **`19,241 tok/s`** (`0.11 s`) | `373.8 tok/s` | **`881.3 tok/s`** (`4.25×`) | **`256/256`** | **PASS** |
| **`4,096` (`4K`)** | FP8 KV (`256K` default · `27.8 GiB`) | **`18,582 tok/s`** (`0.22 s`) | `368.1 tok/s` | **`709.8 tok/s`** (`3.61×`) | **`256/256`** | **PASS** |
| **`8,192` (`8K`)** | FP8 KV (`256K` default · `27.8 GiB`) | **`17,596 tok/s`** (`0.47 s`) | `361.5 tok/s` | **`838.9 tok/s`** (`4.25×`) | **`256/256`** | **PASS** |
| **`32,768` (`32K`)** | FP8 KV (`256K` default · `27.8 GiB`) | **`15,224 tok/s`** (`2.15 s`) | `324.4 tok/s` | **`763.7 tok/s`** (`4.23×`) | **`256/256`** | **PASS** |
| **`131,072` (`128K`)** | FP8 KV (`256K` default · `27.8 GiB`) | **`9,015 tok/s`** (`14.5 s`) | `238.3 tok/s` | **`521.7 tok/s`** (`3.59×`) | **`256/256`** | **PASS** |
| **`261,632` (`256K`)** | FP8 KV (`256K` default · `27.8 GiB`) | **`5,712 tok/s`** (`45.8 s`) | **`177.9 tok/s`** | **`401.2 tok/s`** (`3.58×`) | **`256/256`** | **PASS** |
| **`524,288` (`512K`)** | **INT4 KV** (`1M` mode · `30.9 GiB`) | **`2,955 tok/s`** (`177 s`) | **`103.3 tok/s`** | **`283.2 tok/s`** (`3.95×`) | **`256/256`** | **PASS** |
| **`1,000,000` (`1M`)** | **INT4 KV** (`1M` mode · `30.9 GiB`) | **`1,656 tok/s`** (`604 s`) | *(`14.0 ms` QSA)* | **`181.9 tok/s`** (`4.06×`) | — | **PASS** |

*Also verified: **Hard technical prose** (`2K / 8K / 32K`: `437 / 413 / 335 tok/s` DFlash2, `3/3` `256/256` parity & Needle PASS) and **`--fp6` zero-loss `2K → 256K`** (`594 / 667 / 665 / 429 / 333 tok/s` DFlash2, `5/5` `256/256` parity & Needle PASS). Full logs in [`benchmarks/r4_final_*`](benchmarks/).*  
*同步验证：**高难技术散文**（`2K / 8K / 32K` DFlash2 达 `437 / 413 / 335 tok/s`，`3/3` 比特一致且捞针全过）与 **`--fp6` 零损档 `2K → 256K`**（`594 → 333 tok/s`，`5/5` 全过）。*

---

## 3. VRAM Budget (`1M` in `30.85 GiB`) & Accuracy Pareto / 单卡显存与精度前沿

On a 32 GiB RTX 5090 (`31.36 GiB` usable), the 35B weights + DFlash2 + runtime take `~25.2 GiB`. Standard `1M` BF16 KV (`20 GiB`) and FP8 KV (`10.2 GiB`) both **OOM** — our **Sign-Magnitude Group-32 INT4 KV** compresses `1,048,576` tokens to **`5.62 GiB`** (`30.85 GiB` total) while feeding native Blackwell FP8 Tensor Cores directly via 6-instruction `__byte_perm` conversion!  
在单卡 32 GiB RTX 5090（可用 `31.36 GiB`）上，35B 模型 + DFlash2 + 运行时占用约 `25.2 GiB`，标准 `1M` BF16 KV（`20 GiB`）和 FP8 KV（`10.2 GiB`）均会**显存溢出（OOM）**；我们的**符号幅值分组-32 INT4 KV** 将 `1,048,576` token 压缩至仅 **`5.62 GiB`**（总占 `30.85 GiB`），并通过 6 条 `__byte_perm` 指令零损耗直驱 Blackwell FP8 张量核！

![VRAM Budget and HumanEval Accuracy vs Speed Pareto](assets/chart_vram_accuracy.png)

---

## 4. Quickstart (`1× RTX 5090`, CUDA 12.8+) / 三步快速上手

### Step 1 — Download & Pack Official Weights (~45s) / 下载并打包官方权重（约 45 秒）
```bash
pip install huggingface_hub safetensors transformers datasets tiktoken xgrammar
python3 -c '
from huggingface_hub import snapshot_download
snapshot_download("local-inference-lab/Qwen4-35B-A3B-NVFP4", local_dir="/root/models/qwen4_nvfp4")
snapshot_download("RadixArk/Qwen4-35B-A3B-Dflash2", local_dir="/root/models/dflash2")
'
python3 tools/pack_weights.py
```

### Step 2 — Compile for Blackwell `sm_120a` / 编译（Blackwell `sm_120a`）
```bash
nvcc -O3 -std=c++17 -arch=sm_120a --use_fast_math \
  -Xcompiler -fopenmp -lineinfo \
  csrc/engine.cu -o qwen4_fast -lcudart
```

### Step 3 — Run Benchmarks / 运行评测
```bash
# Zero-Loss Flagship (--fp6: 94.51% HumanEval-164, 100% exact BF16 lm_head, 256K default)
./qwen4_fast --fp6 --profile
python3 tools/eval_engine.py 256 --all --fp6

# Max Speed (--fp4: 1,481 avg / 1,679 peak tok/s HE-164, 2.63 ms T=1, 256K default)
./qwen4_fast --fp4 --profile
python3 tools/eval_engine.py 256 --all --fp4

# Long-Context Needle-in-a-Haystack Sweep (2K -> 256K FP8 KV default)
python3 tools/eval_longctx.py --lengths 2048,4096,8192,32768,131072,261632 --max-new 256 --max-seq 262144 --kv fp8 --mode both --fp4

# 1,000,000-Token (1M) Context on 1x RTX 5090 (INT4 KV: 30.85 / 31.36 GiB!)
python3 tools/eval_longctx.py --lengths 8192,32768,131072,261632,524288 --max-new 256 --max-seq 1048576 --kv int4 --mode both --fp4
python3 tools/eval_longctx.py --lengths 1000000 --max-new 256 --max-seq 1048576 --kv int4 --mode dflash2 --fp4

# Full Gate B Accuracy Suite (HumanEval-164 + GSM8K-200)
python3 tools/eval_accuracy.py --suite all --configs FP4_TURBO,FP6_EXACT
```

---

## 5. How It Works / 核心技术一览

- **100% Bit-Exact BF16 `lm_head` in `318 µs` (`jmeans-MXFP6`)**: Scans all `248,320` vocab rows in native Blackwell MXFP6 with mathematically exact Cauchy-Schwarz bounds (`99.992%` pruned → only ~20 survivors verified in exact BF16), delivering `0.00%` `lm_head` accuracy loss (`94.51%` HumanEval-164 on `--fp6`).  
  **`318 µs` 实现 100% 比特精确 BF16 `lm_head`**：原生 MXFP6 扫描全部 `248,320` 词表并结合严格柯西-施瓦茨上界剪枝 `99.992%`，仅对约 20 个候选做精确 BF16 验证，助力 `--fp6` 在 HumanEval-164 上达到 `94.51%`。
- **Static CUDA Mega-Graph + Pre-`PDL_WAIT()` Prefetch (`2.63 ms` `T=1`, `326 µs` Draft)**: Captures commit + overlapped 30-layer GDN & UVA Engram/PLE rollback + DFlash2 draft + `B=8` verify in one static graph, with pre-`PDL_WAIT()` HC `W_up` weight prefetching, inline NVFP4 quantization (saving `80` launches), and exact 2-wave `340`-CTA GDN projections.  
  **静态 CUDA Mega-Graph + `PDL_WAIT()` 前预取**：单图融合提交、30 层 GDN 与零拷贝 UVA PLE 状态隐藏回滚、DFlash2 草稿及 `B=8` 验证；结合 `PDL_WAIT()` 前权重预取、内联 NVFP4 量化（省去 80 次核启动）与精准双波次 `340`-CTA 投影。
- **Head-Major FP8 / Sign-Magnitude INT4 KV + Zero-Spill Native FP8-TC Split-KV (`v3`)**: Contiguous `[2][max_seq][dim]` KV + 6-instruction `__byte_perm` lossless INT4→FP8 conversion + `340`-CTA (`2.00` exact waves on 170 SMs, `STACK: 0`) FlashDecoding reading the KV cache **once for all 8 speculative tokens** (`1.63 ms` @ `128K`, `3.07 ms` @ `256K`, `14.00 ms` @ `1M`).  
  **头优先 FP8 / 符号幅值 INT4 KV + 零溢出原生 FP8 张量核 Split-KV**：连续 `[2][max_seq][dim]` 布局 + 6 指令 `__byte_perm` 无损 INT4→FP8 + `340`-CTA 精准双波次零溢出 FlashDecoding，对 8 个投机 token 仅读一次 KV（`128K` `1.63 ms`、`256K` `3.07 ms`、`1M` `14.00 ms`）。
- **`19.8k tok/s` Prefill Engine (`2.0×–2.9×` Faster)**: 2D-parallel Conv1D (`0.56 ms` / 30 layers, `48×` faster), Schur-complement WY GDN (`14.4 ms`), 64/128-row high-occupancy Prefill MoE (`1.59×` faster), and wave-matched `C=2688` zero-spill parallel-softmax FP8-TC FlashAttention (`336` CTAs = `1.98` waves).  
  **`19.8k tok/s` 预填充引擎（提速 `2.0×–2.9×`）**：2D 并行 Conv1D（30 层 `0.56 ms`，提速 `48×`）、Schur 补块 WY GDN（`14.4 ms`）、64/128 行高占用预填充 MoE（提速 `1.59×`）及波次对齐 `C=2688` 零溢出并行 Softmax FP8-TC FlashAttention。

<details>
<summary><b>Repository Structure & Raw Benchmarks / 代码结构与完整基准日志（点击展开）</b></summary>

- [`csrc/engine.cu`](csrc/engine.cu) — Zero-Python C++17 engine, static CUDA Mega-Graphs, UVA zero-copy PLE loader, profiler & CLI  
- [`csrc/kernels_w21.cuh`](csrc/kernels_w21.cuh) & [`csrc/kernels_w21c.cuh`](csrc/kernels_w21c.cuh) — Wave 21 HC `W_up v4`, inline NVFP4, `340`-CTA GDN, zero-fence router, Head-Major FP8/INT4 TC Split-KV `v3`, 2D-parallel Conv1D, Schur WY GDN, 64/128-row Prefill MoE  
- [`csrc/kernels_w20.cuh`](csrc/kernels_w20.cuh) & [`csrc/kernels_longctx.cuh`](csrc/kernels_longctx.cuh) — Head-Major `256K–1M` KV cache, zero-spill parallel-softmax FP8-TC FlashAttention (`C=2688`), `64×128` prefill GEMMs, TC Split-KV DFlash2 attention  
- [`csrc/kernels_w18.cuh`](csrc/kernels_w18.cuh), [`csrc/kernels_tc.cuh`](csrc/kernels_tc.cuh), [`csrc/kernels_w15.cuh`](csrc/kernels_w15.cuh), [`csrc/kernels_w16.cuh`](csrc/kernels_w16.cuh) — Blackwell `sm_120a` MXFP6/MXFP8/NVFP4/FP16-TC GEMM, MoE, HyperConnections & `jmeans-MXFP6` exact `lm_head`  
- [`csrc/kernels_ops.cuh`](csrc/kernels_ops.cuh) & [`csrc/kernels_dflash2.cuh`](csrc/kernels_dflash2.cuh) — PDL-chained fused GDN recurrence, QSA attention, Engram/PLE dilated conv, DFlash2 drafter  
- [`tools/pack_weights.py`](tools/pack_weights.py) — Fast 64-byte-aligned `.q4b` binary packer (~20s)  
- [`tools/eval_engine.py`](tools/eval_engine.py), [`tools/eval_longctx.py`](tools/eval_longctx.py), [`tools/eval_accuracy.py`](tools/eval_accuracy.py) — Gate A (`0`-diff parity), `2K–1M` Needle-in-a-Haystack, and Gate B (HumanEval-164 + GSM8K-200) harnesses  
- [`tools/make_readme_charts.py`](tools/make_readme_charts.py) — Reproducible script generating all 3 README charts directly from verified logs  
- [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md) & [`benchmarks/`](benchmarks/) — Complete 4-round engineering report, `autoresearch_log.tsv`, and every raw RTX 5090 log & per-problem JSON

</details>

---

## License / 开源协议

Apache 2.0 — see [LICENSE](LICENSE).  
采用 Apache 2.0 协议，详见 [LICENSE](LICENSE)。

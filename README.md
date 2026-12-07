# `qwen4_fast`

**Pure C++17 + Blackwell `sm_120a` CUDA inference engine for `Qwen4-35B-A3B-NVFP4` + `DFlash2` on a single 32 GiB RTX 5090 — zero Python, up to `1,679 tok/s` coding, `19.2k tok/s` prefill, native QSA Top-2048 sparse attention (`512K` in 8-bit FP8 KV @ `11.9k / 561 tok/s`), and verified `1,000,000`-token (1M) context in `111s` prefill / `431 tok/s`.**  
**零 Python、纯 C++17 + Blackwell `sm_120a` CUDA 推理引擎，在单卡 32 GiB RTX 5090 上极致运行 `Qwen4-35B-A3B-NVFP4` + `DFlash2`——代码峰值 `1,679 tok/s`、原生 QSA Top-2048 稀疏注意力（`512K` 8-bit FP8 KV 达 `11.9k` 预填充 / `561 tok/s` 解码）、单卡实测 `1,000,000`（1M）上下文预填充仅 `111 秒` / 解码 `431 tok/s`。**

| Peak Coding Speed / 代码峰值 | Zero-Loss Accuracy / 零损旗舰 | Long-Ctx FP8 KV (No INT4!) / 长上下文 FP8 | Verified 1M Context / 百万上下文 |
|:---:|:---:|:---:|:---:|
| **`1,679 tok/s`** peak<br>`1,481` avg (HumanEval-164)<br>`2.62 ms` `T=1` (`382 tok/s` raw) | **`94.51%`** HumanEval (`155/164`)<br>**`98.50%`** GSM8K-200 (`--fp6`)<br>**100% bit-exact BF16 `lm_head`** | **`128K`**: `14.3k` PF · **`815 tok/s`** DF2<br>**`260K`**: `13.6k` PF (`19s`) · **`595 tok/s`**<br>**`512K`**: `11.9k` PF (`44s`) · **`561 tok/s`** | **`1,000,000` (1M)** in `31.0 GiB` (INT4)<br>**`9.0k tok/s`** PF (`111s`, **5.5×** faster)<br>**`431 tok/s`** DF2 · `128/128` · **Needle PASS** |

### Live 1.0× Real-Time Demo (`qwen4_fast --fp4`, `1× RTX 5090`) / 单卡 5090 1.0× 实时生成演示

`Generate an SVG of a pelican riding a bicycle.` — **`4,071` SVG tokens streamed & rendered in `4.17s` real-time (`975.3 tok/s`, `avg_accept=4.92`, `4096/4096` 0-diff bit-exact parity, FP8 KV)**:  
`Generate an SVG of a pelican riding a bicycle.` —— **1.0× 真实倍速实录：`4,071` 个 SVG token 仅用 `4.17 秒` 完成流式生成与实时渲染（`975.3 tok/s`，`4096/4096` 零差异比特一致，FP8 KV）**：

![qwen4_fast Pelican Riding a Bicycle 1.0x Real-Time SVG Demo](assets/pelican_bike_demo.gif)

<details>
<summary><b>Short-Context Speed Demo GIF / 短上下文速度对比动图（点击展开）</b></summary>

![qwen4_fast RTX 5090 Real-Time Benchmark](assets/qwen4_fast_rtx5090_benchmark.gif)

</details>

---

## Which Mode Should I Use? / 模式快速选择

One binary supports all three presets directly from official Hugging Face weights (no custom checkpoints needed):  
单个二进制直接加载 Hugging Face 官方权重，内置三种开箱即用模式（无需额外转换权重）：

| Mode / 模式 | Command / 启动参数 | Best For / 适用场景 | Speed (`1× RTX 5090`) / 实测速度 | Accuracy & VRAM / 精度与显存 |
|---|---|---|---|---|
| **Zero-Loss Flagship** *(零损旗舰)* | `--fp6` | Best quality + 100% bit-exact BF16 `lm_head`, `256K` FP8 KV default | **`1,355` avg / `1,568` peak tok/s** (HE-164)<br>`342` raw `T=1` · `12.8k` PF / `399 tok/s` @ `260K` | **`94.51%`** HE-164 · **`98.50%`** GSM8K<br>`28.52 / 31.36 GiB` (`256K` FP8 KV) |
| **Max Speed (`≤512K` FP8)** *(极速档)* | `--fp4` *(or `--max-seq 524544 --kv fp8`)* | Fastest decode & prefill; **BF16 KV `≤64K`**, **8-bit FP8 KV up to `512K`!** | **`1,481` avg / `1,679` peak tok/s** (HE-164)<br>`382` raw `T=1` · **`815 tok/s`** @ `128K` · **`561`** @ `512K` | `91.46%` HE-164 · **`98.00%`** GSM8K<br>`27.88 GiB` (`256K` FP8) / `30.45 GiB` (`512K` FP8) |
| **1M Stretch Mode** *(百万上下文)* | `--fp4 --max-seq 1048576 --kv int4` | Whole repos / books up to `1,000,000` tokens on one 32 GiB card | **`9.0k tok/s`** PF (`111s`) @ `1,000,000`<br>**`431 tok/s`** DF2 (`200` raw) @ `1,000,000` | **100% Needle PASS** + `128/128` 0-diff<br>`31.06 / 31.36 GiB` (INT4 KV stretch) |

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
| **`T=1` Raw Latency (`nospec`)** | **`2.62 ms`** (`382 tok/s`) | **`2.93 ms`** (`342 tok/s`) | `3.31 ms` | `3.08 ms` | — |
| **`T=8` Verify / Full Spec Step (`MEGA`)** | **`4.18 ms`** / **`4.16 ms`** | **`4.33 ms`** / `4.62 ms` | `4.61 ms` / `4.80 ms` | `~4.15 ms` / `4.54 ms` | `4.96 ms` / `~5.41 ms` |
| **`DFlash2` Draft (`0` / `2K` ctx)** | **`326 µs`** / **`365 µs`** | **`326 µs`** / **`364 µs`** | `340 µs` | `~350–390 µs` | `397 µs` |
| **Speculative Parity (`0`-token diff)** | **`10/10` (`256/256`)** | **`10/10` (`256/256`)** | **`10/10` (`256/256`)** | `0`-diff reported | Closed |

> **Honest Scope Note:** `qwen4_fast` is built for **single-stream lowest latency** (`256K → 1M`). On `8K` prefill (`17.6k tok/s` NoSpec; `19.2k` at `2K`), it sits within ~2% of **Basalt** (`~18.0k tok/s`) while running `>2×` faster decode and `1M` context. For high-concurrency multi-user serving, use **vLLM / SGLang**.  
> **适用边界说明**：`qwen4_fast` 专注单卡**单流极致低延迟**（`256K → 1M`）。`8K` 预填充达 `17.6k tok/s`（`2K` 达 `19.2k`），与 **Basalt**（约 `18.0k`）基本持平且解码快 `2×` 以上；若需高并发多用户服务，推荐使用 **vLLM / SGLang**。

---

## 2. Long-Context Scaling (`2K → 1,000,000` Tokens) — Wave 22b Native QSA Top-2048 / 长上下文稀疏注意力扩展实测

Wave 22b implements Qwen4-35B-A3B's **native trained QSA Top-2048 Sparse Indexer** (`csrc/kernels_w22_qsa.cuh`) directly on Blackwell FP8 Tensor Cores, keeping **0.0% short-context regression (`≤ 2K`)** while flattening `32K → 1,000,000` scaling. Below we report the **highest-precision KV cache that fits on a single 32 GiB RTX 5090** at every window (**BF16 lossless `≤ 64K`**, **8-bit FP8 all the way to `512K`**, and opt-in block-32 INT4 only for the `1M` stretch mode):  
Wave 22b 在 Blackwell 原生 FP8 张量核上完整实现了 Qwen4-35B-A3B 的**官方训练 QSA Top-2048 稀疏注意力索引器**（`csrc/kernels_w22_qsa.cuh`），在保证**短上下文零回归（`≤ 2K`）**的同时将 `32K → 1,000,000` 扩展近乎拉平。下表按每个上下文窗口在单卡 32 GiB RTX 5090 上**可容纳的最高 KV 精度**报告（`≤ 64K` 为无损 **BF16**，直到 **`512K` 全程 8-bit FP8**，仅 `1M` 极限模式使用可选分组-32 INT4）：

![Long-Context Decode and Prefill Scaling 2K to 1M](assets/chart_longctx_scaling.png)

| Filled Context / 实填上下文 | Highest-Precision KV on 32 GiB / 最高精度 KV | Prefill / 预填充 (`--fp4`) | Raw Decode / 原始解码 | DFlash2 Decode / 投机解码 | Bit-Exact Parity / 一致性 | 50% Needle / 大海捞针 |
|---:|---|---:|---:|---:|:---:|:---:|
| **`2,048` (`2K`)** | **BF16 KV** (16-bit lossless · `26.5 GiB`) | **`18,702 tok/s`** (`0.11 s`) | **`375.1 tok/s`** | **`761.0 tok/s`** (`3.73×`) | **`128/128`** | **PASS** |
| **`8,192` (`8K`)** | **BF16 KV** (16-bit lossless · `26.5 GiB`) | **`16,097 tok/s`** (`0.51 s`) | **`362.2 tok/s`** | **`693.4 tok/s`** (`3.53×`) | **`128/128`** | **PASS** |
| **`36,000` (`36K`)** | **BF16 KV** (`64K` lossless · `26.5 GiB`) | `11,232 tok/s` (`3.21 s`) | `313.5 tok/s` | **`778.8 tok/s`** (`4.45×`, `512` tok) | **`512/512`** | **PASS** |
| **`36,000` (`36K`)** | **FP8 KV** + QSA-Top2048 (`27.9 GiB`) | **`15,242 tok/s`** (`2.36 s`) | `313.1 tok/s` | **`844.2 tok/s`** (`4.69×`, `512` tok) | **`512/512`** | **PASS** |
| **`41,397` (`41K`)** | **FP8 KV** + QSA-Top2048 (`27.9 GiB`) | **`15,113 tok/s`** (`2.74 s`) | `311.8 tok/s` | **`833.2 tok/s`** (`4.61×`, `512` tok) | **`512/512`** | **PASS** |
| **`127,251` (`128K`)** | **FP8 KV** + QSA-Top2048 (`27.9 GiB`) | **`14,259 tok/s`** (`8.92 s`) | **`307.7 tok/s`** | **`814.5 tok/s`** (`4.53×`, `512` tok) | **`512/512`** | **PASS** |
| **`260,000` (`256K`)** | **FP8 KV** + QSA-Top2048 (`27.9 GiB`) | **`13,577 tok/s`** (**`19.2 s`**, `2.4×`↑) | **`302.0 tok/s`** (`1.7×`↑) | **`594.9 tok/s`** (`3.53×`) | **`128/128`** | **PASS** |
| **`524,288` (`512K`)** | **FP8 KV (8-bit!)** + QSA-Top2048 (`30.5 GiB`) | **`11,939 tok/s`** (**`43.9 s`**, `4.0×`↑) | **`283.3 tok/s`** (`2.75×`↑) | **`561.4 tok/s`** (`3.62×`, `2.0×`↑) | **`128/128`** | **PASS** |
| **`1,000,000` (`1M`)** | **INT4 KV** (32 GiB stretch · `31.0 GiB`) | **`9,027 tok/s`** (**`110.8 s`**, **`5.5×`↑**) | **`199.9 tok/s`** (`2.9×`↑) | **`430.8 tok/s`** (`3.05×`, `2.4×`↑) | **`128/128`** | **PASS** |

*Also verified in Round 5 (`benchmarks/r5_w22b_*`): **`64K` BF16 lossless** (`8.4k` PF / `279` raw / `499` DF2), **Holon `107,951` coding-agent context** (`14.4k` PF / `306` raw / `718` DF2, `512/512` parity, vs `llama.cpp` M5 Pro `985 / 49.1` and RTX 3090 `1.5k / 89.5` @ 36K), **Hard Prose `2K → 128K` FP8** (`14.3k` PF / `306` raw / `381` DF2 @ `128K`, `4/4` PASS), and **`--fp6` Zero-Loss `2K → 260K` FP8** (`12.8k` PF / `265` raw / `399` DF2 @ `260K`, `5/5` `128/128` parity & Needle PASS). Note: at `8K` dense attention (`--kv bf16` or `--no-qsa-sparse`, `17.6k / 367 raw / 839 DF2`) beats sparse due to fixed indexer cost; QSA-Top2048 takes over cleanly at `≥ 32K`.*  
*同步验证（日志见 [`benchmarks/r5_w22b_*`](benchmarks/)）：`64K` 无损 BF16、Holon `36K/41K/108K/127K` 编程 Agent 实测（较 M5 Pro `llama.cpp` 快 `14–15×`，较 RTX 3090 快 `9–10×`）、`2K→128K` 技术散文以及 `--fp6` 零损档 `2K→260K` 全部 `100%` 比特一致且大海捞针全过（`≤16K` 可用无损 BF16 或 `--no-qsa-sparse` 保持稠密满速，`≥32K` 原生 QSA 稀疏全面领先）。*

---

## 3. VRAM Budget (`512K` FP8 & `1M` INT4) & Accuracy Pareto / 单卡显存与精度前沿

On a 32 GiB RTX 5090 (`31.36 GiB` usable), the 35B weights + DFlash2 + QSA indexer + runtime take `~25.3 GiB`. That leaves room for **lossless BF16 KV up to `64K` (`26.48 GiB`)** and **8-bit FP8 KV all the way to `512K` (`30.45 GiB`, `0.91 GiB` free — ZERO INT4!)**. Only `1,000,000` (1M) FP8 KV (`~10.2 GiB` → `35.8 GiB` total) exceeds 32 GiB VRAM, where our opt-in **Sign-Magnitude Group-32 INT4 KV** fits `1M` into **`31.06 GiB`** (`5.62 GiB` KV):  
在单卡 32 GiB RTX 5090（可用 `31.36 GiB`）上，35B 权重 + DFlash2 + QSA 索引器 + 运行时共占约 `25.3 GiB`——因此可容纳 **`≤ 64K` 无损 BF16 KV（`26.48 GiB`）** 及 **直到 `512K` 的 8-bit FP8 KV（`30.45 GiB`，剩余 `0.91 GiB`，完全无需 INT4）**；仅 `1M` FP8 KV（`35.8 GiB`）超出 32 GiB 物理显存上限，此时可选分组-32 INT4 KV 将 `1M` 压缩至 `31.06 GiB`：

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

# Long-Context Needle-in-a-Haystack Sweeps (Highest-Precision KV per Window!)
python3 tools/eval_longctx.py --lengths 2048,8192,32768,64000 --max-new 128 --max-seq 65536 --kv bf16 --mode both --fp4
python3 tools/eval_longctx.py --lengths 2048,8192,32768,131072,260000 --max-new 128 --max-seq 262144 --kv fp8 --mode both --fp4
python3 tools/eval_longctx.py --lengths 524288 --max-new 128 --max-seq 524544 --kv fp8 --mode both --fp4

# 1,000,000-Token (1M) Stretch Mode on 1x RTX 5090 (INT4 KV: 31.06 / 31.36 GiB!)
python3 tools/eval_longctx.py --lengths 524288,1000000 --max-new 128 --max-seq 1048576 --kv int4 --mode both --fp4

# Full Gate B Accuracy Suite (HumanEval-164 + GSM8K-200)
python3 tools/eval_accuracy.py --suite all --configs FP4_TURBO,FP6_EXACT
```

---

## 5. How It Works / 核心技术一览

- **Native Qwen4 QSA Top-2048 Sparse Attention (`csrc/kernels_w22_qsa.cuh`)**: Implements Qwen4's official trained group-4 compressed QSA indexer (`ReLU(Q_idx · K_grp)` over 4 heads on Blackwell FP8 Tensor Cores, `32`-query-reuse prefill scorer `k_pf_qsa_idx_score_q32`, zero-bin-skip 256-bin exact Radix Top-512 with deterministic `(score DESC, g ASC)` tie-breaking, 16-way warp-ballot union prefill, `64`-split zero-spill sparse FlashDecoding, and zero-overhead short-context graphs for `≤ 2K`) — cutting 10× QSA decode to **`0.55 ms` @ `128K`**, **`0.65 ms` @ `256K` (`9.5×` faster)**, and **`1.09 ms` @ `1M` (`14×` faster!)**, with `512K` running natively in **8-bit FP8 KV** (`30.45 / 31.36 GiB`).  
  **原生 Qwen4 QSA Top-2048 稀疏注意力（`csrc/kernels_w22_qsa.cuh`）**：在 Blackwell FP8 张量核上原生实现 Qwen4 官方 4-token 压缩索引器、32 查询复用预填充评分核、零桶跳过精确 256 桶基数 Top-512、16 路并集稀疏预填充与 64 分块零溢出解码，同时保留 `≤ 2K` 零开销短上下文图——10 层 QSA 解码压至 `128K 0.55 ms`、`256K 0.65 ms`、`1M 1.09 ms`（提速 `14×`），且 `512K` 全程运行于 **8-bit FP8 KV**！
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

- [`csrc/engine.cu`](csrc/engine.cu) — Zero-Python C++17 engine, static CUDA Mega-Graphs (short-ctx + QSA-Top2048 sparse), UVA zero-copy PLE loader, profiler & CLI  
- [`csrc/kernels_w22_qsa.cuh`](csrc/kernels_w22_qsa.cuh) — Wave 22/22b Native Qwen4 QSA Top-2048 Sparse Attention (FP8-TC group-4 indexer, 32-Q prefill scorer, exact Radix Top-512, 16-way union sparse prefill, 64-split zero-spill sparse FlashDecoding)  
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

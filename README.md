# `qwen4_fast`

**Zero-Python C++17 + Blackwell `sm_120a` CUDA inference engine for `Qwen4-35B-A3B-NVFP4` + `DFlash2` on a single 32 GiB RTX 5090 — up to `1,679 tok/s` coding, `19.2k tok/s` prefill, native QSA Top-2048 sparse attention (`512K` in 8-bit FP8 KV), and `1,000,000`-token context.**  
**零 Python、纯 C++17 + Blackwell `sm_120a` CUDA 推理引擎，在单卡 32 GiB RTX 5090 上运行 `Qwen4-35B-A3B-NVFP4` + `DFlash2`——代码峰值 `1,679 tok/s`、预填充 `19.2k tok/s`、原生 QSA Top-2048 稀疏注意力（`512K` 全程 8-bit FP8 KV），单卡实测跑通 `1,000,000`（1M）上下文。**

| Coding Speed / 代码速度 | Zero-Loss Accuracy / 零损精度 | Long Context (`8-bit FP8 KV`) / 长上下文 FP8 | 1M Context (`32 GiB` Stretch) / 百万上下文 |
|:---:|:---:|:---:|:---:|
| **`1,679 tok/s`** peak<br>`1,481` avg (HumanEval-164)<br>`2.62 ms` `T=1` (`382 tok/s` raw) | **`94.51%`** HumanEval (`155/164`)<br>**`98.50%`** GSM8K-200 (`--fp6`)<br>**100% bit-exact BF16 `lm_head`** | **`128K`**: `14.3k` PF · **`815 tok/s`** DF2<br>**`260K`**: `13.6k` PF (`19s`) · **`595 tok/s`**<br>**`512K`**: `11.9k` PF (`44s`) · **`561 tok/s`** | **`1,000,000` (1M)** in `31.0 GiB` (INT4)<br>**`9.0k tok/s`** PF (`111s`)<br>**`431 tok/s`** DF2 · **100% Needle PASS** |

### Live 1.0× Real-Time Demo (`1× RTX 5090`, `--fp6 --kv bf16` + Thinking) / 单卡 RTX 5090 1.0× 实时思考与绘图演示

Prompt: `"Generate a detailed, colorful SVG of a pelican riding a bicycle along a sunny beach boardwalk."` — `qwen4_fast --fp6 --kv bf16` (**exact BF16 `lm_head` + lossless BF16 KV**, `27.11 / 31.36 GiB` VRAM) plans the full scene in `<think>` (`3,212` tokens in `4.2s`) and live-renders the SVG (`6,167` tokens in `8.0s`) — **`9,379` tokens total in `12.22s` real-time** (**`767.5 tok/s`**, `avg_accept = 3.97`):  
提示词 `"Generate a detailed, colorful SVG of a pelican riding a bicycle along a sunny beach boardwalk."` —— `qwen4_fast --fp6 --kv bf16`（**精确 BF16 `lm_head` + 无损 BF16 KV**，`27.11 / 31.36 GiB` 显存）**1.0× 真实倍速**：先在 `<think>` 中规划全场景几何（`3,212` tokens，`4.2 秒`），随即流式绘制并实时渲染完整 SVG（`6,167` tokens，`8.0 秒`），总计 **`9,379` tokens 仅用 `12.22 秒`**（**`767.5 tok/s`**）：

![qwen4_fast --fp6 --kv bf16 Thinking-ON Beach Pelican 1.0x Real-Time SVG Demo](assets/pelican_bike_fp6_think_demo.gif)

<details>
<summary><b>7-Bird SVG Gallery (Thinking ON vs OFF · `--fp6` vs `--fp4` on `1× RTX 5090`) & Non-Thinking 4.9s GIF / 七只小鸟骑车 SVG 实测画廊（点击展开）</b></summary>

**Thinking ON (`--fp6 --kv bf16`, exact BF16 `lm_head` + lossless BF16 KV):**

| Beach Pelican (`768 tok/s` · `12.2s`) | Helmet Pelican (`738 tok/s` · `11.2s`) | Scarf Blue Bird (`806 tok/s` · `5.0s`) |
|:---:|:---:|:---:|
| ![fp6 think beach pelican](assets/bird_fp6_think_beach.png) | ![fp6 think pelican](assets/bird_fp6_think_pelican.png) | ![fp6 think blue bird](assets/bird_fp6_think_blue.png) |

**Thinking OFF (`--fp6` vs `--fp4`, `4096/4096` 0-diff parity):**

| `--fp6` Pelican (`833 tok/s` · `4.9s`) | `--fp4` Pelican (`975 tok/s`) | `--fp6` Green Bird (`873 tok/s`) | `--fp4` Singing Blue Bird (`976 tok/s`) |
|:---:|:---:|:---:|:---:|
| ![fp6 pelican](assets/bird_fp6_pelican.png) | ![fp4 pelican](assets/bird_fp4_pelican.png) | ![fp6 green bird](assets/bird_fp6_green.png) | ![fp4 blue bird](assets/bird_fp4_blue.png) |

![qwen4_fast --fp6 Non-Thinking Pelican 4.9s Demo](assets/pelican_bike_fp6_demo.gif)

![qwen4_fast RTX 5090 Real-Time Benchmark](assets/qwen4_fast_rtx5090_benchmark.gif)

</details>

---

## Presets at a Glance / 三种开箱即用模式

One standalone binary runs directly from official Hugging Face weights — pick your precision/context trade-off with a single flag:  
单个二进制直接加载 Hugging Face 官方权重，通过启动参数一键切换精度与上下文档位：

| Preset / 模式 | Flag / 启动参数 | KV Precision / 缓存精度 | Measured Speed (`1× RTX 5090`) / 实测速度 | Quality & VRAM / 精度与显存 |
|---|---|---|---|---|
| **Zero-Loss Flagship** *(零损旗舰)* | `--fp6` | **BF16** `≤64K` · **FP8** `≤256K` | **`1,355` avg / `1,568` peak tok/s** (HE-164)<br>`342` raw `T=1` · `12.8k` PF / `399 tok/s` @ `260K` | **`94.51%`** HE-164 · **`98.50%`** GSM8K<br>`28.52 / 31.36 GiB` (`256K` FP8 KV) |
| **Max Speed** *(极速档)* | `--fp4` *(add `--max-seq 524544 --kv fp8` for `512K`)* | **BF16** `≤64K` · **FP8** `≤512K` | **`1,481` avg / `1,679` peak tok/s** (HE-164)<br>`382` raw `T=1` · **`815`** @ `128K` · **`561`** @ `512K` | `91.46%` HE-164 · **`98.00%`** GSM8K<br>`27.88 GiB` (`256K`) · `30.45 GiB` (`512K`) |
| **1M Context** *(百万上下文)* | `--fp4 --max-seq 1048576 --kv int4` | **INT4** (block-32 stretch) | **`9.0k tok/s`** PF (`111s`) @ `1,000,000`<br>**`431 tok/s`** DF2 (`200` raw) @ `1,000,000` | **100% Needle PASS** + `128/128` 0-diff<br>`31.06 / 31.36 GiB` (`0.30 GiB` free) |

> **Plain-English Glossary / 指标速览：**  
> - **Prefill (`tok/s`)** = how fast the GPU reads your prompt (`14.3k tok/s` reads `128K` tokens in `8.9s`).  
>   **预填充（Prefill）** = GPU 并行读取提示词的速度（`14.3k tok/s`，读完 `128K` 仅需 `8.9 秒`）。  
> - **Raw Decode (`NoSpec`)** = generating 1 token per step (`382 tok/s` short, `302 tok/s` at `260K`, `283 tok/s` at `512K`).  
>   **原始解码（NoSpec）** = 逐词生成速度（短上下文 `382 tok/s`，`260K` 达 `302 tok/s`，`512K` 达 `283 tok/s`）。  
> - **DFlash2** = a `0.33 ms` drafter proposes 8 tokens and the 35B target verifies all 8 in one pass — **100% token-for-token identical** (`0`-token diff) to Raw Decode at `2×–4×` the speed.  
>   **DFlash2 投机解码** = `0.33 ms` 轻量草稿模型一次预测 8 个 token，35B 主模型单步并行校验，输出与原始解码 **100% 逐词一致（0-diff）**，提速 `2×–4×`。  
> - **50%-Depth Needle PASS** = hiding a random 7-digit passkey at the exact midpoint of the prompt (up to token `500,000` of `1,000,000`) and verifying exact recall.  
>   **50% 深度大海捞针 PASS** = 将随机 7 位密钥藏在提示词正中间（最高达 `1,000,000` token 中的第 `500,000` 位置）并验证精确召回。

---

## 1. Short-Context Speed & Accuracy (`1× RTX 5090`) / 短上下文速度与精度

All short-context benchmarks run **inside the default `256K`-allocated binary** (`1× RTX 5090`, 575 W, deterministic greedy `temp=0`). Full logs in [`benchmarks/`](benchmarks/).  
所有短上下文评测均**直接运行于默认 `256K` 显存分配的同一二进制内**（单卡 RTX 5090，575 W，确定性贪心 `temp=0`），原始日志见 [`benchmarks/`](benchmarks/)。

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

> **Scope Note:** `qwen4_fast` is designed for **single-stream lowest latency** (`0 → 1M` tokens on one GPU). For high-concurrency multi-user serving, use **vLLM** or **SGLang**.  
> **适用范围**：`qwen4_fast` 专注单卡**单流极致低延迟**（`0 → 1M` 上下文）；若需高并发多用户服务，推荐使用 **vLLM** 或 **SGLang**。

---

## 2. Long-Context Scaling (`2K → 1,000,000` Tokens) / 长上下文实测（最高精度 KV）

`qwen4_fast` runs Qwen4-35B-A3B's **native trained QSA Top-2048 Sparse Indexer** directly on Blackwell FP8 Tensor Cores, keeping **0.0% short-context overhead (`≤ 2K`)** while flattening `32K → 1M` scaling. The table below reports the **highest-precision KV cache that fits on a single 32 GiB RTX 5090** at every context window (**lossless BF16 up to `64K`**, **8-bit FP8 all the way to `512K`**, and opt-in block-32 INT4 only for `1M`):  
`qwen4_fast` 在 Blackwell 原生 FP8 张量核上实现了 Qwen4-35B-A3B 官方训练的 **QSA Top-2048 稀疏注意力索引器**，在 `≤ 2K` 零开销的前提下将 `32K → 1M` 扩展近乎拉平。下表按每个上下文窗口在单卡 32 GiB RTX 5090 上**可容纳的最高 KV 精度**实测（`≤ 64K` 无损 **BF16**，直到 **`512K` 全程 8-bit FP8**，仅 `1M` 使用可选分组-32 INT4）：

![Long-Context Decode and Prefill Scaling 2K to 1M](assets/chart_longctx_scaling.png)

| Filled Context / 上下文 | Highest KV Precision on `32 GiB` / 最高 KV 精度 | Prefill / 预填充 (`--fp4`) | Raw Decode / 原始解码 | DFlash2 Decode / 投机解码 | Parity / 一致性 | 50% Needle / 大海捞针 |
|---:|---|---:|---:|---:|:---:|:---:|
| **`2,048` (`2K`)** | **BF16 KV** (16-bit lossless · `26.5 GiB`) | **`18,702 tok/s`** (`0.11 s`) | **`375.1 tok/s`** | **`761.0 tok/s`** (`3.73×`) | **`128/128`** | **PASS** |
| **`8,192` (`8K`)** | **BF16 KV** (16-bit lossless · `26.5 GiB`) | **`16,097 tok/s`** (`0.51 s`) | **`362.2 tok/s`** | **`693.4 tok/s`** (`3.53×`) | **`128/128`** | **PASS** |
| **`36,000` (`36K`)** | **BF16 KV** (16-bit lossless · `26.5 GiB`) | `11,232 tok/s` (`3.21 s`) | `313.5 tok/s` | **`778.8 tok/s`** (`4.45×`, `512` tok) | **`512/512`** | **PASS** |
| **`36,000` (`36K`)** | **FP8 KV** + QSA-Top2048 (`27.9 GiB`) | **`15,242 tok/s`** (`2.36 s`) | `313.1 tok/s` | **`844.2 tok/s`** (`4.69×`, `512` tok) | **`512/512`** | **PASS** |
| **`41,397` (`41K`)** | **FP8 KV** + QSA-Top2048 (`27.9 GiB`) | **`15,113 tok/s`** (`2.74 s`) | `311.8 tok/s` | **`833.2 tok/s`** (`4.61×`, `512` tok) | **`512/512`** | **PASS** |
| **`107,951` (`108K`)** | **FP8 KV** + QSA-Top2048 (`27.9 GiB`) | **`14,369 tok/s`** (`7.51 s`) | `306.4 tok/s` | **`718.3 tok/s`** (`3.99×`, `512` tok) | **`512/512`** | **PASS** |
| **`127,251` (`128K`)** | **FP8 KV** + QSA-Top2048 (`27.9 GiB`) | **`14,259 tok/s`** (`8.92 s`) | **`307.7 tok/s`** | **`814.5 tok/s`** (`4.53×`, `512` tok) | **`512/512`** | **PASS** |
| **`260,000` (`256K`)** | **FP8 KV** + QSA-Top2048 (`27.9 GiB`) | **`13,577 tok/s`** (`19.2 s`) | **`302.0 tok/s`** | **`594.9 tok/s`** (`3.53×`) | **`128/128`** | **PASS** |
| **`524,288` (`512K`)** | **FP8 KV (8-bit!)** + QSA-Top2048 (`30.5 GiB`) | **`11,939 tok/s`** (`43.9 s`) | **`283.3 tok/s`** | **`561.4 tok/s`** (`3.62×`) | **`128/128`** | **PASS** |
| **`1,000,000` (`1M`)** | **INT4 KV** (32 GiB stretch · `31.0 GiB`) | **`9,027 tok/s`** (`110.8 s`) | **`199.9 tok/s`** | **`430.8 tok/s`** (`3.05×`) | **`128/128`** | **PASS** |

*Notes: (1) At `≤ 16K`, dense attention (`--kv bf16` or `--no-qsa-sparse`, up to `17.6k` PF / `367` raw / `839` DF2 at `8K`) beats sparse due to fixed indexer cost; QSA-Top2048 wins decisively from `32K → 1M`. (2) Also verified: `64K` BF16 lossless (`8.4k` PF / `279` raw / `499` DF2), hard prose `2K → 128K` FP8 (`4/4` PASS), and `--fp6` zero-loss `2K → 260K` FP8 (`12.8k` PF / `265` raw / `399` DF2 @ `260K`, `5/5` PASS). Full logs in [`benchmarks/r5_w22b_*`](benchmarks/).*  
*说明：（1）`≤ 16K` 时稠密注意力（`--kv bf16` 或 `--no-qsa-sparse`，`8K` 可达 `17.6k / 367 raw / 839 DF2`）更快，`32K → 1M` 起原生 QSA-Top2048 全面领先；（2）同步验证 `64K` 无损 BF16、`2K → 128K` 硬核技术散文与 `--fp6` 零损档 `2K → 260K` 全部 `100%` 比特一致且大海捞针全过，日志见 [`benchmarks/r5_w22b_*`](benchmarks/)。*

---

## 3. VRAM Budget (`32 GiB`) & Accuracy Frontier / 单卡显存分配与精度前沿

30 of Qwen4-35B-A3B's 40 layers are fixed-state **Gated DeltaNet** (kept in full **FP32** at every context length) and only 10 layers use KV-cached attention (`2` KV heads each). On a 32 GiB RTX 5090 (`31.36 GiB` usable), that leaves enough VRAM for **lossless BF16 KV up to `64K` (`26.48 GiB`)** and **8-bit FP8 KV up to `512K` (`30.45 GiB`, `0.91 GiB` free — zero INT4)**. Only `1,000,000` (1M) FP8 KV (`~10.2 GiB` → `35.8 GiB` total) exceeds 32 GiB VRAM, where our opt-in block-32 INT4 KV fits `1M` into `31.06 GiB`:  
Qwen4-35B-A3B 的 40 层中有 30 层为固定状态 **Gated DeltaNet**（任意上下文长度下均保持全精度 **FP32**），仅 10 层需要 KV 缓存（每层 2 个 KV 头）。因此在单卡 32 GiB RTX 5090（可用 `31.36 GiB`）上，可直接容纳 **`≤ 64K` 无损 BF16 KV（`26.48 GiB`）** 与 **直到 `512K` 的 8-bit FP8 KV（`30.45 GiB`，剩余 `0.91 GiB`，无需 INT4）**；仅 `1M` FP8 KV（`35.8 GiB`）超出 32 GiB 物理显存，此时可选分组-32 INT4 KV 将 `1M` 压进 `31.06 GiB`：

![VRAM Budget and HumanEval Accuracy vs Speed Pareto](assets/chart_vram_accuracy.png)

---

## 4. Quickstart (`1× RTX 5090`, CUDA 12.8+) / 三步上手

### 1. Download & Pack Official Weights (~1 min) / 下载并打包官方权重
```bash
pip install huggingface_hub safetensors transformers datasets tiktoken xgrammar
python3 -c '
from huggingface_hub import snapshot_download
snapshot_download("local-inference-lab/Qwen4-35B-A3B-NVFP4", local_dir="/root/models/qwen4_nvfp4")
snapshot_download("RadixArk/Qwen4-35B-A3B-Dflash2", local_dir="/root/models/dflash2")
'
python3 tools/pack_weights.py
```

### 2. Compile for Blackwell `sm_120a` / 编译
```bash
nvcc -O3 -std=c++17 -arch=sm_120a --use_fast_math \
  -Xcompiler -fopenmp -lineinfo \
  csrc/engine.cu -o qwen4_fast -lcudart
```

### 3. Run / 运行评测
```bash
# Zero-Loss Flagship (--fp6: 94.51% HE-164, 100% exact BF16 lm_head, 256K FP8 KV)
./qwen4_fast --fp6 --profile
python3 tools/eval_engine.py 256 --all --fp6

# Max Speed (--fp4: 1,481 avg / 1,679 peak tok/s HE-164, 2.62 ms T=1, 256K FP8 KV)
./qwen4_fast --fp4 --profile
python3 tools/eval_engine.py 256 --all --fp4

# Long-Context Sweeps (Highest-Precision KV per Window)
python3 tools/eval_longctx.py --lengths 2048,8192,32768,64000 --max-new 128 --max-seq 65536 --kv bf16 --mode both --fp4
python3 tools/eval_longctx.py --lengths 36000,41397,107951,127251 --max-new 512 --max-seq 262144 --kv fp8 --mode both --fp4
python3 tools/eval_longctx.py --lengths 524288 --max-new 128 --max-seq 524544 --kv fp8 --mode both --fp4
python3 tools/eval_longctx.py --lengths 524288,1000000 --max-new 128 --max-seq 1048576 --kv int4 --mode both --fp4

# Full Accuracy Suite (HumanEval-164 + GSM8K-200)
python3 tools/eval_accuracy.py --suite all --configs FP4_TURBO,FP6_EXACT
```

---

## 5. Under the Hood / 核心工程设计

- **Native QSA Top-2048 Sparse Attention (`csrc/kernels_w22_qsa.cuh`)**: Exact Blackwell FP8 Tensor-Core implementation of Qwen4's group-4 compressed QSA indexer — 32-query-reuse prefill scorer (`4×` less K-cache traffic), zero-bin-skip 256-bin deterministic Radix Top-512, 16-way warp-ballot union sparse prefill, and 64-split zero-spill FlashDecoding (`10×` QSA decode in `0.55 ms` @ `128K`, `0.65 ms` @ `256K`, `1.09 ms` @ `1M`) paired with zero-overhead short-context graphs for `≤ 2K`.  
  **原生 QSA Top-2048 稀疏注意力**：在 Blackwell FP8 张量核上精确实现 Qwen4 官方 4-token 压缩索引器、32 查询复用预填充评分核、零桶跳过 256 桶精确基数 Top-512、16 路并集稀疏预填充与 64 分块零溢出解码（10 层 QSA 解码 `128K 0.55 ms`、`256K 0.65 ms`、`1M 1.09 ms`），并保留 `≤ 2K` 零开销短上下文图。
- **100% Bit-Exact BF16 `lm_head` in `319 µs` (`jmeans-MXFP6`)**: Scans all `248,320` vocabulary rows in native MXFP6 with mathematically exact Cauchy-Schwarz bounds (`99.991%` pruned → ~22 survivors verified in exact BF16), achieving `0.00%` `lm_head` accuracy loss (`94.51%` HumanEval-164 on `--fp6`).  
  **`319 µs` 实现 100% 比特精确 BF16 `lm_head`**：原生 MXFP6 扫描全部 `248,320` 词表并结合严格柯西-施瓦茨上界剪枝 `99.991%`，仅对约 22 个候选做精确 BF16 复核，助力 `--fp6` 在 HumanEval-164 取得 `94.51%`。
- **Static CUDA Mega-Graph + Pre-`PDL_WAIT()` Prefetch (`2.62 ms` `T=1`, `326 µs` Draft)**: Captures context commit, overlapped 30-layer GDN & zero-copy UVA Engram/PLE rollback, DFlash2 draft, and `B=8` verification into one static graph, with pre-`PDL_WAIT()` weight prefetching, inline NVFP4 quantization, and exact 2-wave `340`-CTA projections.  
  **静态 CUDA Mega-Graph + `PDL_WAIT()` 前预取**：单图融合上下文提交、30 层 GDN 与零拷贝 UVA PLE 状态隐藏回滚、DFlash2 草稿及 `B=8` 校验，并结合 `PDL_WAIT()` 前权重预取与内联 NVFP4 量化。
- **Head-Major KV + Zero-Spill Prefill (`19.2k tok/s` Short, `11.9k` @ `512K` FP8)**: Contiguous `[2][max_seq][dim]` BF16/FP8/INT4 KV layout, 2D-parallel Conv1D (`0.56 ms` / 30 layers), Schur-complement WY GDN (`14.3 ms`), 64/128-row high-occupancy Prefill MoE, and 6-instruction `__byte_perm` lossless INT4→FP8 unpack for the `1M` stretch mode.  
  **头优先 KV + 零溢出高速预填充**：连续 `[2][max_seq][dim]` BF16/FP8/INT4 布局、2D 并行 Conv1D（30 层 `0.56 ms`）、Schur 补块 WY GDN（`14.3 ms`）、高占用预填充 MoE 及 6 指令 `__byte_perm` 无损 INT4→FP8 解包。

<details>
<summary><b>Repository Structure & Full Engineering Report / 代码结构与完整评测报告（点击展开）</b></summary>

- [`csrc/engine.cu`](csrc/engine.cu) — Zero-Python C++17 engine, short & sparse CUDA Mega-Graphs, UVA zero-copy PLE loader, profiler & CLI  
- [`csrc/kernels_w22_qsa.cuh`](csrc/kernels_w22_qsa.cuh) — Native Qwen4 QSA Top-2048 sparse indexer, 32-Q prefill scorer, Radix Top-512, union prefill & 64-split FlashDecoding  
- [`csrc/kernels_w21.cuh`](csrc/kernels_w21.cuh) & [`csrc/kernels_w21c.cuh`](csrc/kernels_w21c.cuh) — Pre-`PDL_WAIT()` HC `W_up`, inline NVFP4, `340`-CTA GDN, Head-Major FP8/INT4 Split-KV, 2D Conv1D, Schur WY GDN & high-occupancy Prefill MoE  
- [`csrc/kernels_w20.cuh`](csrc/kernels_w20.cuh) & [`csrc/kernels_longctx.cuh`](csrc/kernels_longctx.cuh) — `256K–1M` KV cache, zero-spill parallel-softmax FlashAttention, `64×128` prefill GEMMs & TC Split-KV DFlash2 attention  
- [`csrc/kernels_w18.cuh`](csrc/kernels_w18.cuh), [`csrc/kernels_tc.cuh`](csrc/kernels_tc.cuh), [`csrc/kernels_w15.cuh`](csrc/kernels_w15.cuh), [`csrc/kernels_w16.cuh`](csrc/kernels_w16.cuh) — Blackwell `sm_120a` MXFP6/MXFP8/NVFP4/FP16-TC GEMMs, MoE, HyperConnections & `jmeans-MXFP6` exact `lm_head`  
- [`csrc/kernels_ops.cuh`](csrc/kernels_ops.cuh) & [`csrc/kernels_dflash2.cuh`](csrc/kernels_dflash2.cuh) — PDL-chained GDN recurrence, QSA attention, Engram/PLE dilated conv & DFlash2 drafter  
- [`tools/pack_weights.py`](tools/pack_weights.py), [`tools/eval_engine.py`](tools/eval_engine.py), [`tools/eval_longctx.py`](tools/eval_longctx.py), [`tools/eval_accuracy.py`](tools/eval_accuracy.py), [`tools/make_readme_charts.py`](tools/make_readme_charts.py) — Weight packer, parity/NIAH/accuracy harnesses & chart generator  
- [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md) & [`benchmarks/`](benchmarks/) — Complete 5-round engineering report, `autoresearch_log.tsv`, and every raw RTX 5090 log & per-problem JSON

</details>

---

## License / 开源协议

Apache 2.0 — see [LICENSE](LICENSE).  
采用 Apache 2.0 协议，详见 [LICENSE](LICENSE)。

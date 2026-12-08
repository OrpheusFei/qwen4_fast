# `qwen4_fast`

**Zero-Python C++17 + CUDA inference engine for `Qwen4-35B-A3B` + `DFlash2`** across **RTX 5090 (32 GB)**, **RTX 3090 (24 GB)**, and **12–16 GB Ada (`sm_89`)** — with **100% `0`-token diff speculative parity** and up to **1,000,000-token (1M) context** on a single GPU.

---

## GPU Performance at a Glance

All numbers below are directly measured on real hardware (`temp=0`, deterministic greedy, single-stream, **100% `0`-token diff** between Raw `T=1` and Speculative decode). Raw logs are in [`benchmarks/`](benchmarks/).

| GPU | Highest Quant | VRAM *(Experts)* | Raw `T=1` | Avg Output | Avg Prefill | Peak Output | Max Ctx |
|---|---|---|---:|---:|---:|---:|---:|
| **RTX 5090** *(32 GB, `--fp6`)* | `NVFP4`+`MXFP6`+`BF16` head | `28.5 GiB` *(100%)* | `342 tok/s` | **`1,355 tok/s`** | **`14,692 tok/s`** | **`1,568 tok/s`** | `256K` FP8 |
| **RTX 5090** *(32 GB, `--fp4`)* | `NVFP4` | `27.9 GiB` *(100%)* | `382 tok/s` | **`1,481 tok/s`** | **`15,903 tok/s`** | **`1,679 tok/s`** | `1M` INT4 |
| **RTX 3090** *(24 GB)* | `IQ3_XXS` *(`Q6_K` head)* | `17.5 GiB` *(100%)* | `162 tok/s` | **`564 tok/s`** | **`4,941 tok/s`** | **`1,042 tok/s`** | `1M` INT4 |
| **RTX 2000 Ada** *(16 GB, 70 W)* | `IQ3_XXS` | `14.3 GiB` *(100%)* | `70 tok/s` | **`137 tok/s`** | **`422 tok/s`** | **`221 tok/s`** | `64K` INT8 |
| **RTX 2000 Ada** *(12 GB cap)* | `IQ3_XXS` | `11.6 GiB` *(77%)* | `59 tok/s` | **`111 tok/s`** | **`579 tok/s`** | **`189 tok/s`** | `256K` INT4 |
| **RTX 3090** *(12 GB cap)* | `IQ3_XXS` | `11.6 GiB` *(76%)* | `151 tok/s` | **`244 tok/s`** | **`767 tok/s`** | **`388 tok/s`** | `256K` INT4 |

> **Notes:**
> - **Quant & VRAM:** `--fp6` (`94.51%` HE-164, `98.5%` GSM8K) is **RTX 5090 (32 GB) only**. **RTX 3090 (24 GB)** and **12–16 GB Ada** run `GSQ-RCO-IQ3_XXS` (`90.85%` HE-164, `98.0%` GSM8K). On 16–32 GB GPUs, **100% (`10,240/10,240`) of MoE experts** stay in VRAM (`17.5 GiB` @ 64K BF16 → `21.4 GiB` @ 1M INT4 on 3090). On *all* GPUs, Qwen4's **PLE n-gram lookup table** (`20.5 GB` FP8 on 5090, `10.7 GiB` `IQ4_NL` on 3090/Ada) sits in pinned host RAM via zero-copy UVA PCIe.
> - **Speed metrics (100% `0`-diff bit-exact to Raw `T=1`):** `Avg Output` = DFlash2 HumanEval-164 avg on 5090/3090 (`913`/`956` 5-task on 5090; `382` 4-task on 3090) and 4-task avg on Ada/12 GB cap. `Avg Prefill` = `2K–260K` avg on 5090, `2K–240K` avg on 3090 (`5,337` @ `2K`), `64K` needle (`579`) / short-prompt avg (`422`–`767`) on Ada & 12 GB cap. `Peak Output` = HE-164 peak on 5090, Hybrid `T≤128` 220-line edit on 3090 (`640` DF2 HE-164), and Hybrid/DF2 edit on Ada.
> - **RTX 4070 / 4070 Super / 4070 Ti (`12 GB`, `sm_89`, `504 GB/s`):** Runs the exact same `sm_89` binary and `11.63 GiB` layout as the two 12 GB-capped rows (`~110–125` raw / `~170–200` Code / `~290–340` Edit). **RTX 4070 Ti Super (`16 GB`)** fits `100%` of experts in `14.25 GiB`.
> - **Scope:** Built for **single-stream lowest latency** (`0 → 1M` context on one GPU). For high-concurrency serving, use **vLLM** or **SGLang**.

---

## Live Demos (1.0× Real-Time, Unedited Output)

**`1× RTX 3090` (24 GB, `GSQ-RCO-IQ3_XXS`, Thinking ON, `243.9 tok/s`, `7,214` tokens, `15.95 / 23.56 GiB` VRAM, 100% experts in VRAM):**  
Reasons through `<think>` and streams an 11 KB self-contained animated SVG with 14 `<animateTransform>` / `<animate>` animations (`avg_accept = 4.41×`):

![qwen4_fast_iq RTX 3090 Thinking-ON Animated Beach Pelican SVG Demo](assets/pelican_beach_animated_rtx3090.gif)

<details>
<summary><b>More Demos: Seamless Pelican Loop · RTX 5090 <code>--fp6</code> 1.0× Demo (<code>768 tok/s</code>) · 7-Bird SVG Gallery</b></summary>

**Pure Animated Loop (`1× RTX 3090`, `GSQ-RCO-IQ3_XXS`):**

![Animated Beach Pelican Cycling Loop — Qwen4-35B-A3B IQ3_XXS on 1x RTX 3090](assets/pelican_beach_loop_rtx3090.gif)

**`1× RTX 5090` (`--fp6 --kv bf16`, exact BF16 `lm_head` + lossless BF16 KV, `9,379` tokens in `12.22 s` @ `767.5 tok/s`):**

![qwen4_fast --fp6 --kv bf16 Thinking-ON Beach Pelican 1.0x Real-Time SVG Demo](assets/pelican_bike_fp6_think_demo.gif)

**7-Bird SVG Gallery (`1× RTX 5090`, Thinking ON vs OFF · `--fp6` vs `--fp4`):**

| Beach Pelican (`--fp6` Think, `768 tok/s`) | Helmet Pelican (`--fp6` Think, `738 tok/s`) | Scarf Blue Bird (`--fp6` Think, `806 tok/s`) |
|:---:|:---:|:---:|
| ![fp6 think beach pelican](assets/bird_fp6_think_beach.png) | ![fp6 think pelican](assets/bird_fp6_think_pelican.png) | ![fp6 think blue bird](assets/bird_fp6_think_blue.png) |

| `--fp6` Pelican (`833 tok/s`) | `--fp4` Pelican (`975 tok/s`) | `--fp6` Green Bird (`873 tok/s`) | `--fp4` Blue Bird (`976 tok/s`) |
|:---:|:---:|:---:|:---:|
| ![fp6 pelican](assets/bird_fp6_pelican.png) | ![fp4 pelican](assets/bird_fp4_pelican.png) | ![fp6 green bird](assets/bird_fp6_green.png) | ![fp4 blue bird](assets/bird_fp4_blue.png) |

![qwen4_fast --fp6 Non-Thinking Pelican 4.9s Demo](assets/pelican_bike_fp6_demo.gif)

![qwen4_fast RTX 5090 Real-Time Benchmark](assets/qwen4_fast_rtx5090_benchmark.gif)

</details>

---

## Quickstart (One Command · Single Hugging Face Repo)

All pre-packed weights (`nvfp4/` for RTX 5090, `iq3_xxs/` for RTX 3090 / 4070 / Ada, plus `tokenizer-compat/`) are hosted in a **single Hugging Face repo**: **[`chenwainuo/Qwen4-35B-A3B-qwen4_fast`](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast)** — no manual packing and no PyTorch install required.

```bash
git clone https://github.com/chenwainuo/qwen4_fast && cd qwen4_fast
bash deploy.sh
```

`deploy.sh` auto-detects your GPU VRAM & CUDA architecture via `nvidia-smi`, downloads only the matching folder (`nvfp4/` or `iq3_xxs/`) + `tokenizer-compat/` into `./models`, compiles the native C++17/CUDA engine, enables `--expert-profile` automatically on 12 GB GPUs, and runs a `0`-diff speed + parity check.

| Single HF Repo Folder | Target GPUs | Download Size | Engine Binary |
|---|---|---:|---|
| [`chenwainuo/Qwen4-35B-A3B-qwen4_fast`](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast) → `nvfp4/` | **RTX 5090** *(32 GB, `sm_120a`, CUDA 12.8+)* | ~45 GB | `qwen4_fast` |
| [`chenwainuo/Qwen4-35B-A3B-qwen4_fast`](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast) → `iq3_xxs/` | **RTX 3090** *(24 GB)* & **12–16 GB Ada** *(CUDA 12.x)* | ~25 GB | `qwen4_fast_iq` |

<details>
<summary><b>Manual Commands: 1M Context · Accuracy Suites · Building from Upstream HF Sources</b></summary>

#### RTX 5090 (`32 GB`, `sm_120a`) — Extra Presets & Long Context
```bash
# Deploy with --fp4 (Max Speed) instead of default --fp6 (Zero-Loss):
bash deploy.sh --fp4

# Full 5-prompt parity check, 512K FP8, 1M INT4, and HumanEval/GSM8K:
python3 tools/eval_engine.py 256 --all --fp6 \
  --bin ./qwen4_fast --tokenizer ./models/tokenizer-compat \
  --model ./models/nvfp4/qwen4_gpu.q4b --dflash ./models/nvfp4/dflash2.q4b --ple-dir ./models/nvfp4/ple_fp8

./qwen4_fast --model ./models/nvfp4/qwen4_gpu.q4b --dflash ./models/nvfp4/dflash2.q4b \
  --ple-dir ./models/nvfp4/ple_fp8 --fp4 --max-seq 524544 --kv fp8 --profile
```

#### RTX 3090 (`24 GB`) & RTX 4070 / 4070 Ti / 2000 Ada (`12–16 GB`) — Extra Presets
```bash
# RTX 3090: 1,000,000-token (1M) INT4 KV Needle test (100% experts in VRAM)
python3 tools/bench_iq_3090_4070.py --bin ./qwen4_fast_iq \
  --model ./models/iq3_xxs/qwen4_iq.q4iq --ple-gguf ./models/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --dflash ./models/iq3_xxs/dflash2_q4.q4iq --tokenizer ./models/tokenizer-compat \
  --mode dflash2 --max-seq 1048576 --kv int4 --needle-len 1000000

# 12 GB GPUs (RTX 4070 / 4070 Super / 4070 Ti): 256K INT4 long context (11.63 GiB VRAM, 32 GB RAM recommended)
python3 tools/bench_iq_3090_4070.py --bin ./qwen4_fast_iq \
  --model ./models/iq3_xxs/qwen4_iq.q4iq --ple-gguf ./models/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  --dflash ./models/iq3_xxs/dflash2_q4.q4iq --tokenizer ./models/tokenizer-compat \
  --expert-profile profiles/expert_profile_q4ep.bin --mode both --max-seq 262144 --kv int4
```

#### Re-Packing Directly from Upstream Repos (Optional)
All pre-packed files in `chenwainuo/Qwen4-35B-A3B-qwen4_fast` are built directly from Apache-2.0 upstream weights:
- **RTX 5090:** [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) → `python3 tools/pack_weights.py`
- **RTX 3090 / Ada:** [`alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF`](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) + [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`tokenizer-compat/*`) → `python3 tools/pack_gguf_iq.py`

</details>

---

## Detailed Benchmarks by GPU

### 1. RTX 5090 (`32 GiB`, Blackwell `sm_120a` — `qwen4_fast`)

#### Short-Context Speed & Accuracy (`256K`-Allocated Binary, 575 W, `temp=0`)

![Short-Context Speed and Latency Comparison](assets/chart_engine_comparison.png)

| Metric (`1× RTX 5090`, Single-Stream) | **`--fp4`** *(Max Speed)* | **`--fp6`** *(Zero-Loss)* | **Unquantized `REF`** | **`qwengine`** *(Open)* | **Perence V24** *(Closed)* |
|---|---:|---:|---:|---:|---:|
| **HumanEval-164 `pass@1`** | `150/164 (91.46%)` | **`155/164 (94.51%)`** | `152/164 (92.68%)` | — | — |
| **HumanEval-164 Speed (avg / p95 / peak)** | **`1,481`** / `1,615` / **`1,679 tok/s`** | **`1,355`** / `1,502` / **`1,568 tok/s`** | `1,197` / `1,322` / `1,399 tok/s` | `700–1,400+` *(peak)* | `1,083` *(internal)* |
| **GSM8K-200 Accuracy & Speed (avg / peak)** | **`98.0%`** · **`1,123` / `1,541 tok/s`** | **`98.5%`** · **`1,069` / `1,435 tok/s`** | `99.0%` · `971` / `1,279 tok/s` | — | — |
| **`T=1` Raw Latency (`nospec`)** | **`2.62 ms`** (`382 tok/s`) | **`2.93 ms`** (`342 tok/s`) | `3.31 ms` | `3.08 ms` | — |
| **`T=8` Verify / Full Spec Step (`MEGA`)** | **`4.18 ms`** / **`4.16 ms`** | **`4.33 ms`** / `4.62 ms` | `4.61 ms` / `4.80 ms` | `~4.15 ms` / `4.54 ms` | `4.96 ms` / `~5.41 ms` |
| **`DFlash2` Draft (`0` / `2K` ctx)** | **`326 µs`** / **`365 µs`** | **`326 µs`** / **`364 µs`** | `340 µs` | `~350–390 µs` | `397 µs` |
| **Speculative Parity (`0`-token diff)** | **`10/10` (`256/256`)** | **`10/10` (`256/256`)** | **`10/10` (`256/256`)** | `0`-diff reported | Closed |

#### Long-Context Scaling (`2K → 1,000,000` Tokens, Highest-Precision KV per Window)

30 of Qwen4-35B-A3B's 40 layers are fixed-state **Gated DeltaNet** (kept in FP32 at every length), and only 10 layers use KV-cached attention (`2` KV heads each). With native Blackwell FP8 Tensor-Core **QSA Top-2048 Sparse Attention**, a single 32 GiB RTX 5090 fits **lossless BF16 KV up to `64K`**, **8-bit FP8 KV up to `512K`**, and opt-in **block-32 INT4 KV at `1M`**:

![Long-Context Decode and Prefill Scaling 2K to 1M](assets/chart_longctx_scaling.png)

| Filled Context | Highest KV Precision on `32 GiB` | Prefill (`--fp4`) | Raw Decode | DFlash2 Decode | Parity | 50% Needle |
|---:|---|---:|---:|---:|:---:|:---:|
| **`2,048` (`2K`)** | **BF16 KV** *(lossless · `26.5 GiB`)* | **`18,702 tok/s`** (`0.11 s`) | **`375.1 tok/s`** | **`761.0 tok/s`** (`3.73×`) | **`128/128`** | **PASS** |
| **`8,192` (`8K`)** | **BF16 KV** *(lossless · `26.5 GiB`)* | **`16,097 tok/s`** (`0.51 s`) | **`362.2 tok/s`** | **`693.4 tok/s`** (`3.53×`) | **`128/128`** | **PASS** |
| **`36,000` (`36K`)** | **BF16 KV** *(lossless · `26.5 GiB`)* | `11,232 tok/s` (`3.21 s`) | `313.5 tok/s` | **`778.8 tok/s`** (`4.45×`, `512` tok) | **`512/512`** | **PASS** |
| **`36,000` (`36K`)** | **FP8 KV** + QSA-Top2048 (`27.9 GiB`) | **`15,242 tok/s`** (`2.36 s`) | `313.1 tok/s` | **`844.2 tok/s`** (`4.69×`, `512` tok) | **`512/512`** | **PASS** |
| **`107,951` (`108K`)** | **FP8 KV** + QSA-Top2048 (`27.9 GiB`) | **`14,369 tok/s`** (`7.51 s`) | `306.4 tok/s` | **`718.3 tok/s`** (`3.99×`, `512` tok) | **`512/512`** | **PASS** |
| **`127,251` (`128K`)** | **FP8 KV** + QSA-Top2048 (`27.9 GiB`) | **`14,259 tok/s`** (`8.92 s`) | **`307.7 tok/s`** | **`814.5 tok/s`** (`4.53×`, `512` tok) | **`512/512`** | **PASS** |
| **`260,000` (`256K`)** | **FP8 KV** + QSA-Top2048 (`27.9 GiB`) | **`13,577 tok/s`** (`19.2 s`) | **`302.0 tok/s`** | **`594.9 tok/s`** (`3.53×`) | **`128/128`** | **PASS** |
| **`524,288` (`512K`)** | **FP8 KV** + QSA-Top2048 (`30.5 GiB`) | **`11,939 tok/s`** (`43.9 s`) | **`283.3 tok/s`** | **`561.4 tok/s`** (`3.62×`) | **`128/128`** | **PASS** |
| **`1,000,000` (`1M`)** | **INT4 KV** *(stretch · `31.0 GiB`)* | **`9,027 tok/s`** (`110.8 s`) | **`199.9 tok/s`** | **`430.8 tok/s`** (`3.05×`) | **`128/128`** | **PASS** |

*Also verified: `--fp6` zero-loss `2K → 260K` FP8 (`17.6k → 12.8k` PF, `265` raw / `399` DF2 @ `260K`, `5/5` PASS), `64K` lossless BF16 (`8.4k` PF / `279` raw / `499` DF2), and hard prose `2K → 128K` FP8 (`4/4` PASS). Full logs in [`benchmarks/r5_w22b_*`](benchmarks/).*

![VRAM Budget and HumanEval Accuracy vs Speed Pareto](assets/chart_vram_accuracy.png)

---

### 2. RTX 3090 (`24 GiB`, Ampere `sm_86` — `qwen4_fast_iq`)

Runs **`GSQ-RCO-IQ3_XXS`** (`14.01 GiB` GPU trunk, **`10,240/10,240 = 100.0%` MoE experts in VRAM**) + `10.73 GiB` `IQ4_NL` PLE table in zero-copy UVA host RAM + `159 MiB` `Q4_0` DFlash2 + optional zero-cost `--cvec` control vector. Zero register spills across all kernels on `sm_86`. Raw logs in [`benchmarks/rtx3090/`](benchmarks/rtx3090/).

![qwen4_fast_iq Multi-Arch RTX 3090 and sm_89 Ada Speed and Long-Context VRAM](assets/chart_3090_sm89_multiarch.png)

#### Short-Context Workloads, Gate B Accuracy & `--cvec`

| Workload (`1× RTX 3090`, 24 GB, `GSQ-RCO-IQ3_XXS`) | Raw `NoSpec` (`T=1 = 6.25 ms`) | `DFlash2` (Think OFF) | `DFlash2` (Think ON) | `Hybrid` (4-gram + DF2) | Parity / Accuracy |
|---|---:|---:|---:|---:|:---:|
| **Cold Prefill (`pp2048` / `pp8192`)** | **`5,336.8`** / **`5,197.2 tok/s`** | `0.384 s` / `1.576 s` | — | — | `4.0×–4.2×` over Wave 3 |
| **Prose** *(800-word essay)* | `162.1 tok/s` | `205.0 tok/s` (`2.52×`) | **`290.7 tok/s`** (`3.56×`) | `288.9 tok/s` *(ON)* | **`256/256` (`0`-diff)** |
| **Code** *(Python quicksort)* | `163.2 tok/s` | **`304.9 tok/s`** (`3.85×`) | **`337.5 tok/s`** (`4.13×`) | `333.6 tok/s` *(ON)* | **`256/256` (`0`-diff)** |
| **Structured JSON** *(20 records)* | `161.8 tok/s` | **`410.5 tok/s`** (`5.12×`) | `325.3 tok/s` (`4.03×`) | `337.2 tok/s` | **`256/256` (`0`-diff)** |
| **Short Agentic Edit** *(`212` tok)* | `160.8 tok/s` | **`606.1 tok/s`** (`7.89×`) | `459.8 tok/s` (`5.80×`) | **`654.2 tok/s`** (`14.07×`) | **`212/212` (`0`-diff)** |
| **Sustained 220-Line Edit** *(`1,536` tok, `T≤128`)* | `151.4 tok/s` (`5,281` PF) | — | — | **`1,042.1 tok/s`** (`52.77×`) | **`1536/1536` (`0`-diff)** |
| **HumanEval-164** *(all 164 probs, greedy)* | — | **`563.7` avg / `640.0` peak** | — | — | **`149/164 (90.85%)`** (`7.17×`) |
| **GSM8K-200** *(all 200 probs, greedy)* | — | **`463.7` avg / `591.5` peak** | — | — | **`196/200 (98.00%)`** (`5.82×`) |
| **`--cvec` Control Vector** *(`scale=1.0`)* | `161.2 tok/s` (**`0.00 ms` Δ**) | `203.8 tok/s` (`2.49×`) | Refusal → exact compliance | — | **`128/128` (`0`-diff)** |

#### Long-Context (`64K → 1,000,000` Tokens, 100% Experts in 24 GB VRAM)

| Context Cap | KV Precision | VRAM Used (`23.56 GiB`) | Experts in VRAM | Prefill (Wave 4.7) | Verified Decode & Needle Prompt | 50% Needle |
|---:|---|---:|:---:|---:|---|:---:|
| **`64K`** | **BF16 KV** *(lossless)* | **`17.46 GiB`** (`6.10` free) | **`100.0%`** | **`4,923 tok/s`** (`12.2 s`) | `60,026` tok · Wave 3 `64K`: `147.7` raw / `169.1` DF2 (`0`-diff) | **PASS** |
| **`256K`** | **INT8 KV** *(block-32)* | **`18.93 GiB`** (`4.63` free) | **`100.0%`** | **`4,305 tok/s`** (`55.7 s`) | `239,976` tok · **`167.9 tok/s`** DF2 (`2.64×`) | **PASS** |
| **`512K`** | **INT8 KV** *(block-32)* | **`21.13 GiB`** (`2.43` free) | **`100.0%`** | **`4,430 tok/s`** (`32K` PF) | Wave 3 `511,993` tok: **`134.8 tok/s`** DF2 (`192`-tok steady) | **PASS** |
| **`1M`** | **INT4 KV** *(block-32)* | **`21.41 GiB`** (`2.15` free) | **`100.0%`** | **`3,849 tok/s`** (`32K` PF) | Wave 3 `1,000,041` tok: **`119.2 tok/s`** DF2 (`192`-tok steady) | **PASS** |

---

### 3. 12–16 GB Ada (`sm_89` — RTX 2000 Ada, RTX 4070 / 4070 Ti / 4070 Ti Super)

On 12 GB GPUs, `qwen4_fast_iq` places `token_embd` (`0.95 GiB`) in UVA RAM and packs the hottest **`70–77%`** of experts into VRAM using our **19.1M-hit multi-domain routing profile** ([`profiles/expert_profile_q4ep.bin`](profiles/expert_profile_q4ep.bin), where top-75% experts cover **`98.76%`** of all routing hits) — **zero SSD streaming, zero CUDA Graph breaks**. Raw logs in [`benchmarks/sm89/`](benchmarks/sm89/).

| Measured Hardware & VRAM Budget | Context & KV | VRAM Used | Experts in VRAM | Raw `NoSpec` | `DFlash2` (Avg / Code / Edit) | Prefill | Parity & Needle |
|---|---|---:|:---:|---:|---:|---:|:---:|
| **`1× RTX 2000 Ada`** *(16 GB, `sm_89`, 70 W, `224 GB/s`)* | `64K` INT8 | `14.25 / 15.58 GiB` | **`100.0%`** (`10,240`) | `69.6 tok/s` | **`137`** / `136.6` / **`220.9`** *(Hyb)* | `422` avg (`602` @ `284`) | **`4/4` `0`-diff PASS** |
| **`1× RTX 2000 Ada` (`12 GB` cap)** *(`--force-vram-mb 12288`)* | `64K` INT8 | **`11.63 GiB`** | `77.0%` (`7,885`) | `59.3 tok/s` | **`111`** / `106.4` / **`188.9`** | **`579`** *(`64K`)* · `418` short | **`4/4` `0`-diff** · **`64K` Needle PASS** |
| **`1× RTX 2000 Ada` (`12 GB` cap)** | `128K` INT8 / `256K` INT4 | **`11.63 GiB`** | `71.0%` / `69.9%` | `54.4` / `53.2` | `98` / `98.5` / **`167.6`** | `413` / `411` short | **`8/8` `0`-diff PASS** |
| **`1× RTX 3090` (`12 GB` cap)** *(`sm_86`, `936 GB/s`)* | `64K` INT8 / `256K` INT4 | **`11.63 GiB`** | `75.6%` / `68.4%` | `151.0` / `137.1` | **`244`** / `231.3` / **`387.5`** | `767` short (`1,182` @ `284`) | **`8/8` `0`-diff PASS** |

**RTX 4070 / 4070 Super / 4070 Ti (`12 GB`, `504 GB/s`) & 4070 Ti Super (`16 GB`, `672 GB/s`) tips:**
- **System RAM:** 32 GB recommended (`~15 GiB` pinned UVA RAM for PLE + `token_embd` + cold expert tail).
- **Daily driver (12 GB):** `--expert-profile profiles/expert_profile_q4ep.bin --max-seq 65536 --kv int8` (`11.63 GiB`, `77%` hot VRAM experts).
- **Long context (12 GB):** `--max-seq 131072 --kv int8` or `--max-seq 262144 --kv int4` (still `11.63 GiB` VRAM).
- **16 GB cards (`4070 Ti Super` / `2000 Ada`):** Fits **`100%` (`10,240/10,240`) experts in VRAM** (`14.25 GiB` @ `64K` INT8) with zero PCIe expert fallback.

---

## Architecture & Engineering Highlights

- **Native QSA Top-2048 Sparse Attention (`csrc/kernels_w22_qsa.cuh`):** Exact Blackwell FP8 Tensor-Core and Ampere/Ada INT8 Tensor-Core implementations of Qwen4's group-4 compressed QSA indexer, deterministic Top-512 selection, and split-KV FlashDecoding (`10×` QSA decode in `0.55 ms` @ `128K`, `1.09 ms` @ `1M` on 5090; `0.0%` overhead at `≤ 2K`).
- **100% Bit-Exact BF16 `lm_head` in `319 µs` (`jmeans-MXFP6`):** Scans all `248,320` vocabulary rows in native MXFP6 with Cauchy-Schwarz pruning (`99.991%` pruned → ~22 survivors verified in exact BF16), giving `--fp6` `94.51%` HumanEval-164 with `0.00%` `lm_head` accuracy loss.
- **Static CUDA Mega-Graphs + Hardware PDL (`2.62 ms` `T=1`, `326 µs` Draft):** Captures context commit, overlapped 30-layer GDN & zero-copy UVA PLE rollback, DFlash2 draft, and `B=8` verification in static CUDA graphs with pre-`PDL_WAIT()` weight prefetching and inline NVFP4 quantization.
- **Ampere/Ada Tensor-Core Pipeline (`csrc/engine_iq.cu` + `csrc/kernels_iq_w4.cuh`):** Single 3-arch fatbin (`sm_86 + sm_89 + sm_120`, **0 register spills** on `sm_86`), `114 TFLOPS` FP16-TC prefill, 64-token ping-pong Direct-INT8-TC Prefill MoE across all 6 I-quant formats (including exact int8 `IQ1_M`), Chunk-64 Schur-Complement WY GDN, packed INT8-TC verify (`T=8..128`), and 4-gram AIMD hybrid speculation (`T=8→128`).
- **Zero-Cost `--cvec` Control Vectors:** Fused directly into the Hyper-Connection combine kernel for `0.00 ms` latency overhead.

<details>
<summary><b>Repository Structure & Full Engineering Report</b></summary>

- [`deploy.sh`](deploy.sh) — One-command GPU-detecting installer (downloads pre-packed weights from `chenwainuo/Qwen4-35B-A3B-qwen4_fast`, compiles & verifies)
- [`csrc/engine.cu`](csrc/engine.cu) — Blackwell `sm_120a` RTX 5090 engine, short & sparse CUDA Mega-Graphs, UVA PLE loader, profiler & CLI
- [`csrc/engine_iq.cu`](csrc/engine_iq.cu), [`csrc/kernels_iq_w4.cuh`](csrc/kernels_iq_w4.cuh), [`csrc/kernels_iq_sm86.cuh`](csrc/kernels_iq_sm86.cuh), [`csrc/ggml_iq_common.cuh`](csrc/ggml_iq_common.cuh), [`csrc/ggml_iq_tables.cuh`](csrc/ggml_iq_tables.cuh), [`csrc/model_format_iq.hpp`](csrc/model_format_iq.hpp) — Multi-arch `sm_86 + sm_89 + sm_120` GGUF/IQ engine (all 13 GGML quant formats, FP16/INT8-TC prefill, Chunk-64 WY GDN, packed INT8-TC `T=8..128` verify, 4-gram AIMD hybrid, hot-VRAM/cold-UVA expert placement, `--cvec`)
- [`csrc/kernels_w22_qsa.cuh`](csrc/kernels_w22_qsa.cuh), [`csrc/kernels_w21.cuh`](csrc/kernels_w21.cuh), [`csrc/kernels_w21c.cuh`](csrc/kernels_w21c.cuh), [`csrc/kernels_w20.cuh`](csrc/kernels_w20.cuh), [`csrc/kernels_longctx.cuh`](csrc/kernels_longctx.cuh) — Native QSA Top-2048 sparse attention, Head-Major BF16/FP8/INT4 KV, Schur WY GDN & prefill kernels
- [`csrc/kernels_w18.cuh`](csrc/kernels_w18.cuh), [`csrc/kernels_tc.cuh`](csrc/kernels_tc.cuh), [`csrc/kernels_w15.cuh`](csrc/kernels_w15.cuh), [`csrc/kernels_w16.cuh`](csrc/kernels_w16.cuh), [`csrc/kernels_ops.cuh`](csrc/kernels_ops.cuh), [`csrc/kernels_dflash2.cuh`](csrc/kernels_dflash2.cuh) — Blackwell `sm_120a` MXFP6/MXFP8/NVFP4 GEMMs, MoE, `jmeans-MXFP6` exact `lm_head`, GDN & DFlash2 kernels
- [`tools/pack_weights.py`](tools/pack_weights.py), [`tools/pack_gguf_iq.py`](tools/pack_gguf_iq.py), [`tools/bench_iq_3090_4070.py`](tools/bench_iq_3090_4070.py), [`tools/eval_engine.py`](tools/eval_engine.py), [`tools/eval_longctx.py`](tools/eval_longctx.py), [`tools/eval_accuracy.py`](tools/eval_accuracy.py), [`tools/make_readme_charts.py`](tools/make_readme_charts.py) — Weight packers, evaluation/NIAH/accuracy suites & chart generator
- [`profiles/expert_profile_q4ep.bin`](profiles/expert_profile_q4ep.bin) — 19.1M-hit multi-domain expert routing profile for 12 GB GPUs
- [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md) & [`benchmarks/`](benchmarks/) — Full engineering report, `autoresearch_log.tsv`, and all raw logs / per-problem JSONs

</details>

<details>
<summary><b>中文速览 / Chinese Overview</b></summary>

`qwen4_fast` 是纯 C++17 + CUDA（零 Python）的 `Qwen4-35B-A3B` + `DFlash2` 单卡低延迟推理引擎，一套仓库覆盖 **RTX 5090（32 GB）**、**RTX 3090（24 GB）** 及 **12–16 GB Ada（RTX 4070 / 4070 Ti / 2000 Ada）**，所有投机解码模式均保证 **100% `0`-diff 比特一致**：

| 显卡 | 最高量化精度 | 显存 *(专家)* | 原始 `T=1` | 平均输出 | 平均预填充 | 峰值输出 | 最大上下文 |
|---|---|---|---:|---:|---:|---:|---:|
| **RTX 5090** *(`--fp6`)* | `NVFP4`+`MXFP6`+`BF16` | `28.5 GiB` *(100%)* | `342 tok/s` | **`1,355 tok/s`** | **`14,692 tok/s`** | **`1,568 tok/s`** | `256K` FP8 |
| **RTX 5090** *(`--fp4`)* | `NVFP4` | `27.9 GiB` *(100%)* | `382 tok/s` | **`1,481 tok/s`** | **`15,903 tok/s`** | **`1,679 tok/s`** | `1M` INT4 |
| **RTX 3090** *(24 GB)* | `IQ3_XXS` | `17.5 GiB` *(100%)* | `162 tok/s` | **`564 tok/s`** | **`4,941 tok/s`** | **`1,042 tok/s`** | `1M` INT4 |
| **RTX 2000 Ada** *(16 GB)* | `IQ3_XXS` | `14.3 GiB` *(100%)* | `70 tok/s` | **`137 tok/s`** | **`422 tok/s`** | **`221 tok/s`** | `64K` INT8 |
| **12 GB 显存上限** | `IQ3_XXS` | `11.6 GiB` *(77%)* | `59–151` | **`111–244`** | **`579–767`** | **`189–388`** | `256K` INT4 |

- **精度与显存说明**：`--fp6` 仅适用于 32 GB RTX 5090；24 GB RTX 3090 与 12–16 GB 显卡运行 `GSQ-RCO-IQ3_XXS`。所有显卡（含 5090）均将 PLE 词表放在零拷贝锁页内存（UVA），16–32 GB 显卡上 100% 全部 10,240 个 MoE 专家常驻显存。
- **快速开始与下载命令**：见上方 [Quickstart](#quickstart)。

</details>

---

## License

Apache 2.0 — see [LICENSE](LICENSE).

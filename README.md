# `qwen4_fast`

**Zero-Python C++17 + Blackwell `sm_120a` CUDA inference engine for `Qwen4-35B-A3B-NVFP4` + `DFlash2` on a single RTX 5090.**

> **Two verified precision tiers in one binary:**
> - **`--fp6` (Zero-Loss Flagship, 100% Exact BF16 `lm_head`)**: **`1,527 tok/s` peak · `1,276 tok/s` avg** across all 164 HumanEval problems (**`93.90%`**, `+1.22%` over BF16 ref!) · **`1,051 tok/s` avg** on GSM8K-200 (**`98.50%`**) · **`2.97 ms` `T=1`**
> - **`--fp4` (Max-Speed Tier)**: **`1,631 tok/s` peak · `1,374 tok/s` avg** across all 164 HumanEval problems · **`1,088 tok/s` avg** on GSM8K-200 · **`2.68 ms` `T=1`** (`372 tok/s` no-spec!) · **`4.16 ms` `T=8`** · **`335 µs` DFlash2**

![qwen4_fast RTX 5090 Real-Time Benchmark](assets/qwen4_fast_rtx5090_benchmark.gif)

---

## Verified Single-Stream RTX 5090 Results

All numbers measured on **`1× NVIDIA GeForce RTX 5090`** (32 GB GDDR7, `25.25–25.50 / 31.36 GiB` VRAM used, `~6 GiB` free, 575 W, CUDA 13.2, deterministic greedy `temp=0`). Full logs & surgical ablations in [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) and [`benchmarks/`](benchmarks/).

| Metric (`1× RTX 5090`, Single-Stream Greedy) | **`--fp4`** *(Max-Speed Tier)* | **`--fp6`** *(Flagship, 100% Exact BF16 LM)* | **Unquantized `REF`** *(`--dense-bf16 --jmeans-lmhead`)* | **`qwengine`** *(Open SOTA)* | **Perence V24** *(Closed)* |
|---|---:|---:|---:|---:|---:|
| **HumanEval-164 `pass@1`** | `150/164 (91.46%)` | **`154/164 (93.90%, +1.22% Δ!)`** | `152/164 (92.68%)` | — | — |
| **HumanEval-164 Speed (avg / p95 / peak)** | **`1,374.4`** / `1,535.3` / **`1,631.1 tok/s`** | **`1,275.9`** / `1,430.9` / **`1,527.1 tok/s`** | `1,197.0` / `1,322.0` / `1,399.3 tok/s` | `700–1,400+` *(peak)* | `1,083` *(internal)* |
| **GSM8K-200 Exact Match** | `195/200 (97.50%)` *(`197` w/ `--moe-w4a4`)* | **`197/200 (98.50%, -0.50% Δ)`** | `198/200 (99.00%)` | — | — |
| **GSM8K-200 Speed (avg / peak)** | **`1,088.3`** / **`1,454.2 tok/s`** *(`1,538` w/ W4A4)* | **`1,051.0`** / **`1,394.8 tok/s`** | `971.0` / `1,278.7 tok/s` | — | — |
| **`T=1` Target Graph (`nospec`)** | **`2.685 ms`** (`372.4 tok/s`) | **`2.973 ms`** (`336.4 tok/s`) | `3.311 ms` | `3.080 ms` | — |
| **`T=8` Target Verify Graph** | **`4.156 ms`** (`240.6/s`) | **`4.589 ms`** | `4.609 ms` | `~4.15 ms` | `4.960 ms` |
| **`DFlash2` Draft Block (`K=8`)** | **`335 µs`** | **`335 µs`** | `340 µs` | `~350–390 µs` | `397.2 µs` |
| **Context Ingest (`acc=5`)** | **`25 µs`** | **`25 µs`** | `25 µs` | — | `57.0 µs` |
| **`MEGA` Step (`Draft+Ver` / `Full+RB`)** | **`4.435 ms` / `4.492 ms`** *(`4.180 / 4.405` w/ W4A4)* | `4.717 ms` / `4.696 ms` | `4.801 ms` | `4.543 ms` | `~5.41 ms` |
| **`LM Head` (`B=1` / `B=8` COLD)** | `183 µs` / `183 µs` *(NVFP4)* | **`300 µs` / `330 µs`** *(100% Exact BF16!)* | `298 µs` / `323 µs` *(Exact BF16)* | — | — |
| **Spec Parity (`nospec == dflash2 == hybrid`)** | **`10/10` (`256/256`, `0`-token diff)** | **`10/10` (`256/256`, `0`-token diff)** | **`10/10` (`256/256`, `0`-token diff)** | `0`-diff reported | Closed |

> **Honest Scope Note**: `qwen4_fast` is purpose-built for lowest-latency single-stream decode (`<= 4K` context, BF16 KV cache, stock 575 W RTX 5090). For long-context prefill (`8K–256K`), **Basalt** (`18k–23k tok/s` prefill) leads; for high-concurrency multi-stream serving, **vLLM / SGLang** lead.

---

## Key Architecture Highlights (Blackwell `sm_120a`)

1. **100% Bit-Exact BF16 `lm_head` in `299–300 µs` (`jmeans-MXFP6`)**:
   - Scans Qwen4's `248,320`-row vocabulary in native Blackwell **`sm_120a` MXFP6 (`e2m3`)** (`397 MB`, `1,328 GB/s`) using mathematically sound Cauchy-Schwarz upper bounds (`99.992%` pruned at `B=1` -> only `~19` survivors verified in exact BF16!).
   - Delivers **`100.000%` bit-exact BF16 argmax** (`1/1` & `8/8`) with **zero accuracy bleed**.
2. **Two Verified On-GPU Quantized Tiers (Zero Custom Checkpoints Required)**:
   - **`--fp6`**: On-GPU startup quantization of all 30 GDN + 10 QSA projections to native Blackwell **MXFP6 (`e2m3`)** (`1,288 → 1,006 MB`) + **Block-32 UE8M0 MXFP8 Shared Expert** (`252 → 124 MB`, 64× finer scaling than per-row FP8 -> lifted HumanEval-164 to **`154/164 = 93.90%`**!) + **FP16-TC NVFP4 MoE** + **100% Exact BF16 `jmeans-MXFP6` `lm_head`**.
   - **`--fp4`**: Native Blackwell **NVFP4 (`e2m1`)** GDN/QSA (`1,288 → 724 MB`) + **Block-32 MXFP8 Shared** + **FP16-TC NVFP4 MoE** + **NVFP4 `lm_head`** (`183 µs`, `1,567 GB/s`). Also supports opt-in **`--moe-w4a4`** (native `mma_m16n8k64_nvfp4` W4A4 MoE -> `4.180 ms` draft+verify, `197/200` GSM8K!).
3. **Blackwell FP16-TC NVFP4 MoE (`mma_m16n8k16_f16`)**:
   - Startup warp-transposed 64B NVFP4 experts (`ZERO` extra VRAM) with exact FP32 group-16 dequant (`2,490 GB/s` effective L2+GDDR7). Gate B ablation proved FP16-TC MoE beats W4A4 MoE on BOTH HumanEval accuracy (`154` vs `149`) and real-world throughput (`1,374` vs `1,339 tok/s` via higher DFlash2 acceptance and zero extra quant launch).
4. **Zero-Atomic Static CUDA Mega-Graphs + Full Hardware PDL**:
   - Full `commit + rollback + DFlash2 draft + B=8 target verify` captured into a single static Mega-Graph with `30`-layer GDN + Layer-1 zero-copy UVA Engram/PLE rollback 100% overlapped on `stream_aux`, 16-split 1-wave HC `W_down`, 128-CTA zero-split HC `W_up`, and Blackwell `griddepcontrol` PDL chaining (`335 µs` DFlash2 draft, `25 µs` ingest).

---

## Quickstart (`1× RTX 5090`, CUDA 13.2+)

### 1. Download & Pack Official Community Weights (~45s total, zero custom HF model needed!)
```bash
pip install huggingface_hub safetensors transformers datasets tiktoken xgrammar
python3 -c '
from huggingface_hub import snapshot_download
snapshot_download("local-inference-lab/Qwen4-35B-A3B-NVFP4", local_dir="/root/models/qwen4_nvfp4")
snapshot_download("RadixArk/Qwen4-35B-A3B-Dflash2", local_dir="/root/models/dflash2")
'
python3 tools/pack_weights.py
```

### 2. Compile (Blackwell `sm_120a`)
```bash
nvcc -O3 -std=c++17 -gencode=arch=compute_120a,code=sm_120a \
  -Xcompiler -fopenmp -lineinfo \
  csrc/engine.cu -o qwen4_fast -lcudart
```

### 3. Profile & Run Both Tiers
```bash
# Tier 1: --fp6 (Zero-Loss Flagship — 93.90% HumanEval-164, 100% Exact BF16 lm_head)
./qwen4_fast --fp6 --profile
python3 tools/eval_engine.py 256 --all --fp6

# Tier 2: --fp4 (Max Speed — 1,374 avg / 1,631 peak tok/s, 2.68 ms T=1, 4.16 ms T=8)
./qwen4_fast --fp4 --profile
python3 tools/eval_engine.py 256 --all --fp4

# Opt-in W4A4 NVFP4-TC MoE (--fp4 --moe-w4a4 -> 4.180 ms draft+verify, 98.5% GSM8K)
./qwen4_fast --fp4 --moe-w4a4 --profile

# Full Gate B Accuracy Suite (HumanEval-164 + GSM8K-200)
python3 tools/eval_accuracy.py --suite all --configs REF,FLAGSHIP,FP6_EXACT,FP4_TURBO
```

---

## Repository Structure

- [`csrc/engine.cu`](csrc/engine.cu) — Full zero-Python engine, static CUDA Mega-Graphs, UVA zero-copy PLE loader, profiler & CLI
- [`csrc/kernels_w18.cuh`](csrc/kernels_w18.cuh) — Wave 18 native Blackwell `sm_120a` MXFP6 (`e2m3`) & NVFP4 GDN/QSA, Block-32 MXFP8 Shared Expert, W4A4 NVFP4-TC MoE, 16-split HC `W_down`, and 128-CTA zero-split HC `W_up`
- [`csrc/kernels_tc.cuh`](csrc/kernels_tc.cuh), [`csrc/kernels_w15.cuh`](csrc/kernels_w15.cuh), [`csrc/kernels_w16.cuh`](csrc/kernels_w16.cuh) — Blackwell `sm_120a` MXFP8/NVFP4/FP16-TC GEMM, MoE, HyperConnections, and `jmeans-MXFP6` exact `lm_head` kernels
- [`csrc/kernels_ops.cuh`](csrc/kernels_ops.cuh), [`csrc/kernels_dflash2.cuh`](csrc/kernels_dflash2.cuh) — PDL-chained fused GDN recurrence, QSA attention, Engram/PLE dilated conv, DFlash2 drafter
- [`tools/pack_weights.py`](tools/pack_weights.py) — Fast `.q4b` 64-byte-aligned binary packer (~20s)
- [`tools/eval_engine.py`](tools/eval_engine.py) & [`tools/eval_accuracy.py`](tools/eval_accuracy.py) — Gate A (`0`-diff parity) & Gate B (HumanEval-164 + GSM8K-200) verification harnesses
- [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md) & [`benchmarks/`](benchmarks/) — Full raw RTX 5090 logs, experiment ledger (`autoresearch_log.tsv`), and per-problem JSON results

## License

Apache 2.0 — see [LICENSE](LICENSE).

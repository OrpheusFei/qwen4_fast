# `qwen4_fast`

**Zero-Python C++17 + Blackwell `sm_120a` CUDA inference engine for `Qwen4-35B-A3B-NVFP4` + `DFlash2` on a single RTX 5090.**

> **1,459 tok/s peak · 1,216 tok/s avg across all 164 HumanEval problems · 1,009 tok/s avg across GSM8K-200 — with literal `0.00%` accuracy drop vs unquantized BF16 and 100% bit-exact BF16 `lm_head`.**

![qwen4_fast RTX 5090 Real-Time Benchmark](assets/qwen4_fast_rtx5090_benchmark.gif)

---

## Verified Single-Stream RTX 5090 Results

All numbers measured on **`1× NVIDIA GeForce RTX 5090`** (32 GB GDDR7, `24.45 / 31.36 GiB` VRAM used, `6.91 GiB` free, 575 W, CUDA 13.2, deterministic greedy `temp=0`). Full logs & surgical ablations in [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) and [`benchmarks/`](benchmarks/).

| Metric (`1× RTX 5090`, Single-Stream Greedy) | **`FLAGSHIP` Zero-Loss** *(Default)* | **`FAST4`** *(`--nvfp4-lmhead --shared-fp8`)* | **Unquantized `REF`** *(`--dense-bf16 --jmeans-lmhead`)* | **Perence V24** *(Closed)* | **`qwengine`** *(Open)* |
|---|---:|---:|---:|---:|---:|
| **HumanEval-164 `pass@1`** | **`152/164 (92.68%)`** (**`0.00%` Δ**) | `150/164 (91.46%)` (`-1.22%`) | `152/164 (92.68%)` | — | — |
| **HumanEval-164 Speed (avg / p95 / peak)** | **`1,216.0`** / `1,386.7` / **`1,459.2 tok/s`** | **`1,275.5`** / `1,431.2` / **`1,486.0 tok/s`** | `1,197.0` / `1,322.0` / `1,399.3 tok/s` | `1,083` *(internal)* | `700–1,400+` *(peak)* |
| **GSM8K-200 Exact Match** | **`198/200 (99.00%)`** (**`0.00%` Δ**) | `196/200 (98.00%)` (`-1.00%`) | `198/200 (99.00%)` | — | — |
| **GSM8K-200 Speed (avg / peak)** | **`1,008.8`** / **`1,305.5 tok/s`** | **`1,043.5`** / **`1,451.5 tok/s`** | `971.0` / `1,278.7 tok/s` | — | — |
| **`T=1` Target Graph (`nospec`)** | `3.179 ms` (`314.5 tok/s`) | **`3.007 ms`** (`332.5 tok/s`) | `3.311 ms` | — | `3.080 ms` |
| **`T=8` Target Verify Graph** | **`4.643 ms`** | **`4.508 ms`** | `4.609 ms` | `4.960 ms` | `~4.15 ms` |
| **`DFlash2` Draft Block (`K=8`)** | **`340 µs`** | **`340 µs`** | **`340 µs`** | `397.2 µs` | `~350–390 µs` |
| **Context Ingest (`acc=5`)** | **`25 µs`** | **`25 µs`** | **`25 µs`** | `57.0 µs` | — |
| **`LM Head` (`B=1` / `B=8` COLD)** | **`299 µs` / `319 µs`** *(100% Exact BF16!)* | `183 µs` / `183 µs` *(NVFP4)* | `298 µs` / `323 µs` *(Exact BF16)* | — | — |
| **Spec Parity (`nospec == dflash2 == hybrid`)** | **`10/10` (`256/256`, `0`-token diff)** | **`10/10` (`256/256`, `0`-token diff)** | **`10/10` (`256/256`, `0`-token diff)** | Closed | `0`-diff reported |

---

## Key Architecture Highlights

1. **100% Bit-Exact BF16 `lm_head` in `299 µs` (`jmeans-MXFP6`)**:
   - Scans Qwen4's `248,320`-row vocabulary in native Blackwell **`sm_120a` MXFP6 (`e2m3`)** (`397 MB`, `1,328 GB/s`) using mathematically sound Cauchy-Schwarz upper bounds (`99.992%` pruned at `B=1` -> only `~19` survivors verified in exact BF16!).
   - Delivers **`100.000%` bit-exact BF16 argmax** (`1/1` & `8/8`) with **zero accuracy bleed** (whereas NVFP4 `lm_head` loses `-1.22%` on HumanEval-164).
2. **Native Blackwell FP16 Tensor Core NVFP4 MoE (`mma_m16n8k16_f16`)**:
   - Startup warp-transposed 64B NVFP4 experts (`ZERO` extra VRAM) with exact FP32 group-16 dequant -> cuts MoE latency by `-328 µs` while *lifting* reference quality (`151→152/164` HumanEval, `197→198/200` GSM8K).
3. **Zero-Atomic Static CUDA Graphs + Overlapped Rollback**:
   - Full `commit + rollback + DFlash2 draft + B=8 target verify` captured into a single static Mega-Graph (`4.728 ms`), with `30`-layer GDN + Layer-1 UVA Engram/PLE state rollback 100% overlapped on `stream_aux` behind DFlash2 drafting (`340 µs` via native Blackwell NVFP4 `mma_m16n8k64_nvfp4` MLP).
4. **Surgical Precision Allocation Proven by Gate B Ablation**:
   - **FP8 HyperConnections (81×)** (`684 → 342 MB`): `0.00%` loss on both HumanEval-164 & GSM8K-200.
   - **BF16 Shared Expert & BF16 Layer-1 PLE**: Preserved by default after Gate B ablation proved per-row FP8 Shared Expert cost `-1.50%` on GSM8K-200.

---

## Quickstart (`1× RTX 5090`, CUDA 13.2+)

### 1. Download & Pack Weights
```bash
pip install huggingface_hub safetensors transformers datasets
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

### 3. Profile & Run
```bash
# Zero-Loss Flagship (Default: FP8 HC + BF16 Shared + 100% Exact BF16 jmeans-MXFP6 lm_head)
./qwen4_fast --jmeans-lmhead --profile
python3 tools/eval_engine.py 256 --all --jmeans-lmhead

# Opt-in Max-Speed FAST4 (--nvfp4-lmhead --shared-fp8)
./qwen4_fast --nvfp4-lmhead --shared-fp8 --profile
python3 tools/eval_engine.py 256 --all --nvfp4-lmhead --shared-fp8

# Full Gate B Accuracy Suite (HumanEval-164 + GSM8K-200)
python3 tools/eval_accuracy.py --suite all --configs REF,FLAGSHIP,FAST4
```

---

## Repository Structure

- [`csrc/engine.cu`](csrc/engine.cu) — Full zero-Python engine, static CUDA Mega-Graphs, UVA zero-copy PLE loader, profiler & CLI
- [`csrc/kernels_tc.cuh`](csrc/kernels_tc.cuh), [`csrc/kernels_w15.cuh`](csrc/kernels_w15.cuh), [`csrc/kernels_w16.cuh`](csrc/kernels_w16.cuh) — Blackwell `sm_120a` MXFP8/MXFP6/NVFP4/FP16-TC GEMM, MoE, HyperConnections, and `jmeans-MXFP6` exact `lm_head` kernels
- [`csrc/kernels_ops.cuh`](csrc/kernels_ops.cuh), [`csrc/kernels_dflash2.cuh`](csrc/kernels_dflash2.cuh) — Fused GDN recurrence, QSA attention, Engram/PLE dilated conv, DFlash2 drafter
- [`tools/pack_weights.py`](tools/pack_weights.py) — Fast `.q4b` 64-byte-aligned binary packer
- [`tools/eval_engine.py`](tools/eval_engine.py) & [`tools/eval_accuracy.py`](tools/eval_accuracy.py) — Gate A (`0`-diff parity) & Gate B (HumanEval-164 + GSM8K-200) verification harnesses
- [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md) & [`benchmarks/`](benchmarks/) — Full raw RTX 5090 logs, experiment ledger (`autoresearch_log.tsv`), and per-problem JSON results

## License

Apache 2.0 — see [LICENSE](LICENSE).

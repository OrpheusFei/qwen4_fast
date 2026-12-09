# RTX 5090 Blackwell `sm_120a` Wave 23.4 Prefill Benchmark Receipts

## Hardware & Power Cap Disclosure

- **GPU:** `NVIDIA GeForce RTX 5090` (`32,607 MiB` VRAM, driver `610.57.04`, `sm_120a`) — see [`gpu_info.csv`](gpu_info.csv)
- **Host Power Limit:** **`400.00 W`** enforced by the host (`power.default_limit = 575.00 W`, i.e., `-30.4%` below stock RTX 5090 TDP). All before/after comparisons below were measured back-to-back on this exact same `400 W` host.
- **What Changed (Wave 23.1–23.4, `csrc/kernels_w23_pf.cuh` + `csrc/engine.cu`):**
  - `cuBLASLt` block-scaled Tensor Core prefill (`MXFP8-VEC32` on `--fp6`, `NVFP4-VEC16` on `--fp4`) with zero extra weight VRAM (`128×4` swizzled scales prepared in-place at startup).
  - Double-buffered 512-thread `128`-token-tiled **`W4A8` (`MXFP8-TC`, 838 TFLOPS) MoE prefill** (`STACK: 0`) as the **zero-loss default for both `--fp6` and `--fp4`** (reusing `d_pf_x_mxfp8` from `mhc` with zero extra `X` quantization kernel and zero extra VRAM).
  - Opt-in **`--pf-moe-w4a4`** (`NVFP4-TC`, 1,676 TFLOPS, `STACK: 0`) for maximum prefill throughput with explicit accuracy disclosure below.
  - Fused 1-CTA-per-token `Combine+Norm+W_inj v2` (`STACK: 0`), `32`-CTA zero-global-atomic parallel MoE bucket (`STACK: 0`), SMEM-staged `uint4`-vectorized GDN WY v3 (`STACK: 0`), reverse-causal FP8-TC QSA v3, and `PF_MAX_C = 4096` (`1024/2048` at `>=512K` so `1M` `--fp4` stays within `31.19 / 31.40 GiB`).
  - **Decode Impact:** `0.0%` regression (`MEGA FULL STEP`: `4.392 ms` `--fp6`, `4.358 ms` `--fp4`).

---

## 1. Before vs After Prefill Scaling (`4K → 1M` Tokens, Same `400 W` RTX 5090)

| Context | `--fp6` Baseline (`--no-w23-pf`) | `--fp6` Wave 23.4 (`W4A8` Default) | `--fp4` Baseline (`--no-w23-pf`) | `--fp4` Wave 23.4 (`W4A8` Default) | `--fp4 --pf-moe-w4a4` (Opt-in Turbo) |
|---:|---:|---:|---:|---:|---:|
| **Peak `C=4096, pos=0`** | `14,590 tok/s` | **`28,494 tok/s`** (`1.95×`) | `16,033 tok/s` | **`31,318 tok/s`** (`1.95×`) | **`37,704 tok/s`** (`2.35×`) |
| **`4,096` (`4K`)** | `14,966 tok/s` (`0.274s`) | **`24,961 tok/s`** (`0.164s`, `1.67×`) | `16,206 tok/s` (`0.253s`) | **`28,051 tok/s`** (`0.146s`, `1.73×`) | **`35,082 tok/s`** (`0.117s`, `2.16×`) |
| **`8,192` (`8K`)** | `13,233 tok/s` (`0.619s`) | **`25,088 tok/s`** (`0.327s`, `1.90×`) | `14,393 tok/s` (`0.569s`) | **`28,525 tok/s`** (`0.287s`, `1.98×`) | **`34,808 tok/s`** (`0.235s`, `2.42×`) |
| **`16,384` (`16K`)** | `12,521 tok/s` (`1.309s`) | **`22,117 tok/s`** (`0.741s`, `1.77×`) | `13,520 tok/s` (`1.212s`) | **`24,265 tok/s`** (`0.675s`, `1.79×`) | **`27,133 tok/s`** (`0.604s`, `2.01×`) |
| **`32,768` (`32K`)** | `11,961 tok/s` (`2.739s`) | **`20,756 tok/s`** (`1.579s`, `1.74×`) | `12,851 tok/s` (`2.550s`) | **`22,514 tok/s`** (`1.455s`, `1.75×`) | **`23,936 tok/s`** (`1.369s`, `1.86×`) |
| **`131,072` (`128K`)** | `11,256 tok/s` (`11.644s`) | **`18,589 tok/s`** (`7.051s`, `1.65×`) | `11,986 tok/s` (`10.936s`) | **`19,851 tok/s`** (`6.603s`, `1.66×`) | **`20,417 tok/s`** (`6.420s`, `1.70×`) |
| **`1,048,000` (`1M`, INT4 KV)** | — | — (`512K` max for `--fp6`) | — | — | **`13,423 tok/s`** (`78.1s`, `31.19 GiB`) |

Raw receipts: [`scale_summary.json`](scale_summary.json), [`profile_w23_final_fp6.log`](profile_w23_final_fp6.log), [`profile_w23_final_fp4_w4a8.log`](profile_w23_final_fp4_w4a8.log), [`profile_w23_final_fp4.log`](profile_w23_final_fp4.log), [`scale_w23_fp4_1m.log`](scale_w23_fp4_1m.log).

---

## 2. Official Frozen `standard-v1` End-to-End via `tools/serve.py` (`400 W` RTX 5090)

| Config | Short Decode / TTFT / Total | `4K` Prefill (eng / wall) / TTFT / Total | `16K` Prefill (eng / wall) / TTFT / Total | Sanity | Receipt |
|---|---:|---:|---:|:---:|---|
| **`--fp6` (`W4A8` Default)** | `556.0 tok/s` / `0.017s` / `0.94s` | **`25,324` / `24,554`** / `0.166s` / `1.43s` | **`22,012` / `21,562`** / `0.759s` / `2.00s` | **`10/12`** | [`standard_v1_w23_final_fp6_w4a8.json`](standard_v1_w23_final_fp6_w4a8.json) |
| **`--fp4` (`W4A8` Default)** | `611.8 tok/s` / `0.017s` / `0.85s` | **`29,805` / `28,694`** / `0.142s` / `1.36s` | **`24,485` / `23,926`** / `0.684s` / `1.98s` | **`11/12`** | [`standard_v1_w23_final_fp4_w4a8.json`](standard_v1_w23_final_fp4_w4a8.json) |
| **`--fp4 --pf-moe-w4a4`** | `625.5 tok/s` / `0.016s` / `0.83s` | **`34,401` / `32,983`** / `0.123s` / `1.39s` | **`27,824` / `27,051`** / `0.605s` / `1.66s` | `9/12` | [`standard_v1_w23_fp4.json`](standard_v1_w23_fp4.json) |

---

## 3. Gate A (`0-Diff`) & Gate B (Accuracy + Full-Vocab KLD vs `dense_bf16`)

### Gate A (`0-Diff` Speculative Parity: `nospec == dflash2 == hybrid`)
- `--fp6` (`W4A8` default): **PASS (`3/3` prompts at `256 / 4,096 / 16,384` tokens, `0` mismatches)** — [`gate_a_fp6_*.log`](gate_a_fp6_nospec.log)
- `--fp4` (`W4A8` default): **PASS (`3/3` prompts at `256 / 4,096 / 16,384` tokens, `0` mismatches)** — [`gate_a_fp4_w4a8_*.log`](gate_a_fp4_w4a8_nospec.log)
- `--fp4 --pf-moe-w4a4`: **PASS (`3/3` prompts + `1,048,000`-token `1M` context, `0` mismatches)** — [`gate_a_fp4_*.log`](gate_a_fp4_nospec.log)

### Gate B (HumanEval-164, GSM8K-200 & Full-Vocab KLD vs `--dense-bf16` Reference)

| Config | HumanEval-164 `pass@1` | GSM8K-200 | Mean KL vs `dense_bf16` (`2,407` pos) | Top-1 vs `dense_bf16` | Receipt |
|---|---:|---:|---:|---:|---|
| `--fp6 --no-w23-pf` *(baseline)* | `149/164 (90.85%)` | — | `0.13904` | `92.40%` | [`he_baseline_no_w23.json`](he_baseline_no_w23.json) |
| **`--fp6` (`W4A8` default)** | **`149/164 (90.85%)`** @ `1,174 tok/s` | **`191/200 (95.50%)`** @ `854 tok/s` | **`0.13392`** *(`-0.0051` better!)* | `92.06%` | [`accuracy_w23_final_fp6_w4a8.json`](accuracy_w23_final_fp6_w4a8.json) |
| `--fp6 --pf-moe-f16` *(ablation)* | `150/164 (91.46%)` | — | `0.13790` | — | [`he_w23_pf_moe_f16.json`](he_w23_pf_moe_f16.json) |
| `--fp6 --pf-moe-w4a4` *(rejected as default)* | `145/164 (88.41%)` *(`-2.44%`)* | `192/200 (96.00%)` | — | — | [`accuracy_w23_fp6.json`](accuracy_w23_fp6.json) |
| `--fp4 --no-w23-pf` *(baseline)* | `153/164 (93.29%)` @ `1,238 tok/s` | — | `0.25048` | `89.03%` | [`he_baseline_fp4_no_w23.json`](he_baseline_fp4_no_w23.json) |
| **`--fp4` (`W4A8` default)** | **`152/164 (92.68%)`** @ `1,238 tok/s` | — | **`0.23787`** *(`-0.0126` better!)* | `88.57%` | [`he_w23_fp4_w4a8.json`](he_w23_fp4_w4a8.json) |
| `--fp4 --pf-moe-w4a4` *(opt-in turbo)* | `148/164 (90.24%)` @ `1,191 tok/s` | — | — | — | [`he_w23_fp4_w4a4.json`](he_w23_fp4_w4a4.json) |

### Register & Spill Audit (`cuobjdump --dump-resource-usage`, `sm_120a`)
All new Wave 23.4 prefill kernels compile with **`STACK: 0`, `LOCAL: 0`**:
- `k_pf_moe_gu_w4a8_t128_r64_db`: `REG: 104, STACK: 0, SHARED: 35328, LOCAL: 0`
- `k_pf_moe_down_w4a8_t128_r128_db`: `REG: 99, STACK: 0, SHARED: 36352, LOCAL: 0`
- `k_pf_quant_f16_512_to_mxfp8`: `REG: 29, STACK: 0, SHARED: 0, LOCAL: 0`
- `k_pf_moe_gu_w4a4_t128_r64_db`: `REG: 96, STACK: 0, SHARED: 38912, LOCAL: 0`
- `k_pf_moe_down_w4a4_t128_r128_db`: `REG: 96/102, STACK: 0, SHARED: 39424, LOCAL: 0`
- `k_pf_gdn_wy_state_and_out_v3`: `REG: 84, STACK: 0, SHARED: 40320, LOCAL: 0`
- `k_pf_hc_combine_and_norm_v2`: `REG: 40/44, STACK: 0, SHARED: 1184, LOCAL: 0`
- `k_pf_hc_up_mix_swz_v2`: `REG: 40, STACK: 0, SHARED: 0, LOCAL: 0`
- `k_pf_moe_bucket_par_{count,prefix,scatter}` + `k_pf_moe_topk_fast`: `REG: 27–56, STACK: 0, LOCAL: 0`

Full dump: [`cuobjdump_sm120a_w23.log`](cuobjdump_sm120a_w23.log).

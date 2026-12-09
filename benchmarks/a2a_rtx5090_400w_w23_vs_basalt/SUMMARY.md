# Same-Card RTX 5090 (400 W Cap): `Basalt v0.7.2` (`NVFP4`) vs `qwen4_fast` Wave 23.4 (`sm_120a`)

All four server runs below were executed back-to-back on the **exact same physical host and GPU** (`hw_info.txt`):

- **GPU:** `NVIDIA GeForce RTX 5090` (`32,607 MiB`, driver `580.173.02`, **`400.00 W` host power cap** vs `575.00 W` stock TDP)
- **Host CPU / RAM:** `AMD EPYC 9554` (256 threads, `1.1 TiB` RAM)
- **CUDA:** `13.0` (`V13.0.88`)
- **Context & Serving:** `65,536` max context on localhost `127.0.0.1:8080`, identical `standard-v1` manifest (`e75eff8b9fee...`), identical 16-prompt cold suite (`tools/bench_a2a_strata.py`), and identical HTTP prefill scaling probe (`max_tokens=1`, `~4.6K → ~63.4K` prompt tokens).
- **Configs:**
  - **`Basalt v0.7.2` (`NVFP4`):** `resident-experts kv=int8 ple-io=ram ctx=65536 spec=8` (`19.1 GiB` GPU weights, `10.7 GiB` PLE in RAM; idle `21,378 MiB = 20.9 GiB`).
  - **`qwen4_fast --fp4` (Wave 23.4 default `W4A8`):** `sm_120a` `--mode hybrid --kv fp8 --max-seq 65536 --fp4` (`23.04 GB` trunk + `1.05 GB` DFlash2 in VRAM, `20.48 GB` FP8 PLE in UVA RAM; idle `27,140 MiB = 26.5 GiB`).
  - **`qwen4_fast --fp4 --pf-moe-w4a4` (Wave 23.4 opt-in turbo):** same `--fp4` build with `--pf-moe-w4a4` `NVFP4-TC` MoE prefill (idle `27,140 MiB = 26.5 GiB`).
  - **`qwen4_fast --fp6` (Wave 23.4 default `W4A8` + exact BF16 `lm_head`):** `sm_120a` `--mode hybrid --kv fp8 --max-seq 65536 --fp6` (idle `27,750 MiB = 27.1 GiB`).

> **Power-cap disclosure:** This host enforces a `400.00 W` TDP limit (`-30%` below stock `575 W`). Both engines ran under the exact same `400 W` cap on the same card; no numbers are extrapolated to `575 W`.

---

## 1. Official `standard-v1` (`reasoning_effort=xhigh`, `temp=1.0`)

Client-observed medians (engine-reported prefill in parens):

| Metric | `Basalt v0.7.2` (`NVFP4`) | `qwen4_fast --fp4` (`W4A8` Default) | `qwen4_fast --fp4 --pf-moe-w4a4` (Turbo) | `qwen4_fast --fp6` (`W4A8` + BF16 Head) |
|---|---:|---:|---:|---:|
| **Short Decode** | `513.9 tok/s` | **`655.6 tok/s`** (**`+27.6%`**) | **`625.2 tok/s`** (`+21.7%`) | **`570.5 tok/s`** (`+11.0%`) |
| **Short TTFT** | `0.159 s` | **`0.022 s`** (**`7.2×`**) | **`0.020 s`** (**`8.0×`**) | **`0.021 s`** (`7.6×`) |
| **Short Total Wall** | `1.15 s` | **`0.80 s`** (**`-30.4%`**) | **`0.84 s`** (`-27.0%`) | **`0.92 s`** (`-20.0%`) |
| **4K Decode** | **`529.0 tok/s`** | `421.8 tok/s` | `410.3 tok/s` | `378.8 tok/s` |
| **4K Prefill (Client / Eng)** | `28,219` (`30,081`) | `27,134` (`28,649`, `-3.8%`) | **`30,674`** (**`32,763`**, **`+8.7%`**) | `25,441` (`26,761`) |
| **4K Total Wall** | **`1.11 s`** | `1.36 s` | `1.38 s` | `1.51 s` |
| **16K Decode** | **`502.4 tok/s`** | `422.5 tok/s` | `427.1 tok/s` | `377.6 tok/s` |
| **16K Prefill (Client / Eng)** | **`31,933`** (**`32,755`**) | `23,493` (`24,270`, `-26.4%`) | `26,109` (`27,093`, `-18.2%`) | `22,236` (`22,890`) |
| **16K Total Wall** | **`1.53 s`** | `1.91 s` | `1.82 s` | `2.09 s` |
| **Sanity Checks** | `9/12` | **`10/12`** | **`10/12`** | **`10/12`** |

---

## 2. Cold 16-Prompt Suite (`micro` overall, `tok/s`)

| Mode / Slice | `Basalt v0.7.2` (`NVFP4`) | `qwen4_fast --fp4` (`W4A8`) | `qwen4_fast --fp4 --pf-moe-w4a4` | `qwen4_fast --fp6` (`W4A8`) |
|---|---:|---:|---:|---:|
| **Greedy Overall (micro / macro)** | **`713.1` / `765.3`** | `655.2` / `708.6` | `638.6` / `696.1` | `633.8` / `684.0` |
| **Greedy E2E Overall** | **`566.5`** | `528.0` (`-6.8%`) | `527.3` (`-6.9%`) | `509.1` |
| **Greedy Prose / Code / JSON** | **`516.5` / `715.9` / `904.4`** | `472.0` / `695.3` / `876.8` | `442.8` / `683.5` / `894.1` | `464.4` / `659.0` / `861.7` |
| **Greedy Edit** | `1,036.5` | **`1,038.5`** (`+0.2%`) | `1,016.5` | `971.0` |
| **Greedy Long 8K / 16K Decode** | **`801.6` / `768.3`** | `652.6` / `648.5` | `655.0` / `647.7` | `604.5` / `661.2` |
| **Greedy Long 8K / 16K Prefill** | **`30,335` / `28,030`** | `25,042` / `22,572` | `28,271` / `25,032` | `23,569` / `21,336` |
| **Sample Overall (micro / macro)** | **`669.5` / `712.8`** | `634.9` / `698.5` | `631.3` / `694.1` | `598.6` / `652.3` |
| **Sample E2E Overall** | **`539.9`** | `515.5` (`-4.5%`) | `523.0` (`-3.1%`) | `485.9` |
| **Sample Prose / Code / JSON** | **`502.2` / `658.2`** / `917.0` | `450.9` / `635.3` / **`938.6`** | `449.0` / `639.9` / `844.3` | `421.7` / `639.6` / `824.8` |
| **Sample Edit** | `968.5` | **`1,163.5`** (**`+20.1%`**) | **`1,163.8`** (**`+20.2%`**) | **`979.9`** (`+1.2%`) |
| **Sample Long 8K / 16K Decode** | **`740.4` / `661.3`** | `638.3` / `605.8` | `689.9` / `576.4` | `603.3` / `587.6` |
| **Sample Long 8K / 16K Prefill** | **`31,218` / `28,302`** | `25,065` / `22,570` | `28,290` / `25,066` | `23,525` / `21,269` |

---

## 3. HTTP Prefill Scaling (`max_tokens=1`, End-to-End Client Wall Time)

| Prompt Length | `Basalt v0.7.2` (`NVFP4`) | `qwen4_fast --fp4` (`W4A8`) | `qwen4_fast --fp4 --pf-moe-w4a4` | `qwen4_fast --fp6` (`W4A8`) |
|---:|---:|---:|---:|---:|
| **`~4.6K`** (`4,652` / `4,651` tok) | **`31,988 tok/s`** (`0.145s`) | `24,020 tok/s` (`0.194s`) | `26,510 tok/s` (`0.175s`) | `23,525 tok/s` (`0.198s`) |
| **`~9.3K`** (`9,261` / `9,260` tok) | **`32,484 tok/s`** (`0.285s`) | `25,740 tok/s` (`0.360s`) | `28,812 tok/s` (`0.321s`) | `24,095 tok/s` (`0.384s`) |
| **`~18.5K`** (`18,477` / `18,476` tok) | **`31,023 tok/s`** (`0.596s`) | `22,544 tok/s` (`0.820s`) | `24,786 tok/s` (`0.745s`) | `21,310 tok/s` (`0.867s`) |
| **`~36.9K`** (`36,909` / `36,908` tok) | **`29,361 tok/s`** (`1.257s`) | `19,550 tok/s` (`1.888s`) | `21,103 tok/s` (`1.749s`) | `18,501 tok/s` (`1.995s`) |
| **`~63.4K`** (`63,405` / `63,404` tok) | **`28,831 tok/s`** (`2.199s`) | `17,940 tok/s` (`3.534s`) | `19,438 tok/s` (`3.262s`) | `17,154 tok/s` (`3.696s`) |
| **Idle Server VRAM** | **`20.9 GiB`** (`21,378 MiB`) | `26.5 GiB` (`27,140 MiB`) | `26.5 GiB` (`27,140 MiB`) | `27.1 GiB` (`27,750 MiB`) |

---

## 4. Honest Takeaway

- **Where `qwen4_fast` Wave 23.4 leads on the same `400 W` RTX 5090:** `standard-v1` short decode (**`655.6`** vs `513.9 tok/s`, **`+27.6%`**), short TTFT (**`20–22 ms`** vs `159 ms`, **`7.2×–8.0×`** faster) & short wall time (**`0.80s`** vs `1.15s`, **`-30.4%`**), `standard-v1` 4K prefill with opt-in `--pf-moe-w4a4` (**`30,674`** vs `28,219 tok/s`, **`+8.7%`**), sampled code-edit decode (**`1,163.5–1,163.8`** vs `968.5 tok/s`, **`+20.1%`**), sampled JSON (**`938.6`** vs `917.0 tok/s`), and `standard-v1` sanity (**`10/12`** across all three modes vs `9/12`), plus cross-generation `8–48 GB` NVIDIA (`sm_80..sm_120a`) + Apple Silicon Metal 3.1 support.
- **Where `Basalt v0.7.2` (`NVFP4`) leads on the same `400 W` RTX 5090:** overall 16-prompt decode (`713.1 / 669.5` vs `655.2 / 634.9 tok/s`; E2E `566.5 / 539.9` vs `528.0 / 523.0`), `16K–63K` prefill (`31.9K–28.8K` vs `26.1K–19.4K tok/s`), `standard-v1` 4K/16K decode (`529.0 / 502.4` vs `421.8 / 427.1`), and lower idle VRAM (`20.9 GiB` vs `26.5–27.1 GiB`).

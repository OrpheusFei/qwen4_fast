#!/usr/bin/env bash
# Fast, resumable one-command deploy for qwen4_fast (Linux CUDA + macOS Apple Silicon Metal).
# Flow:
#   1. Instant hardware/RAM/VRAM & shared-cache preflight (zero double-downloads across clones).
#   2. Up-front interactive choices (~8s): client/harness, project folder, CLI install, phone QR.
#   3. Isolated lightweight venv (tokenizers + jinja2 only; zero PyTorch / global pip pollution)
#      + fast prebuilt release binary (1-2s; --build-from-source available).
#   4. Aggregate GB / MB/s / ETA resumable weight download (~/.qwen4_fast/models shared cache).
#   5. Straight into warm server daemon + chosen coding harness (installs Day-2 `qwen4` CLI!).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

HF_REPO="${QWEN4_HF_REPO:-chenwainuo/Qwen4-35B-A3B-qwen4_fast}"
MODELS_DIR="${QWEN4_MODELS_DIR:-}"
TRACK="auto"
SKIP_RUN=0
RUN_BENCH=0
SERVE=0
SERVE_HOST="127.0.0.1"
SERVE_PORT="8080"
PREC_FLAG="--fp6"
HARNESS="auto"
PROJECT_NAME=""
PHONE=0
BUILD_FROM_SOURCE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models-dir)        MODELS_DIR="$2"; shift 2 ;;
    --repo)              HF_REPO="$2"; shift 2 ;;
    --track)             TRACK="$2"; shift 2 ;;
    --fp4)               PREC_FLAG="--fp4"; shift ;;
    --fp6)               PREC_FLAG="--fp6"; shift ;;
    --skip-run)          SKIP_RUN=1; shift ;;
    --bench)             RUN_BENCH=1; shift ;;
    --serve)             SERVE=1; shift ;;
    --harness)           HARNESS="$2"; SERVE=1; shift 2 ;;
    --project)           PROJECT_NAME="$2"; SERVE=1; shift 2 ;;
    --phone|--lan)       PHONE=1; SERVE=1; shift ;;
    --host)              SERVE_HOST="$2"; shift 2 ;;
    --port)              SERVE_PORT="$2"; shift 2 ;;
    --build-from-source) BUILD_FROM_SOURCE=1; shift ;;
    -h|--help)
      cat <<'EOF'
Usage: bash deploy.sh [options]
  --serve                 Launch local server + interactive harness & project scaffolder (skips 3-min bench)
  --harness <name>        opencode (recommended) | browser | api
  --project <name>        Create/open project folder (sibling ../<name> or absolute path)
  --phone / --lan         Enable Tailscale/LAN phone access with Bearer token + terminal QR code
  --models-dir <dir>      Override shared weight cache (default: auto-reuse or ~/.qwen4_fast/models)
  --track <t>             auto|nvfp4|iq3_xxs
  --fp6 | --fp4           Blackwell precision preset (default: --fp6)
  --bench                 Run full 0-diff parity + step profile benchmark
  --skip-run              Install binary & weights only
  --build-from-source     Compile C++/CUDA/Metal locally instead of using prebuilt GitHub Release
  --host / --port         Server bind host & port (default: 127.0.0.1:8080)
EOF
      exit 0 ;;
    *) echo "Unknown arg: $1 (try --help)" >&2; exit 1 ;;
  esac
done

echo ""
echo "=== qwen4_fast Setup ==="

# ----------------------------------------------------------------------------
# Helper: Isolated lightweight Python venv (tokenizers + jinja2 ONLY; no transformers/PyTorch!)
# ----------------------------------------------------------------------------
setup_python_env() {
  local sys_py="python3"
  if ! command -v "${sys_py}" >/dev/null 2>&1; then
    echo "ERROR: python3 is required. Please install Python 3.9+ first." >&2
    exit 1
  fi
  # Reuse repo .venv if already populated, else create ~/.qwen4_fast/venv
  local venv_dir="${HOME}/.qwen4_fast/venv"
  if [[ -x "./.venv/bin/python" ]] && "./.venv/bin/python" -c "import tokenizers, jinja2, huggingface_hub, hf_xet" 2>/dev/null; then
    PY_BIN="./.venv/bin/python"
    return 0
  fi
  if [[ -x "${venv_dir}/bin/python" ]] && "${venv_dir}/bin/python" -c "import tokenizers, jinja2, huggingface_hub, hf_xet" 2>/dev/null; then
    PY_BIN="${venv_dir}/bin/python"
    return 0
  fi
  # If system python already has all packages, use it directly with zero pip wait
  if "${sys_py}" -c "import tokenizers, jinja2, huggingface_hub, hf_xet" 2>/dev/null; then
    PY_BIN="${sys_py}"
    return 0
  fi
  mkdir -p "${HOME}/.qwen4_fast"
  if "${sys_py}" -m venv "${venv_dir}" 2>/dev/null && [[ -x "${venv_dir}/bin/python" ]]; then
    PY_BIN="${venv_dir}/bin/python"
    echo "  Installing lightweight tokenizer + fast Xet download deps into ${venv_dir} (no PyTorch)..."
    "${PY_BIN}" -m pip install -q --prefer-binary tokenizers jinja2 huggingface_hub hf-xet
  else
    PY_BIN="${sys_py}"
    echo "  Installing lightweight tokenizer + fast Xet download deps (no PyTorch)..."
    "${PY_BIN}" -m pip install -q --prefer-binary --user tokenizers jinja2 huggingface_hub hf-xet 2>/dev/null || \
      "${PY_BIN}" -m pip install -q --prefer-binary --break-system-packages tokenizers jinja2 huggingface_hub hf-xet 2>/dev/null || \
      "${PY_BIN}" -m pip install -q --prefer-binary tokenizers jinja2 huggingface_hub hf-xet
  fi
}

# ----------------------------------------------------------------------------
# Platform Detection (Apple Silicon Metal vs NVIDIA CUDA)
# ----------------------------------------------------------------------------
IS_MAC_ARM=0
if [[ "$(uname -s)" == "Darwin" ]] && { [[ "$(uname -m)" == "arm64" ]] || [[ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" == "1" ]]; }; then
  IS_MAC_ARM=1
  CHIP_NAME=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "Apple Silicon")
  MEM_BYTES=$(sysctl -n hw.memsize 2>/dev/null || echo 17179869184)
  MEM_GB=$(( MEM_BYTES / 1073741824 ))
  echo "  Device : ${CHIP_NAME} (${MEM_GB} GiB Unified Memory · Metal 3.1)"
  if (( MEM_GB < 16 )); then
    echo "ERROR: Qwen4-35B-A3B requires at least 16 GiB Unified Memory (detected ${MEM_GB} GiB)." >&2
    exit 1
  fi
  TRACK="iq3_xxs"
  SERVE_TRACK="metal"
  if (( MEM_GB >= 32 )); then
    KV_MODE="bf16"; MAX_SEQ=65536
  elif (( MEM_GB >= 24 )); then
    KV_MODE="int8"; MAX_SEQ=65536
  else
    KV_MODE="int8"; MAX_SEQ=16384
  fi
else
  export PATH="/usr/local/cuda/bin:${PATH}"
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found. An NVIDIA CUDA GPU (12 GB+ VRAM) or Apple Silicon Mac (16 GB+) is required." >&2
    exit 1
  fi
  # Respect CUDA_VISIBLE_DEVICES; otherwise pick the highest-VRAM NVIDIA GPU
  GPU_INFO=$(python3 - <<'PY'
import os, subprocess
lines = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
    text=True
).strip().splitlines()
gpus = []
for ln in lines:
    p = [x.strip() for x in ln.split(",")]
    if len(p) >= 4:
        gpus.append((p[0], p[1], int(float(p[2])), p[3]))
cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
pick = None
if cvd and cvd not in ("all", "-1"):
    fid = cvd.split(",")[0].strip()
    pick = next((g for g in gpus if g[0] == fid), None)
if pick is None:
    pick = max(gpus, key=lambda g: (g[2], float(g[3])))
print(f"{pick[0]}|{pick[1]}|{pick[2]}|{pick[3]}")
PY
  )
  IFS='|' read -r GPU_IDX GPU_NAME VRAM_MB CC_RAW <<< "${GPU_INFO}"
  CC_MAJOR=${CC_RAW%%.*}
  CC_MINOR=${CC_RAW#*.}
  SM_NUM="${CC_MAJOR}${CC_MINOR}"
  if [[ -z "${CUDA_VISIBLE_DEVICES:-}" && "${GPU_IDX}" != "0" ]]; then
    export CUDA_VISIBLE_DEVICES="${GPU_IDX}"
  fi
  echo "  Device : ${GPU_NAME} (${VRAM_MB} MiB VRAM · sm_${SM_NUM})"
  if (( VRAM_MB < 11000 )); then
    echo "ERROR: Qwen4-35B-A3B requires at least 12 GB VRAM (detected ${VRAM_MB} MiB on ${GPU_NAME})." >&2
    exit 1
  fi
  if [[ "$TRACK" == "auto" ]]; then
    if (( CC_MAJOR >= 12 && VRAM_MB >= 28000 )); then
      TRACK="nvfp4"
    else
      TRACK="iq3_xxs"
    fi
  fi
  SERVE_TRACK="${TRACK}"
fi

# Resolve shared models directory immediately (auto-reuses existing ./models or ~/.qwen4_fast/models!)
RESOLVE_ARGS=(--track "${TRACK}" --resolve-only)
[[ -n "${MODELS_DIR}" ]] && RESOLVE_ARGS+=(--models-dir "${MODELS_DIR}")
RES_JSON=$(python3 tools/download_weights.py "${RESOLVE_ARGS[@]}")
MODELS_DIR=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["models_dir"])' "${RES_JSON}")
ALREADY_CACHED=$(python3 -c 'import json,sys; print("1" if json.loads(sys.argv[1])["cached"] else "0")' "${RES_JSON}")
if [[ "${ALREADY_CACHED}" == "1" ]]; then
  echo "  Track  : ${TRACK} · Cache: ${MODELS_DIR} (already downloaded ✓)"
else
  echo "  Track  : ${TRACK} · Cache: ${MODELS_DIR} (shared across all projects)"
fi

# ----------------------------------------------------------------------------
# Step 1 (Up Front ~8s!): Collect client/project/phone choices & install CLI tool FIRST!
# ----------------------------------------------------------------------------
CHOICES_FILE=""
if (( SERVE == 1 )); then
  mkdir -p "${HOME}/.qwen4_fast"
  CHOICES_FILE="${HOME}/.qwen4_fast/pending_choices.json"
  COLLECT_ARGS=(--collect-choices "${CHOICES_FILE}" --harness "${HARNESS}")
  [[ -n "${PROJECT_NAME}" ]] && COLLECT_ARGS+=(--project "${PROJECT_NAME}")
  (( PHONE == 1 )) && COLLECT_ARGS+=(--phone)
  python3 tools/scaffold.py "${COLLECT_ARGS[@]}"
fi

# ----------------------------------------------------------------------------
# Step 2: Lightweight Python deps + Fast Prebuilt Binary (1-2s; fallback to source build)
# ----------------------------------------------------------------------------
echo ""
echo "[1/3] Setting up lightweight Python runtime & native engine binary..."
setup_python_env

if (( IS_MAC_ARM == 1 )); then
  if [[ ! -x ./qwen4_fast_metal || "${BUILD_FROM_SOURCE}" == "1" ]]; then
    GOT_BIN=0
    if (( BUILD_FROM_SOURCE == 0 )); then
      echo "  Fetching prebuilt macOS arm64 Metal 3.1 binary (133 KiB)..."
      if curl -fsSL "https://github.com/chenwainuo/qwen4_fast/releases/latest/download/qwen4_fast-macos-arm64.tar.gz" | tar -xzf - 2>/dev/null && [[ -x ./qwen4_fast_metal ]]; then
        GOT_BIN=1
        echo "  ✓ Ready: ./qwen4_fast_metal (prebuilt)"
      fi
    fi
    if (( GOT_BIN == 0 )); then
      if xcode-select -p >/dev/null 2>&1; then
        echo "  Compiling native arm64 Metal 3.1 engine (qwen4_fast_metal)..."
        make -f Makefile.metal
      else
        echo "ERROR: Prebuilt binary unavailable and Xcode Command Line Tools not installed." >&2
        echo "  Run: xcode-select --install" >&2
        exit 1
      fi
    fi
  else
    echo "  ✓ Reusing existing ./qwen4_fast_metal"
  fi
else
  TARGET_BIN="qwen4_fast_iq"
  [[ "${TRACK}" == "nvfp4" ]] && TARGET_BIN="qwen4_fast"
  if [[ ! -x "./${TARGET_BIN}" || "${BUILD_FROM_SOURCE}" == "1" ]]; then
    GOT_BIN=0
    if (( BUILD_FROM_SOURCE == 0 )) && [[ "$(uname -m)" == "x86_64" ]]; then
      echo "  Fetching prebuilt Linux CUDA fatbin (${TARGET_BIN}, 12 MiB)..."
      if curl -fsSL "https://github.com/chenwainuo/qwen4_fast/releases/latest/download/qwen4_fast-linux-x86_64.tar.gz" | tar -xzf - 2>/dev/null && [[ -x "./${TARGET_BIN}" ]]; then
        GOT_BIN=1
        echo "  ✓ Ready: ./${TARGET_BIN} (prebuilt multi-arch CUDA)"
        # Ensure libcublas.so.12 / libcudart.so.12 are resolvable even without system CUDA Toolkit
        if command -v ldd >/dev/null 2>&1 && ldd "./${TARGET_BIN}" 2>/dev/null | grep -q "libcublas.*not found"; then
          echo "  Installing lightweight CUDA runtime wheels (nvidia-cublas-cu12) into Python runtime..."
          "${PY_BIN}" -m pip install -q --prefer-binary nvidia-cublas-cu12 nvidia-cuda-runtime-cu12 2>/dev/null || true
        fi
      fi
    fi
    if (( GOT_BIN == 0 )); then
      if ! command -v nvcc >/dev/null 2>&1; then
        echo "ERROR: Prebuilt binary unavailable for $(uname -m) and nvcc not found. Install CUDA Toolkit 12.8+." >&2
        exit 1
      fi
      if [[ "${TRACK}" == "nvfp4" ]]; then
        echo "  Compiling qwen4_fast for Blackwell sm_120a..."
        nvcc -O3 -std=c++17 -gencode=arch=compute_120a,code=sm_120a --use_fast_math \
          -Xcompiler -fopenmp -lineinfo csrc/engine.cu -o qwen4_fast -lcudart
      else
        echo "  Compiling qwen4_fast_iq for sm_${SM_NUM}..."
        nvcc -O3 -std=c++17 --use_fast_math \
          -gencode "arch=compute_${SM_NUM},code=sm_${SM_NUM}" \
          csrc/engine_iq.cu -lcublas -o qwen4_fast_iq
      fi
    fi
  else
    echo "  ✓ Reusing existing ./${TARGET_BIN}"
  fi
fi

# ----------------------------------------------------------------------------
# Step 3: Zero-double-download resumable weights with aggregate GiB / MB/s / ETA!
# ----------------------------------------------------------------------------
echo ""
echo "[2/3] Checking & downloading pre-packed ${TRACK} weights..."
DL_ARGS=(--repo "${HF_REPO}" --track "${TRACK}" --models-dir "${MODELS_DIR}")
(( IS_MAC_ARM == 1 )) && DL_ARGS+=(--apple-silicon)
"${PY_BIN}" tools/download_weights.py "${DL_ARGS[@]}"
if (( IS_MAC_ARM == 1 )) && command -v tmutil >/dev/null 2>&1; then
  tmutil addexclusion "${MODELS_DIR}" 2>/dev/null || true
fi

# Install convenient Day-2 `qwen4` CLI command
"${PY_BIN}" tools/scaffold.py --install-shim >/dev/null 2>&1 || true

# ----------------------------------------------------------------------------
# Step 4: Launch chosen harness (when --serve) OR run live-streaming parity bench!
# ----------------------------------------------------------------------------
if (( SERVE == 1 )); then
  echo ""
  echo "[3/3] Booting local server & launching your selected client..."
  APPLY_ARGS=(
    --models-dir "${MODELS_DIR}"
    --track "${SERVE_TRACK}"
    "${PREC_FLAG}"
    --host "${SERVE_HOST}"
    --port "${SERVE_PORT}"
  )
  [[ -n "${CHOICES_FILE}" && -f "${CHOICES_FILE}" ]] && APPLY_ARGS+=(--apply-choices "${CHOICES_FILE}")
  exec "${PY_BIN}" tools/scaffold.py "${APPLY_ARGS[@]}"
fi

if (( SKIP_RUN == 0 || RUN_BENCH == 1 )); then
  echo ""
  echo "[3/3] Running verification benchmark (streaming live output)..."
  if (( IS_MAC_ARM == 1 )); then
    "${PY_BIN}" tools/bench_iq_3090_4070.py \
      --bin ./qwen4_fast_metal \
      --model "${MODELS_DIR}/iq3_xxs/qwen4_iq.q4iq" \
      --ple-gguf "${MODELS_DIR}/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf" \
      --dflash "${MODELS_DIR}/iq3_xxs/dflash2_q4.q4iq" \
      --expert-profile profiles/expert_profile_q4ep.bin \
      --tokenizer "${MODELS_DIR}/tokenizer-compat" \
      --mode both --max-seq "${MAX_SEQ}" --kv "${KV_MODE}" --profile-step
  elif [[ "${TRACK}" == "nvfp4" ]]; then
    ./qwen4_fast \
      --model "${MODELS_DIR}/nvfp4/qwen4_gpu.q4b" \
      --dflash "${MODELS_DIR}/nvfp4/dflash2.q4b" \
      --ple-dir "${MODELS_DIR}/nvfp4/ple_fp8" \
      "${PREC_FLAG}" --profile
    "${PY_BIN}" tools/eval_engine.py 256 --quick "${PREC_FLAG}" \
      --bin ./qwen4_fast \
      --tokenizer "${MODELS_DIR}/tokenizer-compat" \
      --model "${MODELS_DIR}/nvfp4/qwen4_gpu.q4b" \
      --dflash "${MODELS_DIR}/nvfp4/dflash2.q4b" \
      --ple-dir "${MODELS_DIR}/nvfp4/ple_fp8"
  else
    EXTRA_ARGS=()
    if (( VRAM_MB >= 22000 )); then
      KV_MODE="bf16"
    elif (( VRAM_MB >= 15000 )); then
      KV_MODE="int8"
    else
      KV_MODE="int8"
      EXTRA_ARGS=(--expert-profile profiles/expert_profile_q4ep.bin)
      echo "  12 GB tier detected: enabling hot-VRAM expert profile (11.63 GiB VRAM)."
    fi
    "${PY_BIN}" tools/bench_iq_3090_4070.py \
      --bin ./qwen4_fast_iq \
      --model "${MODELS_DIR}/iq3_xxs/qwen4_iq.q4iq" \
      --ple-gguf "${MODELS_DIR}/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf" \
      --dflash "${MODELS_DIR}/iq3_xxs/dflash2_q4.q4iq" \
      --tokenizer "${MODELS_DIR}/tokenizer-compat" \
      --mode both --max-seq 65536 --kv "${KV_MODE}" --profile-step \
      "${EXTRA_ARGS[@]}"
  fi
fi

echo ""
echo "=== Deploy complete! ==="
echo "Start coding (OpenCode / Browser Chat UI / Phone QR) anytime with:"
echo "  qwen4   (or: ${PY_BIN} tools/scaffold.py --models-dir \"${MODELS_DIR}\" --track \"${SERVE_TRACK}\" ${PREC_FLAG} --port ${SERVE_PORT})"

#!/usr/bin/env bash
# One-command deploy for qwen4_fast (RTX 5090 32 GB, RTX 3090 24 GB, RTX 4070 / 4070 Ti / 2000 Ada 12-16 GB).
# Auto-detects GPU arch & VRAM, downloads pre-packed weights from a single Hugging Face repo,
# compiles the native C++17/CUDA engine, and runs a quick 0-diff speed + parity check.
set -euo pipefail

HF_REPO="${QWEN4_HF_REPO:-chenwainuo/Qwen4-35B-A3B-qwen4_fast}"
MODELS_DIR="${QWEN4_MODELS_DIR:-./models}"
TRACK="auto"
SKIP_RUN=0
SERVE=0
SERVE_HOST="127.0.0.1"
SERVE_PORT="8080"
PREC_FLAG="--fp6"
HARNESS="auto"
PROJECT_NAME=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models-dir) MODELS_DIR="$2"; shift 2 ;;
    --repo)       HF_REPO="$2"; shift 2 ;;
    --track)      TRACK="$2"; shift 2 ;;
    --fp4)        PREC_FLAG="--fp4"; shift ;;
    --fp6)        PREC_FLAG="--fp6"; shift ;;
    --skip-run)   SKIP_RUN=1; shift ;;
    --serve)      SERVE=1; shift ;;
    --harness)    HARNESS="$2"; SERVE=1; shift 2 ;;
    --project)    PROJECT_NAME="$2"; SERVE=1; shift 2 ;;
    --host)       SERVE_HOST="$2"; shift 2 ;;
    --port)       SERVE_PORT="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: bash deploy.sh [--models-dir ./models] [--track auto|nvfp4|iq3_xxs] [--fp6|--fp4] [--skip-run] [--serve] [--harness auto|browser|opencode|pi|openclaude|api] [--project my-app] [--host 127.0.0.1] [--port 8080]"
      exit 0 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

echo "=== qwen4_fast one-shot deploy ==="

# Detect Apple Silicon macOS (works natively on arm64 and even under Rosetta shells via sysctl)
if [[ "$(uname -s)" == "Darwin" ]] && { [[ "$(uname -m)" == "arm64" ]] || [[ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" == "1" ]]; }; then
  CHIP_NAME=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "Apple Silicon")
  MEM_BYTES=$(sysctl -n hw.memsize 2>/dev/null || echo 17179869184)
  MEM_GB=$(( MEM_BYTES / 1073741824 ))
  echo "Detected Apple Silicon Mac: ${CHIP_NAME} (${MEM_GB} GiB Unified Memory)"
  echo "Selected weight track: iq3_xxs (from https://huggingface.co/${HF_REPO})"

  echo "[1/4] Checking Python tokenizer/HF dependencies..."
  PY_BIN="python3"
  if [[ -x "./.venv/bin/python" ]]; then
    PY_BIN="./.venv/bin/python"
  fi
  "${PY_BIN}" -c "import huggingface_hub, transformers, tokenizers" 2>/dev/null || \
    "${PY_BIN}" -m pip install -q --upgrade --break-system-packages huggingface_hub transformers tokenizers jinja2 2>/dev/null || \
    "${PY_BIN}" -m pip install -q --upgrade huggingface_hub transformers tokenizers jinja2

  echo "[2/4] Downloading pre-packed iq3_xxs weights + tokenizer from ${HF_REPO}..."
  mkdir -p "${MODELS_DIR}"
  "${PY_BIN}" - "${HF_REPO}" "${MODELS_DIR}" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, out_dir = sys.argv[1], sys.argv[2]
snapshot_download(
    repo_id=repo,
    allow_patterns=["iq3_xxs/*", "tokenizer-compat/*"],
    local_dir=out_dir,
)
print(f"Weights ready in {out_dir}/iq3_xxs", flush=True)
PY

  echo "[3/4] Installing native arm64 Metal 3.1 engine (qwen4_fast_metal)..."
  if command -v clang++ >/dev/null 2>&1; then
    make -f Makefile.metal
  elif [[ ! -x ./qwen4_fast_metal ]]; then
    echo "  Xcode Metal compiler not found — fetching prebuilt macOS arm64 binary from GitHub Releases..."
    curl -fsSL "https://github.com/chenwainuo/qwen4_fast/releases/latest/download/qwen4_fast-macos-arm64.tar.gz" | tar -xzf - || {
      echo "ERROR: Install Xcode Command Line Tools (`xcode-select --install`) or wait for GitHub Release build." >&2
      exit 1
    }
  fi

  if (( MEM_GB >= 32 )); then
    KV_MODE="bf16"
    MAX_SEQ=65536
  elif (( MEM_GB >= 24 )); then
    KV_MODE="int8"
    MAX_SEQ=65536
  else
    KV_MODE="int8"
    MAX_SEQ=16384
  fi

  if (( SKIP_RUN == 0 )); then
    echo "[4/4] Running Apple Silicon verification (${MAX_SEQ} ${KV_MODE} KV, 0-diff parity + step profile)..."
    "${PY_BIN}" tools/bench_iq_3090_4070.py \
      --bin ./qwen4_fast_metal \
      --model "${MODELS_DIR}/iq3_xxs/qwen4_iq.q4iq" \
      --ple-gguf "${MODELS_DIR}/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf" \
      --dflash "${MODELS_DIR}/iq3_xxs/dflash2_q4.q4iq" \
      --expert-profile profiles/expert_profile_q4ep.bin \
      --tokenizer "${MODELS_DIR}/tokenizer-compat" \
      --mode both --max-seq "${MAX_SEQ}" --kv "${KV_MODE}" --profile-step
  fi

  echo "=== Apple Silicon Metal deploy complete! ==="
  if (( SERVE == 1 )); then
    SCAFF_ARGS=(--models-dir "${MODELS_DIR}" --track metal --host "${SERVE_HOST}" --port "${SERVE_PORT}" --harness "${HARNESS}")
    [[ -n "${PROJECT_NAME}" ]] && SCAFF_ARGS+=(--project "${PROJECT_NAME}")
    exec "${PY_BIN}" tools/scaffold.py "${SCAFF_ARGS[@]}"
  else
    echo "Start coding (Browser Chat UI / OpenCode / Pi / OpenClaude + project scaffold) anytime with:"
    echo "  ${PY_BIN} tools/scaffold.py --models-dir \"${MODELS_DIR}\" --track metal --port ${SERVE_PORT}"
  fi
  exit 0
fi

export PATH="/usr/local/cuda/bin:${PATH}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. An NVIDIA CUDA GPU is required." >&2
  exit 1
fi
HAS_NVCC=0
if command -v nvcc >/dev/null 2>&1; then
  HAS_NVCC=1
fi

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | xargs)
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | xargs)
CC_RAW=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | xargs)
CC_MAJOR=${CC_RAW%%.*}
CC_MINOR=${CC_RAW#*.}
SM_NUM="${CC_MAJOR}${CC_MINOR}"

echo "Detected GPU: ${GPU_NAME} (${VRAM_MB} MiB VRAM, sm_${SM_NUM})"

if [[ "$TRACK" == "auto" ]]; then
  if (( CC_MAJOR >= 12 && VRAM_MB >= 28000 )); then
    TRACK="nvfp4"
  else
    TRACK="iq3_xxs"
  fi
fi
echo "Selected weight track: ${TRACK} (from https://huggingface.co/${HF_REPO})"

echo "[1/4] Installing lightweight Python dependencies (no PyTorch required)..."
python3 -c "import huggingface_hub, transformers, tokenizers, jinja2" 2>/dev/null || \
  python3 -m pip install -q --prefer-binary --upgrade --break-system-packages huggingface_hub transformers tokenizers jinja2 2>/dev/null || \
  python3 -m pip install -q --prefer-binary --upgrade huggingface_hub transformers tokenizers jinja2

echo "[2/4] Downloading pre-packed ${TRACK} weights + tokenizer from ${HF_REPO}..."
mkdir -p "${MODELS_DIR}"
python3 - "${HF_REPO}" "${TRACK}" "${MODELS_DIR}" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, track, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
snapshot_download(
    repo_id=repo,
    allow_patterns=[f"{track}/*", "tokenizer-compat/*"],
    local_dir=out_dir,
)
print(f"Weights ready in {out_dir}/{track}", flush=True)
PY

if [[ "$TRACK" == "nvfp4" ]]; then
  if (( HAS_NVCC == 1 )); then
    echo "[3/4] Compiling qwen4_fast for Blackwell sm_120a..."
    nvcc -O3 -std=c++17 -gencode=arch=compute_120a,code=sm_120a --use_fast_math \
      -Xcompiler -fopenmp -lineinfo \
      csrc/engine.cu -o qwen4_fast -lcudart
  elif [[ ! -x ./qwen4_fast ]]; then
    echo "[3/4] nvcc not found — fetching prebuilt Linux binary from GitHub Releases..."
    curl -fsSL "https://github.com/chenwainuo/qwen4_fast/releases/latest/download/qwen4_fast-linux-x86_64.tar.gz" | tar -xzf - || {
      echo "ERROR: nvcc not found and no prebuilt Linux release available yet. Install CUDA Toolkit 12.8+." >&2
      exit 1
    }
  fi

  if (( SKIP_RUN == 0 )); then
    echo "[4/4] Running RTX 5090 verification (${PREC_FLAG}, 0-diff parity + profile)..."
    ./qwen4_fast \
      --model "${MODELS_DIR}/nvfp4/qwen4_gpu.q4b" \
      --dflash "${MODELS_DIR}/nvfp4/dflash2.q4b" \
      --ple-dir "${MODELS_DIR}/nvfp4/ple_fp8" \
      "${PREC_FLAG}" --profile
    python3 tools/eval_engine.py 256 --quick "${PREC_FLAG}" \
      --bin ./qwen4_fast \
      --tokenizer "${MODELS_DIR}/tokenizer-compat" \
      --model "${MODELS_DIR}/nvfp4/qwen4_gpu.q4b" \
      --dflash "${MODELS_DIR}/nvfp4/dflash2.q4b" \
      --ple-dir "${MODELS_DIR}/nvfp4/ple_fp8"
  fi
else
  # Pick exact native SM for fast compile (supports sm_80, sm_86, sm_89, sm_90, sm_120)
  ARCH_CODE="sm_${SM_NUM}"
  COMPUTE_CODE="compute_${SM_NUM}"
  if (( HAS_NVCC == 1 )); then
    echo "[3/4] Compiling qwen4_fast_iq for ${ARCH_CODE}..."
    nvcc -O3 -std=c++17 --use_fast_math \
      -gencode "arch=${COMPUTE_CODE},code=${ARCH_CODE}" \
      csrc/engine_iq.cu -lcublas -o qwen4_fast_iq
  elif [[ ! -x ./qwen4_fast_iq ]]; then
    echo "[3/4] nvcc not found — fetching prebuilt Linux binary from GitHub Releases..."
    curl -fsSL "https://github.com/chenwainuo/qwen4_fast/releases/latest/download/qwen4_fast-linux-x86_64.tar.gz" | tar -xzf - || {
      echo "ERROR: nvcc not found and no prebuilt Linux release available yet. Install CUDA Toolkit 12.x+." >&2
      exit 1
    }
  fi

  if (( VRAM_MB >= 22000 )); then
    KV_MODE="bf16"
    EXTRA_ARGS=()
  elif (( VRAM_MB >= 15000 )); then
    KV_MODE="int8"
    EXTRA_ARGS=()
  else
    KV_MODE="int8"
    EXTRA_ARGS=(--expert-profile profiles/expert_profile_q4ep.bin)
    echo "12 GB tier detected: enabling hot-VRAM expert profile (profiles/expert_profile_q4ep.bin -> 11.63 GiB VRAM)."
  fi

  if (( SKIP_RUN == 0 )); then
    echo "[4/4] Running verification (64K ${KV_MODE} KV, 0-diff parity + step profile)..."
    python3 tools/bench_iq_3090_4070.py \
      --bin ./qwen4_fast_iq \
      --model "${MODELS_DIR}/iq3_xxs/qwen4_iq.q4iq" \
      --ple-gguf "${MODELS_DIR}/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf" \
      --dflash "${MODELS_DIR}/iq3_xxs/dflash2_q4.q4iq" \
      --tokenizer "${MODELS_DIR}/tokenizer-compat" \
      --mode both --max-seq 65536 --kv "${KV_MODE}" --profile-step \
      "${EXTRA_ARGS[@]}"
  fi
fi

echo "=== Deploy complete! ==="
if (( SERVE == 1 )); then
  SCAFF_ARGS=(--models-dir "${MODELS_DIR}" --track "${TRACK}" "${PREC_FLAG}" --host "${SERVE_HOST}" --port "${SERVE_PORT}" --harness "${HARNESS}")
  [[ -n "${PROJECT_NAME}" ]] && SCAFF_ARGS+=(--project "${PROJECT_NAME}")
  exec python3 tools/scaffold.py "${SCAFF_ARGS[@]}"
else
  echo "Start coding (Browser Chat UI / OpenCode / Pi / OpenClaude + project scaffold) anytime with:"
  echo "  python3 tools/scaffold.py --models-dir \"${MODELS_DIR}\" --track \"${TRACK}\" ${PREC_FLAG} --port ${SERVE_PORT}"
fi

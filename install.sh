#!/usr/bin/env bash
# qwen4_fast vision installer — venv bootstrap, model download, local build, serve.
#
#   bash install.sh [--serve] [extra serve.py args...]
#
# Linux (CUDA) and Windows (Git Bash + VS BuildTools + CUDA) are supported;
# macOS uses the separate Metal engine (make -f Makefile.metal).
# Python deps (pillow, tokenizers, jinja2) go into an in-tree venv (.venv),
# so the system Python site-packages is never touched.
# Env overrides: QWEN4_REPO_URL, QWEN4_DIR, QWEN4_MODELS_DIR, QWEN4_TRACK,
#               QWEN4_GENCODES, QWEN4_AVX2 (0/1), QWEN4_VISION_CPU (1 => CPU tower),
#               QWEN4_PORT, QWEN4_API_KEY, QWEN4_REBUILD (1), HF_ENDPOINT.
set -euo pipefail

SERVE=0
for a in "$@"; do [[ "$a" == "--serve" ]] && SERVE=1; done
FARGS=()
for a in "$@"; do [[ "$a" == "--serve" ]] || FARGS+=("$a"); done

main() {
  local os; os="$(uname -s)"
  local win=0
  case "$os" in
    Linux) ;;
    MINGW*|MSYS*|CYGWIN*) win=1 ;;
    Darwin*)
      echo "ERROR: macOS uses the Metal engine (make -f Makefile.metal); this CUDA" >&2
      echo "       engine (with the vision tower) does not run on Apple Silicon." >&2
      exit 1 ;;
    *) echo "ERROR: unsupported OS $os" >&2; exit 1 ;;
  esac

  command -v git >/dev/null 2>&1 || { echo "ERROR: git required" >&2; exit 1; }
  local PY0; PY0="$(command -v python3 || command -v python || true)"
  [[ -n "$PY0" ]] || { echo "ERROR: python3 required (base interpreter for the venv)" >&2; exit 1; }

  # ---- repo: use the checkout this script lives in, else clone ----
  local repo_url="${QWEN4_REPO_URL:-https://github.com/chenwainuo/qwen4_fast.git}"
  local install_dir="${QWEN4_DIR:-$HOME/qwen4_fast}"
  local here; here="$(cd "$(dirname "$0")" && pwd)"
  if [[ -f "$here/tools/serve.py" ]]; then
    install_dir="$here"
    echo "  Using existing checkout at $install_dir"
  elif [[ -d "${install_dir}/.git" ]]; then
    echo "  Updating $install_dir ..."
    git -C "$install_dir" pull --ff-only -q || true
  else
    echo "  Cloning $repo_url into $install_dir ..."
    git clone --depth 1 -q "$repo_url" "$install_dir"
  fi
  cd "$install_dir"

  # ---- in-tree venv with the runtime deps ----
  local VENV_PY=""
  if [[ -x ".venv/Scripts/python.exe" ]]; then VENV_PY=".venv/Scripts/python.exe"
  elif [[ -x ".venv/bin/python" ]]; then VENV_PY=".venv/bin/python"; fi
  if [[ -z "$VENV_PY" ]]; then
    echo "  Creating venv at $install_dir/.venv ..."
    "$PY0" -m venv .venv
    if [[ -x ".venv/Scripts/python.exe" ]]; then VENV_PY=".venv/Scripts/python.exe"; else VENV_PY=".venv/bin/python"; fi
  fi
  echo "  Installing runtime deps into venv (pillow tokenizers jinja2) ..."
  "$VENV_PY" -m pip install --quiet pillow tokenizers jinja2
  local PY="$VENV_PY"

  # ---- models ----
  local models_dir="${QWEN4_MODELS_DIR:-$HOME/.qwen4_fast/models}"
  local track="${QWEN4_TRACK:-ud_iq4_xs}"
  mkdir -p "$models_dir"
  echo "  Downloading weights (track=$track) into $models_dir ..."
  "$PY" tools/download_weights.py --track "$track" --models-dir "$models_dir"
  local mmproj="$models_dir/mmproj/mmproj-F16.gguf"
  if [[ ! -f "$mmproj" ]]; then
    mkdir -p "$models_dir/mmproj"
    echo "  Downloading vision tower mmproj-F16.gguf (~860 MB) ..."
    local hf="${HF_ENDPOINT:-https://huggingface.co}"
    curl -fsSL -L -o "$mmproj.part" "$hf/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-F16.gguf"
    mv "$mmproj.part" "$mmproj"
  else
    echo "  mmproj cached: $mmproj"
  fi

  local model_file ple_file dflash_file
  if [[ "$track" == "ud_iq4_xs" ]]; then
    model_file="$models_dir/ud_iq4_xs/qwen4_ud_iq4xs.q4iq"
  elif [[ "$track" == "nvfp4" ]]; then
    model_file="$models_dir/nvfp4/qwen4_gpu.q4b"
  else
    model_file="$models_dir/iq3_xxs/qwen4_iq.q4iq"
  fi
  ple_file="$models_dir/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf"
  dflash_file="$models_dir/iq3_xxs/dflash2_q4.q4iq"
  [[ -f "$model_file" && -f "$ple_file" && -f "$dflash_file" && -f "$mmproj" ]] || {
    echo "ERROR: model files missing under $models_dir" >&2; exit 1; }

  # ---- build flags ----
  local gen="-gencode arch=compute_86,code=sm_86"
  if [[ -n "${QWEN4_GENCODES:-}" ]]; then
    gen=""; for g in $QWEN4_GENCODES; do gen="$gen -gencode arch=compute_$g,code=sm_$g"; done
  elif command -v nvidia-smi >/dev/null 2>&1; then
    local cap; cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. ')"
    [[ -n "$cap" ]] && gen="-gencode arch=compute_$cap,code=sm_$cap"
  fi
  local avx=0
  case "${QWEN4_AVX2:-auto}" in
    0) avx=0 ;;
    1) avx=1 ;;
    *) if [[ "$win" == 1 ]]; then avx=1
       elif grep -q avx2 /proc/cpuinfo 2>/dev/null; then avx=1; fi ;;
  esac
  local xflags=""
  [[ "$avx" == 1 && "$win" == 1 ]] && xflags="-Xcompiler /arch:AVX2"
  [[ "$avx" == 1 && "$win" == 0 ]] && xflags="-mavx2"

  local exe="qwen4_fast_iq_vision"
  if [[ ! -f "$exe" || ! -f "$exe.exe" || "${QWEN4_REBUILD:-0}" == "1" ]]; then
    echo "  Building engine ($gen, ${xflags:-scalar}) ..."
    if [[ "$win" == 1 ]]; then
      local vc=""
      for p in "C:/Program Files (x86)/Microsoft Visual Studio/18/BuildTools/VC/Auxiliary/Build/vcvarsall.bat" \
               "C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvarsall.bat" \
               "C:/Program Files/Microsoft Visual Studio/18/Community/VC/Auxiliary/Build/vcvarsall.bat"; do
        [[ -f "$p" ]] && vc="$p" && break
      done
      [[ -n "$vc" ]] || { echo "ERROR: Visual Studio BuildTools not found" >&2; exit 1; }
      local nvcc="${CUDA_PATH:-C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA}/bin/nvcc.exe"
      [[ -f "$nvcc" ]] || { echo "ERROR: nvcc not found at $nvcc" >&2; exit 1; }
      cmd /c "call \"$vc\" x64 >nul 2>&1 && cd /d \"$(cygpath -w "$PWD")\" && \"$nvcc\" -O3 -std=c++17 --use_fast_math -Icsrc $gen $xflags csrc/engine_iq.cu -lcublas -o $exe.exe 2>&1" | tail -5
      [[ -f "$exe.exe" ]] || { echo "ERROR: build failed" >&2; exit 1; }
      exe="$exe.exe"
    else
      command -v nvcc >/dev/null 2>&1 || { echo "ERROR: nvcc (CUDA toolkit) required" >&2; exit 1; }
      nvcc -O3 -std=c++17 --use_fast_math -Icsrc $gen $xflags csrc/engine_iq.cu -lcublas -o "$exe" 2>&1 | tail -5
      [[ -f "$exe" ]] || { echo "ERROR: build failed" >&2; exit 1; }
    fi
  else
    echo "  Using prebuilt $exe (QWEN4_REBUILD=1 to force)"
  fi

  # ---- serve ----
  local port="${QWEN4_PORT:-8088}"
  local key="${QWEN4_API_KEY:-}"
  [[ -n "$key" ]] || { key="sk-qwen4-$(head -c8 /dev/urandom | od -An -tx1 | tr -d ' \n')"; echo "  Generated API key: $key"; }
  local vcpu=""
  [[ "${QWEN4_VISION_CPU:-0}" == "1" ]] && vcpu=" --vision-cpu"
  local m_exe m_model m_ple m_dflash m_mmproj
  if [[ "$win" == 1 ]]; then
    m_exe="$(cygpath -m "$PWD/$exe")"; m_model="$(cygpath -m "$model_file")"
    m_ple="$(cygpath -m "$ple_file")"; m_dflash="$(cygpath -m "$dflash_file")"; m_mmproj="$(cygpath -m "$mmproj")"
  else
    m_exe="$PWD/$exe"; m_model="$model_file"; m_ple="$ple_file"; m_dflash="$dflash_file"; m_mmproj="$mmproj"
  fi
  local ecmd="$m_exe --model $m_model --ple-gguf $m_ple --dflash $m_dflash --max-seq 524288 --kv int8 --kv-stream --kv-stream-slots 49152 --mmproj $m_mmproj$vcpu --serve-stdin"
  echo "  Serving on 0.0.0.0:$port (vision tower: $([[ -n "$vcpu" ]] && echo CPU || echo GPU))"
  exec "$PY" tools/serve.py --models-dir "$models_dir" --track "$track" \
    --host 0.0.0.0 --port "$port" --api-key "$key" --engine-cmd "$ecmd" ${FARGS[@]+"${FARGS[@]}"}
}

main
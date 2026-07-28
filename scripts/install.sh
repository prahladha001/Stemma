#!/usr/bin/env bash
# One-shot STEMMA install (handles gptqmodel's torch build-time requirement).
#   bash scripts/install.sh
#
# Optional overrides (rarely needed):
#   CUDA_HOME=/path/to/cuda bash scripts/install.sh
#   CUDA_MODULE=CUDA/12.6 bash scripts/install.sh
#   TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 bash scripts/install.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# Avoid probing unsupported login-node GPUs while compiling extensions.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"

ensure_cuda_home() {
  if [[ -n "${CUDA_HOME:-}" && -d "$CUDA_HOME" ]]; then
    echo "CUDA_HOME=$CUDA_HOME (preset)"
    return 0
  fi

  # HPC: Environment Modules (no-op on machines without `module`).
  if type module >/dev/null 2>&1; then
    if [[ -n "${CUDA_MODULE:-}" ]]; then
      module load "$CUDA_MODULE"
      echo "Loaded CUDA module: $CUDA_MODULE"
    else
      local candidate
      for candidate in \
          CUDA/12.6 CUDA/12.4 CUDA/12.2 CUDA/12.8 CUDA/13.0 \
          CUDA/11.8 cuda/12.6; do
        if module load "$candidate" 2>/dev/null; then
          echo "Loaded CUDA module: $candidate"
          break
        fi
      done
    fi
  fi

  if [[ -n "${CUDA_HOME:-}" && -d "$CUDA_HOME" ]]; then
    echo "CUDA_HOME=$CUDA_HOME"
    return 0
  fi

  if command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(cd "$(dirname "$(command -v nvcc)")/.." && pwd)"
    echo "CUDA_HOME=$CUDA_HOME (nvcc)"
    return 0
  fi

  if [[ -d /usr/local/cuda ]]; then
    export CUDA_HOME=/usr/local/cuda
    echo "CUDA_HOME=$CUDA_HOME"
    return 0
  fi

  # pip nvidia-* wheels shipped with recent torch builds (call after torch install)
  local from_pip
  from_pip="$(
    python - <<'PY' 2>/dev/null || true
from pathlib import Path
try:
    import nvidia.cuda_runtime as rt
    p = Path(rt.__file__).resolve().parent
    if (p / "include").is_dir():
        print(p)
except Exception:
    pass
PY
  )"
  if [[ -n "$from_pip" && -d "$from_pip" ]]; then
    export CUDA_HOME="$from_pip"
    echo "CUDA_HOME=$CUDA_HOME (pip nvidia.cuda_runtime)"
    return 0
  fi

  if [[ -n "${CONDA_PREFIX:-}" && -d "$CONDA_PREFIX" ]]; then
    export CUDA_HOME="$CONDA_PREFIX"
    echo "CUDA_HOME=$CUDA_HOME (conda env)"
    return 0
  fi

  echo "ERROR: could not set CUDA_HOME (needed to build gptqmodel)." >&2
  echo "  - Install a CUDA toolkit, or: export CUDA_HOME=/path/to/cuda" >&2
  echo "  - On HPC: module load CUDA/12.6" >&2
  echo "    or: CUDA_MODULE=CUDA/12.6 bash scripts/install.sh" >&2
  return 1
}

# Major.minor from nvcc / CUDA_HOME (e.g. 12.6). Empty if unknown.
detect_cuda_mm() {
  local mm=""
  if command -v nvcc >/dev/null 2>&1; then
    mm="$(nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9]\+\.[0-9]\+\).*/\1/p' | head -1)"
  fi
  if [[ -z "$mm" && -n "${CUDA_HOME:-}" && -f "${CUDA_HOME}/version.json" ]]; then
    mm="$(
      python - <<PY 2>/dev/null || true
import json
from pathlib import Path
p = Path("${CUDA_HOME}") / "version.json"
data = json.loads(p.read_text())
v = (data.get("cuda") or {}).get("version") or data.get("cuda_version") or ""
print(".".join(str(v).split(".")[:2]))
PY
    )"
  fi
  if [[ -z "$mm" && -n "${CUDA_HOME:-}" && -f "${CUDA_HOME}/version.txt" ]]; then
    mm="$(sed -n 's/.*CUDA Version \([0-9]\+\.[0-9]\+\).*/\1/p' "${CUDA_HOME}/version.txt" | head -1)"
  fi
  echo "$mm"
}

# Match torch wheels to the toolkit so gptqmodel's CUDAExtension check passes.
torch_index_for_cuda_mm() {
  local mm="$1"
  case "$mm" in
    13.*) echo "https://download.pytorch.org/whl/cu130" ;;
    12.8|12.9) echo "https://download.pytorch.org/whl/cu128" ;;
    12.6|12.7) echo "https://download.pytorch.org/whl/cu126" ;;
    12.4|12.5) echo "https://download.pytorch.org/whl/cu124" ;;
    12.1|12.2|12.3) echo "https://download.pytorch.org/whl/cu121" ;;
    11.*) echo "https://download.pytorch.org/whl/cu118" ;;
    *) echo "https://download.pytorch.org/whl/cu126" ;;  # common HPC default
  esac
}

install_torch() {
  local index=""
  if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
    index="$TORCH_INDEX_URL"
    echo "Using TORCH_INDEX_URL=$index"
  else
    local mm
    mm="$(detect_cuda_mm)"
    index="$(torch_index_for_cuda_mm "$mm")"
    if [[ -n "$mm" ]]; then
      echo "Detected CUDA $mm → torch index $index"
    else
      echo "CUDA version unknown → default torch index $index"
    fi
  fi
  # Drop a mismatched prior install (e.g. PyPI cu130 vs toolkit 12.6).
  pip uninstall -y torch torchvision 2>/dev/null || true
  pip install torch torchvision --index-url "$index"
}

echo "==> [1/3] resolve CUDA toolkit + install matching torch"
ensure_cuda_home || true
install_torch

echo "==> [2/3] gptqmodel==2.2.0 (--no-build-isolation)"
ensure_cuda_home
if [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
# setup.py imports torch; isolated builds fail without the env torch.
pip install --no-build-isolation "gptqmodel==2.2.0"

echo "==> [3/3] stemma (editable) + remaining deps"
pip install -e .

echo "ok: STEMMA installed"

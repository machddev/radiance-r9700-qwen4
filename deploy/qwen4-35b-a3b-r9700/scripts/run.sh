#!/usr/bin/env bash
# Launch 0ULP-optimized Qwen/Qwen4-35B-A3B on 2x AMD Radeon AI PRO R9700 (gfx1201, TP=2).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KIT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$KIT_DIR/../.." && pwd)"

RADIANCE_BUILD="${RADIANCE_BUILD:-$REPO_ROOT/build}"
BIN="$RADIANCE_BUILD/bin/radiance"
CONFIG="${CONFIG:-$KIT_DIR/configs/tp2.yaml}"
GPU_TUNE_SCRIPT="${GPU_TUNE_SCRIPT:-/usr/local/sbin/gpu-tune.sh}"

if [[ ! -x "$BIN" ]]; then
  echo "error: radiance binary not found at $BIN (build the repo first)" >&2
  exit 1
fi

export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1}"
export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0,1}"
export RADIANCE_HOME="$RADIANCE_BUILD/radiance_home"
export LD_LIBRARY_PATH="/opt/rocm/lib:${LD_LIBRARY_PATH:-}"

# Optional: re-apply R9700 OverDrive after radiance opens DRM fds
# (amdgpu resets live MCLK when the last DRM fd closes)
if [[ -x "$GPU_TUNE_SCRIPT" ]]; then
  (
    for _ in $(seq 1 90); do
      if curl -sf http://127.0.0.1:8012/health >/dev/null 2>&1; then
        sudo -n "$GPU_TUNE_SCRIPT" >/dev/null 2>&1 || true
        break
      fi
      sleep 1
    done
  ) &
fi

cd "$REPO_ROOT" && exec "$BIN" --config "$CONFIG" "$@"

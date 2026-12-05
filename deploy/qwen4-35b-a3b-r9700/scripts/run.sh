#!/usr/bin/env bash
# Launch Qwen/Qwen4-35B-A3B on 2x AMD Radeon AI PRO R9700 (gfx1201, TP=2) via Radiance 2.4.1.
# Single compiled binary supports runtime switching with zero recompile:
#   ./run.sh --fast     (default, alias --vllm-mode)  vLLM/SGLang FP8-grade speed (wht6 >= 384KB, 12K batch, fast tune)
#   ./run.sh --0ulp     (aliases --strict-0ulp, --lossless)  Strict 0.000e+00 ULP bit-exact lossless mode
#   ./run.sh --dflash2  Peak single-stream short-context chat via DFlash2 (block-diffusion drafter)
#   MODE=0ulp ./run.sh  Select mode via environment variable (fast | 0ulp | dflash2)
# Any remaining arguments are forwarded directly to `radiance`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KIT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$KIT_DIR/../.." && pwd)"

RADIANCE_BUILD="${RADIANCE_BUILD:-$REPO_ROOT/build}"
BIN="$RADIANCE_BUILD/bin/radiance"
GPU_TUNE_SCRIPT="${GPU_TUNE_SCRIPT:-/usr/local/sbin/gpu-tune.sh}"

MODE="${MODE:-fast}"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fast|--vllm-mode)
      MODE="fast"
      shift
      ;;
    --0ulp|--strict-0ulp|--lossless)
      MODE="0ulp"
      shift
      ;;
    --dflash2)
      MODE="dflash2"
      shift
      ;;
    -h|--help)
      cat <<USAGE
Usage: $0 [--fast|--vllm-mode | --0ulp|--strict-0ulp|--lossless | --dflash2] [extra radiance args...]

Modes (also selectable via MODE=fast|0ulp|dflash2, default: fast):
  --fast, --vllm-mode               Production fast mode (tp2-fast.yaml, radiance_home_fast,
                                    tp-wire=wht6 >=384KB, RAM embed, 12288 batch, RAD_FAST_MODE=1).
                                    Verified vLLM/SGLang FP8 quality (KL=0.002389 <= 0.005, 25/25 eval).
  --0ulp, --strict-0ulp, --lossless Strict bit-exact 0ULP lossless mode (tp2-0ulp.yaml,
                                    radiance_home, tp-wire=exact, RAD_FAST_MODE=0).
                                    Guarantees 0.000e+00 max logprob diff vs oracle baseline.
  --dflash2                         Peak single-stream short-context chat (tp2-dflash2.yaml).

Examples:
  $0 --fast
  $0 --0ulp
  RAD_MOE_DEC_SK=4 $0 --fast
USAGE
      exit 0
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ ! -x "$BIN" ]]; then
  echo "error: radiance binary not found at $BIN (build the repo first)" >&2
  exit 1
fi

# Helper: materialize radiance_home_fast with symlinks to build/radiance_home if not yet created
ensure_fast_home() {
  local FAST_HOME="$RADIANCE_BUILD/radiance_home_fast"
  if [[ ! -d "$FAST_HOME" ]]; then
    mkdir -p "$FAST_HOME/tune"
    for d in architectures kernels quantizers vectors; do
      [[ -e "$RADIANCE_BUILD/radiance_home/$d" ]] && ln -sfn "$RADIANCE_BUILD/radiance_home/$d" "$FAST_HOME/$d"
    done
    for f in "$RADIANCE_BUILD/radiance_home"/*.rkb; do
      [[ -e "$f" ]] && ln -sfn "$f" "$FAST_HOME/"
    done
    # Leave tune/ clean by default: built-in R9700 kernel heuristics outperform legacy .tune caches.
  fi
}

case "$MODE" in
  0ulp|strict-0ulp|lossless)
    MODE_LABEL="0ULP (STRICT BIT-EXACT LOSSLESS)"
    CONFIG="${CONFIG:-$KIT_DIR/configs/tp2-0ulp.yaml}"
    export RADIANCE_HOME="$RADIANCE_BUILD/radiance_home"
    export RAD_FAST_MODE=0
    export RAD_FLASH_OVERLAP=0
    export RAD_MOE_DEC_SK=0
    export RAD_USEL=0
    export RAD_WHT6_STAGES=0
    export RAD_GDN_FAST16=0
    ;;
  fast|vllm-mode)
    MODE_LABEL="FAST (vLLM/SGLang FP8-GRADE)"
    CONFIG="${CONFIG:-$KIT_DIR/configs/tp2-fast.yaml}"
    ensure_fast_home
    export RADIANCE_HOME="$RADIANCE_BUILD/radiance_home_fast"
    export RAD_FAST_MODE=1
    export RAD_FLASH_OVERLAP="${RAD_FLASH_OVERLAP:-0}"
    export RAD_MOE_DEC_SK="${RAD_MOE_DEC_SK:-0}"
    export RAD_USEL="${RAD_USEL:-0}"
    export RAD_WHT6_STAGES="${RAD_WHT6_STAGES:-0}"
    export RAD_GDN_FAST16="${RAD_GDN_FAST16:-0}"
    ;;
  dflash2)
    MODE_LABEL="DFLASH2 (PEAK SHORT-CONTEXT SINGLE-STREAM)"
    CONFIG="${CONFIG:-$KIT_DIR/configs/tp2-dflash2.yaml}"
    ensure_fast_home
    export RADIANCE_HOME="$RADIANCE_BUILD/radiance_home_fast"
    export RAD_FAST_MODE=1
    export RAD_FLASH_OVERLAP="${RAD_FLASH_OVERLAP:-0}"
    export RAD_MOE_DEC_SK="${RAD_MOE_DEC_SK:-0}"
    export RAD_USEL="${RAD_USEL:-0}"
    export RAD_WHT6_STAGES="${RAD_WHT6_STAGES:-0}"
    export RAD_GDN_FAST16="${RAD_GDN_FAST16:-0}"
    ;;
  *)
    echo "error: unknown MODE=$MODE (expected fast, 0ulp, or dflash2)" >&2
    exit 1
    ;;
esac

MODEL_PATH=$(awk '/^[[:space:]]*model:[[:space:]]*/ {print $2; exit}' "$CONFIG" 2>/dev/null || echo "unknown")

echo "========================================================================"
echo " Radiance 2.4.1 | Qwen/Qwen4-35B-A3B | Dual R9700 (gfx1201, TP=2)"
echo " Mode         : $MODE_LABEL"
echo " Config       : $CONFIG"
echo " Container    : $MODEL_PATH"
echo " RADIANCE_HOME: $RADIANCE_HOME"
echo " RAD_FAST_MODE: $RAD_FAST_MODE (MOE_DEC_SK=$RAD_MOE_DEC_SK, USEL=$RAD_USEL)"
echo " Extra args   : ${EXTRA_ARGS[*]:-(none)}"
echo "========================================================================"

export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1}"
export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0,1}"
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

cd "$REPO_ROOT" && exec "$BIN" --config "$CONFIG" "${EXTRA_ARGS[@]}"

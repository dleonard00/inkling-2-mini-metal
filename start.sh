#!/usr/bin/env bash
# Bare-Metal Metal 4.1 + NAX Engine for thinking-machines/Inkling-2-Mini (Single-Mac, Block-8 DSpark)
# Move 37 Round 3: Exact MetalArena Hints (-2.56 GiB wired GPU slabs) + Double-Buffered Magic-FP16 Q4 Half-NAX
# + Block-Shared DSpark Attn + Coalesced Multi-TG Markov RNN + Fused Split-QKV-RoPE + BR=2 Bayes-Optimal Tree
# + Direct-Device NAX (M>=33) + Zero-Spill BF16 GEMV (M=1..8) + Unpack-Once NVFP4/MXFP8 Grouped MoE + Batched c4 DSpark.
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

HOST="${HOST:-${INKLING_MINI_HOST:-0.0.0.0}}"
PORT="${PORT:-${INKLING_MINI_PORT:-8001}}"
MODEL_ID="${MODEL_ID:-${INKLING_MINI_MODEL_ID:-Inkling-2-Mini}}"
if [[ -n "${MODEL_DIR:-${INKLING_MINI_MODEL_DIR:-}}" ]]; then
  MODEL_DIR="${MODEL_DIR:-$INKLING_MINI_MODEL_DIR}"
elif [[ -d "$HOME/apps/ai/models/thinking-machines/Inkling-2-Mini" ]]; then
  MODEL_DIR="$HOME/apps/ai/models/thinking-machines/Inkling-2-Mini"
elif [[ -d "/Users/Shared/ai/models/thinking-machines/Inkling-2-Mini" ]]; then
  MODEL_DIR="/Users/Shared/ai/models/thinking-machines/Inkling-2-Mini"
else
  MODEL_DIR="$HOME/models/thinking-machines/Inkling-2-Mini"
fi
DRAFT_K="${DRAFT_K:-${INKLING_MINI_DRAFT_K:-7}}"
PEER_HOST="${PEER_HOST:-}"
PEER_DIR="${PEER_DIR:-$DIR}"
PEER_URL="${PEER_URL:-}"
EXTRA_ARGS=()

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_BIN="$PYTHON_BIN"
elif [[ -n "${INKLING_MINI_PYTHON:-}" ]]; then
  PYTHON_BIN="$INKLING_MINI_PYTHON"
elif [[ -x "${DIR}/.venv/bin/python" ]]; then
  PYTHON_BIN="${DIR}/.venv/bin/python"
else
  PYTHON_BIN="python3"
fi

usage() {
  cat <<EOF
Usage: $0 {start|run|stop|restart|status} [options]

Commands:
  start     Start the HTTP server in the background and wait for /health
  run       Run the HTTP server in the foreground
  stop      Stop the running HTTP server on PORT
  restart   Stop then start the HTTP server
  status    Check whether the HTTP server is responding on /health

Options:
  --host HOST             Bind host (default: $HOST)
  --port PORT             Bind port (default: $PORT)
  --model-dir PATH        Target model weights directory (default: $MODEL_DIR)
  --model-id NAME         Served OpenAI/Anthropic model ID (default: $MODEL_ID)
  --draft-k K             DSpark draft horizon K (default: $DRAFT_K)
  --no-dspark             Disable speculative decoding (pure AR)
  --dflash2-dir PATH      Explicit DFlash2 drafter directory (auto-detected if omitted)
  --no-dflash2            Force embedded DSpark instead of external DFlash2
  --bf16-head             Use BF16 DSpark draft head instead of Q4
  --no-bayes-pruner       Disable Bayes-optimal verify-depth pruner
  --q4-markov             Quantize DSpark Markov head to Q4
  --peer-host SSH_HOST    Forward start/stop/restart/status to a remote Mac via SSH
  --peer-dir REMOTE_DIR   Remote repo path when --peer-host is set (default: same path)
  --peer-url URL          Remote health URL for status when --peer-host is set
  -h, --help              Show this help message

Environment variables:
  MODEL_DIR / INKLING_MINI_MODEL_DIR, HOST / INKLING_MINI_HOST, PORT / INKLING_MINI_PORT,
  MODEL_ID / INKLING_MINI_MODEL_ID, DRAFT_K, PEER_HOST, PEER_DIR, PEER_URL,
  INK_MAX_TREE_BR, INK_MAX_TREE_B, INK_C4_MAX_M, INK_C8_MAX_M, INK_MOE_NAX_MIN_M, INK_TREE_PENALTY_MS
EOF
}

CMD=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    start|run|stop|restart|status)
      CMD="$1"; shift ;;
    bottom)
      shift ;;
    tops)
      PEER_HOST="tops-mac-studio"; shift ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --model-id) MODEL_ID="$2"; shift 2 ;;
    --draft-k) DRAFT_K="$2"; shift 2 ;;
    --no-dspark|--no-dflash2|--bf16-head|--no-bayes-pruner|--q4-markov)
      EXTRA_ARGS+=("$1"); shift ;;
    --dflash2-dir)
      EXTRA_ARGS+=("--dflash2-dir" "$2"); shift 2 ;;
    --peer-host) PEER_HOST="$2"; shift 2 ;;
    --peer-dir) PEER_DIR="$2"; shift 2 ;;
    --peer-url) PEER_URL="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$CMD" ]] || { usage >&2; exit 2; }

if [[ -n "$PEER_HOST" ]]; then
  case "$CMD" in
    start|stop|restart)
      REMOTE_ARGS=("$CMD" "--host" "$HOST" "--port" "$PORT" "--model-dir" "$MODEL_DIR" "--model-id" "$MODEL_ID" "--draft-k" "$DRAFT_K")
      if (( ${#EXTRA_ARGS[@]} )); then REMOTE_ARGS+=(${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}); fi
      exec ssh -o BatchMode=yes "$PEER_HOST" "'${PEER_DIR}/start.sh' $(printf '%q ' "${REMOTE_ARGS[@]}")"
      ;;
    status)
      if [[ -n "$PEER_URL" ]]; then
        curl -sf -m 3 "${PEER_URL%/}/health" >/dev/null 2>&1 && echo "running at ${PEER_URL}" || { echo "stopped at ${PEER_URL}"; exit 1; }
      else
        exec ssh -o BatchMode=yes "$PEER_HOST" "'${PEER_DIR}/start.sh' status --port $(printf '%q' "$PORT")"
      fi
      ;;
    run)
      echo "ERROR: 'run' (foreground) is only supported locally; omit --peer-host." >&2
      exit 2
      ;;
  esac
fi

LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/server-${PORT}.log"
PID_FILE="$LOG_DIR/server-${PORT}.pid"
URL="http://127.0.0.1:${PORT}"

METALLIB_PATH="$DIR/build/inkling2_mini.metallib"
ensure_built() {
  if [[ ! -f "$DIR/build/inkling2_mini.metallib" ]]; then
    if xcrun -sdk macosx --find metal >/dev/null 2>&1; then
      echo "Building inkling2_mini.metallib..."
      make -j8 metallib
    else
      METALLIB_PATH="$DIR/metal/kernels_inkling2.metal"
    fi
  fi
  if [[ "${INKLING_USE_PYTHON_SERVER:-0}" == "1" ]]; then
    if [[ ! -f "$DIR/build/libinkling2_mini_metal.dylib" ]]; then
      echo "Building libinkling2_mini_metal.dylib..."
      make -j8 dylib
    fi
  else
    if [[ ! -f "$DIR/build/inkling2-mini-http" ]]; then
      echo "Building inkling2-mini-http..."
      make -j8 http
    fi
  fi
}

url_ready() { curl -sf -m 3 "${URL}/health" >/dev/null 2>&1; }

cmd_start() {
  if url_ready; then
    echo "inkling-2-mini-metal already running at ${URL}"
    return 0
  fi
  ensure_built
  if [[ "${INKLING_USE_PYTHON_SERVER:-0}" == "1" ]]; then
    nohup caffeinate -dims "$PYTHON_BIN" "$DIR/server.py" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --model-id "$MODEL_ID" \
      --metallib "$METALLIB_PATH" \
      --draft-k "$DRAFT_K" \
      ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
      </dev/null >>"$LOG_FILE" 2>&1 &
  else
    nohup caffeinate -dims "$DIR/build/inkling2-mini-http" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --model-id "$MODEL_ID" \
      --repo-dir "$DIR" \
      --python "$PYTHON_BIN" \
      --metallib "$METALLIB_PATH" \
      --draft-k "$DRAFT_K" \
      ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
      </dev/null >>"$LOG_FILE" 2>&1 &
  fi
  echo $! >"$PID_FILE"
  for _ in $(seq 1 120); do
    if url_ready; then
      echo "inkling-2-mini-metal ready at ${URL}"
      return 0
    fi
    sleep 0.15
  done
  echo "ERROR: inkling-2-mini-metal did not become ready on ${URL}" >&2
  tail -n 30 "$LOG_FILE" >&2 || true
  return 1
}

cmd_run() {
  ensure_built
  if [[ "${INKLING_USE_PYTHON_SERVER:-0}" == "1" ]]; then
    exec "$PYTHON_BIN" "$DIR/server.py" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --model-id "$MODEL_ID" \
      --metallib "$METALLIB_PATH" \
      --draft-k "$DRAFT_K" \
      ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  else
    exec "$DIR/build/inkling2-mini-http" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --model-id "$MODEL_ID" \
      --repo-dir "$DIR" \
      --python "$PYTHON_BIN" \
      --metallib "$METALLIB_PATH" \
      --draft-k "$DRAFT_K" \
      ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  fi
}

cmd_stop() {
  if [[ -f "$PID_FILE" ]]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
    rm -f "$PID_FILE"
  fi
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill "$lp" 2>/dev/null || true
  done
  for _ in $(seq 1 20); do
    lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1 || break
    sleep 0.2
  done
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill -9 "$lp" 2>/dev/null || true
  done
  pkill -f "$DIR/tokenizer_helper.py" 2>/dev/null || true
}

case "$CMD" in
  start) cmd_start ;;
  run) cmd_run ;;
  stop) cmd_stop ;;
  restart) cmd_stop; cmd_start ;;
  status) url_ready && echo "running at ${URL}" || { echo "stopped on ${URL}"; exit 1; } ;;
esac

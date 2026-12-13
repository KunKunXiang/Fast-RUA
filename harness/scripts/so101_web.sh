#!/usr/bin/env bash
# Standardized launcher & service manager for the Fast-RUA SO-101 Web Chat UI.
#
# Usage:
#   bash harness/scripts/so101_web.sh start [options]     # Start in background (daemonized, logs to harness/logs/)
#   bash harness/scripts/so101_web.sh stop [--port P]     # Stop background Web UI
#   bash harness/scripts/so101_web.sh restart [options]   # Restart background Web UI (useful after code edits)
#   bash harness/scripts/so101_web.sh status [--port P]   # Check running status & URL
#   bash harness/scripts/so101_web.sh logs [--port P]     # Follow log output (tail -f)
#   bash harness/scripts/so101_web.sh run [options]       # Run in foreground (for interactive debugging)
#
# Options:
#   --host HOST             Bind address (default: 0.0.0.0)
#   --port PORT             Listen port (default: 18520)
#   --robot-config PATH     Robot config JSON (default: harness/config/so101.example.json)
#   --config PATH           Model config JSON (default: harness/config/so101.gpt62.json)
#   --model NAME            Shorthand for --config harness/config/so101.<NAME>.json (e.g. gpt62, qwen4)
#   --allow-motion          Allow enabling robot motion from the Web UI (default: enabled)
#   --read-only             Force read-only mode (disable robot motion)
#   --no-vla                Start with No-VLA mode selected by default
#   -h, --help              Show this help
#
# Environment overrides:
#   SO101_PYTHON            Python interpreter (default: ~/.local/share/so101-rua-venv/bin/python or python3)
#   SO101_PORT              Default port (18520)
#   SO101_ROBOT_CONFIG      Default robot config path
#   SO101_MODEL_CONFIG      Default model config path
#   SO101_ALLOW_MOTION      Set to 0 to disable --allow-motion by default (default: 1)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGDIR="$ROOT/logs"
NOPROXY=(env -u HTTPS_PROXY -u HTTP_PROXY -u https_proxy -u http_proxy -u ALL_PROXY -u all_proxy)

usage() {
    sed -n '2,28p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

resolve_python() {
    if [[ -n "${SO101_PYTHON:-}" ]]; then
        echo "$SO101_PYTHON"
        return
    fi
    local default_venv="${HOME}/.local/share/so101-rua-venv/bin/python"
    if [[ -x "$default_venv" ]]; then
        echo "$default_venv"
        return
    fi
    command -v python3
}

CMD="run"
if [[ $# -gt 0 ]]; then
    case "$1" in
        start|stop|restart|status|logs|run)
            CMD="$1"
            shift
            ;;
        -h|--help)
            usage 0
            ;;
    esac
fi

HOST="${SO101_HOST:-0.0.0.0}"
PORT="${SO101_PORT:-18520}"
ROBOT_CONFIG="${SO101_ROBOT_CONFIG:-$ROOT/config/so101.example.json}"
MODEL_CONFIG="${SO101_MODEL_CONFIG:-$ROOT/config/so101.gpt62.json}"
RESULTS_DIR="${SO101_RESULTS_DIR:-$ROOT/results}"
ALLOW_MOTION="${SO101_ALLOW_MOTION:-1}"
NO_VLA=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --host) HOST="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --robot-config) ROBOT_CONFIG="$2"; shift 2 ;;
        --config|--model-config) MODEL_CONFIG="$2"; shift 2 ;;
        --model) MODEL_CONFIG="$ROOT/config/so101.${2}.json"; shift 2 ;;
        --results) RESULTS_DIR="$2"; shift 2 ;;
        --allow-motion) ALLOW_MOTION=1; shift ;;
        --read-only) ALLOW_MOTION=0; shift ;;
        --no-vla) NO_VLA=1; shift ;;
        -h|--help) usage 0 ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done

[[ "$PORT" =~ ^[0-9]+$ ]] || { echo "Invalid port: $PORT" >&2; exit 2; }

LOG="$LOGDIR/so101_web_${PORT}.log"
PIDF="$LOGDIR/so101_web_${PORT}.pid"

alive() {
    PID=""
    [[ -f "$PIDF" ]] || return 1
    PID="$(tr -dc '0-9' < "$PIDF")"
    [[ -n "$PID" && -r "/proc/$PID/cmdline" ]] || return 1
    [[ "$(stat -c %u "/proc/$PID")" == "$(id -u)" ]] || return 1
    local cmd
    cmd="$(tr '\0' ' ' < "/proc/$PID/cmdline")"
    [[ "$cmd" == *rua_harness.real.so101.web_ui* && "$cmd" == *"--port $PORT"* ]]
}

health() {
    "${NOPROXY[@]}" curl -sf --max-time 3 "http://127.0.0.1:${PORT}/api/status"
}

build_cmd() {
    PY="$(resolve_python)"
    [[ -n "$PY" && -x "$PY" ]] || { echo "Python not found: $PY" >&2; exit 1; }
    [[ -f "$ROBOT_CONFIG" ]] || { echo "Robot config not found: $ROBOT_CONFIG" >&2; exit 1; }
    [[ -f "$MODEL_CONFIG" ]] || { echo "Model config not found: $MODEL_CONFIG" >&2; exit 1; }

    PY_ARGS=(
        -m rua_harness.real.so101.web_ui
        --host "$HOST"
        --port "$PORT"
        --robot-config "$ROBOT_CONFIG"
        --config "$MODEL_CONFIG"
        --results "$RESULTS_DIR"
    )
    if [[ "$ALLOW_MOTION" == "1" ]]; then
        PY_ARGS+=(--allow-motion)
    fi
    if [[ "$NO_VLA" == "1" ]]; then
        PY_ARGS+=(--no-vla)
    fi
    if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
        PY_ARGS+=("${EXTRA_ARGS[@]}")
    fi
}

do_stop() {
    if ! alive; then
        rm -f "$PIDF"
        echo "SO-101 Web UI is not running on port $PORT."
        return 0
    fi
    echo "Stopping SO-101 Web UI (pid $PID, port $PORT)..."
    kill "$PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
        if ! kill -0 "$PID" 2>/dev/null; then
            rm -f "$PIDF"
            echo "Stopped."
            return 0
        fi
        sleep 0.2
    done
    kill -9 "$PID" 2>/dev/null || true
    rm -f "$PIDF"
    echo "Force-stopped pid $PID."
}

do_start() {
    mkdir -p "$LOGDIR"
    if alive; then
        echo "Already running: pid $PID, http://127.0.0.1:${PORT} (log: $LOG)"
        return 0
    fi
    if health > /dev/null 2>&1; then
        echo "Port $PORT is already serving /api/status from another process (not in $PIDF); aborting." >&2
        exit 1
    fi
    build_cmd
    rm -f "$PIDF"
    echo "=== $(date '+%F %T') start port=$PORT allow_motion=$ALLOW_MOTION no_vla=$NO_VLA ===" >> "$LOG"
    OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}" \
    PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
    PYTHONUNBUFFERED=1 \
        setsid nohup "$PY" "${PY_ARGS[@]}" >> "$LOG" 2>&1 < /dev/null &
    local child_pid=$!
    echo "$child_pid" > "$PIDF"

    for _ in $(seq 1 50); do
        if ! kill -0 "$child_pid" 2>/dev/null; then
            echo "SO-101 Web UI exited prematurely. Last log lines:" >&2
            tail -n 20 "$LOG" >&2 || true
            rm -f "$PIDF"
            exit 1
        fi
        if health > /dev/null 2>&1; then
            echo "SO-101 Web UI started:"
            echo "  URL:          http://127.0.0.1:${PORT}"
            echo "  PID:          ${child_pid}"
            echo "  Robot Config: ${ROBOT_CONFIG}"
            echo "  Model Config: ${MODEL_CONFIG}"
            echo "  Allow Motion: ${ALLOW_MOTION}"
            echo "  Default Mode: $([[ "$NO_VLA" == "1" ]] && echo "no_vla" || echo "from config (switchable on page)")"
            echo "  Log:          ${LOG}"
            return 0
        fi
        sleep 0.2
    done
    echo "Started pid $child_pid but /api/status did not answer in time; check log: $LOG" >&2
    exit 1
}

do_run() {
    build_cmd
    echo "Starting SO-101 Web UI in foreground on http://127.0.0.1:${PORT} ..."
    exec env \
        OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}" \
        PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
        PYTHONUNBUFFERED=1 \
        "$PY" "${PY_ARGS[@]}"
}

do_status() {
    if alive; then
        echo "RUNNING: pid=$PID, url=http://127.0.0.1:${PORT}, log=$LOG"
        if health > /dev/null 2>&1; then
            echo "HEALTH:  OK (/api/status responding)"
        else
            echo "HEALTH:  NOT RESPONDING"
        fi
    else
        echo "STOPPED (port $PORT)"
        return 1
    fi
}

do_logs() {
    [[ -f "$LOG" ]] || { echo "No log file yet: $LOG" >&2; exit 1; }
    exec tail -n 80 -f "$LOG"
}

case "$CMD" in
    start)   do_start ;;
    stop)    do_stop ;;
    restart) do_stop; do_start ;;
    status)  do_status ;;
    logs)    do_logs ;;
    run)     do_run ;;
esac

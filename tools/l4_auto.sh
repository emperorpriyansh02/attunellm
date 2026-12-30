#!/bin/bash
# `--max-context auto` and thinking levels on this machine's own two models:
# the context found, a chat that fills it with a number to find near its start,
# a second question in it, and one question with thinking off, low and high.
# About 40 minutes. Downloads nothing and deletes nothing.
#
#   nohup bash tools/l4_auto.sh > ~/attunellm-test/auto15.log 2>&1 &
T=${T:-$HOME/attunellm-test}
W=$T/auto15
HERE=$(cd "$(dirname "$0")/.." && pwd)
export ATTUNELLM_CUDA_ARCH=${ATTUNELLM_CUDA_ARCH:-sm_89}
mkdir -p "$W"; cd "$HERE" || exit 1
say() { echo "=== $(date -u +%H:%M) $*"; }
PY=$T/vllm-env/bin/python; [ -x "$PY" ] || PY=python3

# try NAME LONG MODEL OPTIONS...: LONG is `long` for the chat that fills the context
try() {
    local name=$1 long=$2 model=$3; shift 3
    say "$name"
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 1200 ] || { say "BUSY: $used MB of the GPU are in use. STOPPED."; exit 3; }
    setsid "$HERE/target/release/attunellm" serve --device cuda --served-model-name m --port 8123 --model-dir "$model" "$@" > "$W/$name.log" 2>&1 < /dev/null &
    local pid=$!
    for _ in $(seq 600); do grep -q listening "$W/$name.log" && break; kill -0 $pid 2> /dev/null || break; sleep 1; done
    cat "$W/$name.log"
    if grep -q listening "$W/$name.log"; then
        "$PY" tools/l4_auto.py http://127.0.0.1:8123 "$long"
        echo "GPU memory: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
    else
        echo "FAILED: $name did not start"
    fi
    kill -TERM -- -$pid 2> /dev/null; sleep 8; kill -KILL -- -$pid 2> /dev/null; sleep 3
}

say "$(git log --oneline -1)"
say "build"
cargo build --release -p attunellm-cli --features attunellm-cli/cuda,attunellm-cuda/cuda > "$W/build.log" 2>&1 || { say "BUILD FAILED"; grep -E "^error" -A8 "$W/build.log" | head -40; exit 1; }
C=$T/models/claude-27b-served/claude-27b.gguf
G=$T/models/gemma4-12b-served/gemma4-12b.gguf
try claude-27b-auto long "$C" --max-context auto
try claude-27b-auto-int4 short "$C" --max-context auto --kv-cache int4
try gemma4-12b-auto-4 long "$G" --max-context auto --max-batch 4
say "AUTO15_DONE"

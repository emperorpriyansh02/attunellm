#!/bin/bash
# Long texts on this machine's own two models: the new decode kernel for Gemma
# beside the build before it and Ollama, and the 27B's automatic context. About
# 40 minutes. It may be killed at any moment; run again, it goes on with the
# step it was in. Downloads nothing, deletes nothing but its own files.
#
#   BEFORE=<attunellm of 4bd2694> GEMMA=... CLAUDE27=... bash tools/l4_long.sh >> ~/attunellm-test/long17.log 2>&1
T=${T:-$HOME/attunellm-test}
W=$T/long17
HERE=$(cd "$(dirname "$0")/.." && pwd)
export ATTUNELLM_CUDA_ARCH=${ATTUNELLM_CUDA_ARCH:-sm_89}
mkdir -p "$W"; cd "$HERE" || exit 1
say() { echo "=== $(date -u +%H:%M) $*"; }
PY=$T/vllm-env/bin/python; [ -x "$PY" ] || PY=python3
NEW="$HERE/target/release/attunellm"
OLLAMA=http://${OLLAMA_HOST:-127.0.0.1:11434}
C=$T/models/claude-27b-served/claude-27b.gguf
G=$T/models/gemma4-12b-served/gemma4-12b.gguf
[ -x "$BEFORE" ] && [ -n "$GEMMA" ] && [ -n "$CLAUDE27" ] || { say "STOPPED: set BEFORE, GEMMA and CLAUDE27"; exit 2; }

free_gpu() {
    for _ in 1 2 3 4 5 6; do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
        [ "$used" -lt 1200 ] && return 0
        sleep 5
    done
    say "BUSY: $used MB of the GPU are in use. STOPPED."; exit 3
}
# step NAME COMMAND...: once; its output is the log's and NAME.txt's
step() {
    local name=$1; shift
    [ -e "$W/$name.ok" ] && { say "have $name"; return; }
    say "$name"; free_gpu
    "$@" 2>&1 | tee "$W/$name.txt"
    [ "${PIPESTATUS[0]}" = 0 ] && touch "$W/$name.ok"
}
gputests() {
    cargo test --release -p attunellm-cuda --features cuda --no-fail-fast -- --ignored --nocapture --test-threads=1 > "$W/gputests.log" 2>&1
    grep -oE "(one token at|long prompt,).*" "$W/gputests.log"
    grep -E "FAILED|panicked at" -A2 "$W/gputests.log" | cut -c1-300
    awk '/^test result/{p+=$4; f+=$6} END{print "GPU TESTS: " p " passed, " f " failed"; exit !p}' "$W/gputests.log"
}
ours() { # PROGRAM MODEL CONTEXT OPTIONS...: one server, one long chat
    local program=$1 model=$2 context=$3 ok=1; shift 3
    setsid "$program" serve --device cuda --served-model-name attunellm --port 8123 --model-dir "$model" "$@" > "$W/server.log" 2>&1 < /dev/null &
    local pid=$!
    for _ in $(seq 600); do grep -q listening "$W/server.log" && break; kill -0 $pid 2> /dev/null || break; sleep 1; done
    cat "$W/server.log"
    grep -q listening "$W/server.log" && "$PY" tools/l4_long.py http://127.0.0.1:8123 attunellm "$context" && ok=0
    echo "GPU memory: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
    kill -TERM -- -$pid 2> /dev/null; sleep 6; kill -KILL -- -$pid 2> /dev/null; sleep 3
    return $ok
}
theirs() { # MODEL CONTEXT: in Ollama, unloaded after
    "$PY" tools/l4_long.py "$OLLAMA" "$1" "$2"; local ok=$?
    echo "GPU memory: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
    ollama ps; ollama stop "$1" > /dev/null 2>&1; sleep 3
    return $ok
}

say "$(git log --oneline -1)"
say "build"
cargo build --release -p attunellm-cli --features attunellm-cli/cuda,attunellm-cuda/cuda > "$W/build.log" 2>&1 || { say "BUILD FAILED"; grep -E "^error" -A8 "$W/build.log" | head -40; exit 1; }
step gputests gputests
AT_128K="--max-batch 4 --max-context 131072 --kv-cache int8"
step gemma-new ours "$NEW" "$G" 131072 $AT_128K
step gemma-ollama theirs "$GEMMA" 131072
step gemma-before ours "$BEFORE" "$G" 131072 $AT_128K
step claude-27b-auto ours "$NEW" "$C" 0 --max-context auto
step claude-27b-ollama theirs "$CLAUDE27" 131072
say "RESULTS"
for s in gputests gemma-new gemma-ollama gemma-before claude-27b-auto claude-27b-ollama; do
    echo "-- $s"; grep -hE "GPU TESTS|^one token at|^LONG|^context:|^engine:|GPU memory" "$W/$s.txt" 2> /dev/null
    [ -e "$W/$s.ok" ] || echo "NOT OK"
done
say "LONG17_DONE"

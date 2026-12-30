#!/bin/bash
# GPU memory and reading speed with long contexts, on this machine's own two
# models: Gemma 4 12B with four chats of 128K and the 27B with one, a short
# chat and a full one each. Then Gemma's maths, and two small models beside the
# build before. About 50 minutes. It may be killed at any moment; run again, it
# goes on with the step it was in. Downloads nothing, deletes nothing but its
# own files.
#
#   BEFORE=<attunellm of 207acc8> GEMMA=... CLAUDE27=... bash tools/l4_memory.sh >> ~/attunellm-test/memory18.log 2>&1
T=${T:-$HOME/attunellm-test}
W=$T/memory18
HERE=$(cd "$(dirname "$0")/.." && pwd)
export ATTUNELLM_CUDA_ARCH=${ATTUNELLM_CUDA_ARCH:-sm_89}
mkdir -p "$W"; cd "$HERE" || exit 1
say() { echo "=== $(date -u +%H:%M) $*"; }
PY=$T/vllm-env/bin/python; [ -x "$PY" ] || PY=python3
NEW="$HERE/target/release/attunellm"
HOW="serve --device cuda --served-model-name m --port {port}"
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
    grep -E "FAILED|panicked at" -A3 "$W/gputests.log" | cut -c1-300
    awk '/^test result/{p+=$4; f+=$6} END{print "GPU TESTS: " p " passed, " f " failed"; exit !p}' "$W/gputests.log"
}
memory() { echo "GPU memory $1: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; }
compare() { local name=$1; shift; "$PY" tools/compare.py --port 8123 --out "$W/$name.json" "$@"; }
ours() { # MODEL CONTEXT short|long OPTIONS...: one server, its chats
    local model=$1 context=$2 how=$3 ok=1; shift 3
    setsid "$NEW" serve --device cuda --served-model-name attunellm --port 8123 --model-dir "$model" "$@" > "$W/server.log" 2>&1 < /dev/null &
    local pid=$!
    for _ in $(seq 600); do grep -q listening "$W/server.log" && break; kill -0 $pid 2> /dev/null || break; sleep 1; done
    cat "$W/server.log"
    memory "at start"
    grep -q listening "$W/server.log" && "$PY" tools/l4_memory.py http://127.0.0.1:8123 attunellm "$context" "$how" && ok=0
    memory "after"
    echo "host memory: $(ps -o rss= -p $pid | awk '{printf "%.1f GB", $1 / 1e6}')"
    kill -TERM -- -$pid 2> /dev/null; sleep 6; kill -KILL -- -$pid 2> /dev/null; sleep 3
    return $ok
}
theirs() { # MODEL CONTEXT: a short chat in Ollama, unloaded after
    "$PY" tools/l4_memory.py "$OLLAMA" "$1" "$2" short; local ok=$?
    memory "after"; ollama ps; ollama stop "$1" > /dev/null 2>&1; sleep 3
    return $ok
}

say "$(git log --oneline -1)"
say "build"
cargo build --release -p attunellm-cli --features attunellm-cli/cuda,attunellm-cuda/cuda > "$W/build.log" 2>&1 || { say "BUILD FAILED"; grep -E "^error" -A8 "$W/build.log" | head -40; exit 1; }
step gputests gputests
step gemma-128k ours "$G" 131072 long --max-batch 4 --max-context 131072 --kv-cache int8
step claude-27b-128k ours "$C" 131072 long --max-context 131072 --max-batch 1 --kv-cache int8
step gemma-ollama theirs "$GEMMA" 131072
step claude-27b-ollama theirs "$CLAUDE27" 131072
step gemma4-12b compare gemma4-12b --chats 4 --gsm8k "$T/gsm8k" --questions 100 --engine "attunellm=$NEW $HOW --max-batch 4 --max-context 4096 --kv-cache int8 --model-dir $G"
for m in Qwen3.5-0.8B Qwen3-4B-Instruct-2507; do
    step "$m" compare "$m" --chats 64 --engine "before=$BEFORE $HOW --max-context 2048 --model-dir $T/models/$m" --engine "attunellm=$NEW $HOW --max-context 2048 --model-dir $T/models/$m"
done
step claude-27b-auto ours "$C" 0 short --max-context auto
say "RESULTS"
for s in gputests gemma-128k claude-27b-128k gemma-ollama claude-27b-ollama claude-27b-auto; do
    echo "-- $s"; grep -hE "GPU TESTS|^one token at|^long prompt|^SHORT|^LONG|KV cache|^attention|^context:|^engine:|GPU memory|host memory" "$W/$s.txt" 2> /dev/null
    [ -e "$W/$s.ok" ] || echo "NOT OK"
done
"$PY" tools/compare.py --table "$W"/*.json
missing=$(for s in gemma4-12b Qwen3.5-0.8B Qwen3-4B-Instruct-2507; do [ -e "$W/$s.ok" ] || echo -n "$s "; done)
[ -z "$missing" ] || say "NOT OK: $missing"
say "MEMORY18_DONE"

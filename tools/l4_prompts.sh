#!/bin/bash
# Where the time of a long prompt goes on this machine's own two models, and
# the build that reads with half the products and shares its buffers: first the
# timings (about 12 minutes), then full chats, Gemma's maths and two small
# models beside the build before. About 50 minutes in all. It may be killed at
# any moment; run again, it goes on with the step it was in. Downloads nothing,
# deletes nothing but its own files.
#
#   BEFORE=<attunellm of 0f494fc> bash tools/l4_prompts.sh >> ~/attunellm-test/prompts19.log 2>&1
T=${T:-$HOME/attunellm-test}
W=$T/prompts19
HERE=$(cd "$(dirname "$0")/.." && pwd)
export ATTUNELLM_CUDA_ARCH=${ATTUNELLM_CUDA_ARCH:-sm_89}
mkdir -p "$W"; cd "$HERE" || exit 1
say() { echo "=== $(date -u +%H:%M) $*"; }
PY=$T/vllm-env/bin/python; [ -x "$PY" ] || PY=python3
NEW="$HERE/target/release/attunellm"
HOW="serve --device cuda --served-model-name m --port {port}"
C=$T/models/claude-27b-served/claude-27b.gguf
G=$T/models/gemma4-12b-served/gemma4-12b.gguf
[ -x "$BEFORE" ] || { say "STOPPED: set BEFORE"; exit 2; }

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
    grep -oE "(one token at|long prompt,|matmul,).*" "$W/gputests.log"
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
profile() { # MODEL TOKENS [VARIABLE=VALUE...]: every operation of a step that reads TOKENS
    local model=$1 tokens=$2; shift 2
    ( set -o pipefail; env "$@" "$NEW" profile --device cuda --model-dir "$model" --prefill --max-batch 1 --context "$tokens" --max-context 4096 \
        --max-tokens "$tokens" --kv-cache int8 --steps 6 | sed -n 1,26p )
}

say "$(git log --oneline -1)"
say "build"
cargo build --release -p attunellm-cli --features attunellm-cli/cuda,attunellm-cuda/cuda > "$W/build.log" 2>&1 || { say "BUILD FAILED"; grep -E "^error" -A8 "$W/build.log" | head -40; exit 1; }
step gputests gputests
step profile-gemma profile "$G" 2048
step profile-gemma-64m profile "$G" 2048 ATL_CHUNK_M=64
step profile-27b profile "$C" 1024
step profile-27b-64m profile "$C" 1024 ATL_CHUNK_M=64
say "TIMINGS_DONE"
step gemma-128k ours "$G" 131072 long --max-batch 4 --max-context 131072 --kv-cache int8
step claude-27b-128k ours "$C" 0 long --max-context 131072 --max-batch 1
step gemma4-12b compare gemma4-12b --chats 4 --gsm8k "$T/gsm8k" --questions 100 --engine "attunellm=$NEW $HOW --max-batch 4 --max-context 4096 --kv-cache int8 --model-dir $G"
for m in Qwen3.5-0.8B Qwen3-4B-Instruct-2507; do
    step "$m" compare "$m" --chats 64 --engine "before=$BEFORE $HOW --max-context 2048 --model-dir $T/models/$m" --engine "attunellm=$NEW $HOW --max-context 2048 --model-dir $T/models/$m"
done
say "RESULTS"
for s in gputests gemma-128k claude-27b-128k; do
    echo "-- $s"; grep -hE "GPU TESTS|^one token at|^long prompt|^matmul|^SHORT|^LONG|KV cache|^context:|^engine:|GPU memory|host memory" "$W/$s.txt" 2> /dev/null
    [ -e "$W/$s.ok" ] || echo "NOT OK"
done
for s in profile-gemma profile-gemma-64m profile-27b profile-27b-64m; do
    echo "-- $s"; cat "$W/$s.txt" 2> /dev/null
    [ -e "$W/$s.ok" ] || echo "NOT OK"
done
"$PY" tools/compare.py --table "$W"/*.json
missing=$(for s in gemma4-12b Qwen3.5-0.8B Qwen3-4B-Instruct-2507; do [ -e "$W/$s.ok" ] || echo -n "$s "; done)
[ -z "$missing" ] || say "NOT OK: $missing"
say "PROMPTS19_DONE"

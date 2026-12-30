#!/bin/bash
# What the merge into main still needs from this machine, most needed first:
# about 50 minutes. It may be killed at any moment (a request for the live
# service): run it again and it goes on with the step it was in. Downloads
# nothing, deletes nothing but its own files.
#
#   OLD=<attunellm of 092c67b> BEFORE=<attunellm of 708f7c0> GEMMA=... CLAUDE27=... \
#     bash tools/l4_merge.sh >> ~/attunellm-test/merge16.log 2>&1
T=${T:-$HOME/attunellm-test}
W=$T/merge16
HERE=$(cd "$(dirname "$0")/.." && pwd)
export ATTUNELLM_CUDA_ARCH=${ATTUNELLM_CUDA_ARCH:-sm_89}
mkdir -p "$W"; cd "$HERE" || exit 1
say() { echo "=== $(date -u +%H:%M) $*"; }
PY=$T/vllm-env/bin/python; [ -x "$PY" ] || PY=python3
NEW="$HERE/target/release/attunellm"
HOW="serve --device cuda --served-model-name m --port {port}"
C=$T/models/claude-27b-served/claude-27b.gguf
G=$T/models/gemma4-12b-served/gemma4-12b.gguf
[ -x "$OLD" ] && [ -x "$BEFORE" ] || { say "STOPPED: set OLD and BEFORE"; exit 2; }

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
    cargo test --release -p attunellm-cuda --features cuda --no-fail-fast -- --ignored --test-threads=1 > "$W/gputests.log" 2>&1
    grep -E "FAILED|panicked at" -A2 "$W/gputests.log" | cut -c1-300
    awk '/^test result/{p+=$4; f+=$6} END{print "GPU TESTS: " p " passed, " f " failed"; exit !p}' "$W/gputests.log"
}
compare() { local name=$1; shift; "$PY" tools/compare.py --port 8123 --out "$W/$name.json" "$@"; }
auto() { # NAME MODEL OPTIONS...: --max-context auto and thinking levels, with a chat that fills the context
    local name=$1 model=$2 ok=1; shift 2
    setsid "$NEW" serve --device cuda --served-model-name m --port 8123 --model-dir "$model" --max-context auto "$@" > "$W/$name.log" 2>&1 < /dev/null &
    local pid=$!
    for _ in $(seq 600); do grep -q listening "$W/$name.log" && break; kill -0 $pid 2> /dev/null || break; sleep 1; done
    cat "$W/$name.log"
    grep -q listening "$W/$name.log" && "$PY" tools/l4_auto.py http://127.0.0.1:8123 long && ok=0
    echo "GPU memory: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
    kill -TERM -- -$pid 2> /dev/null; sleep 6; kill -KILL -- -$pid 2> /dev/null; sleep 3
    return $ok
}

say "$(git log --oneline -1)"
say "build"
cargo build --release -p attunellm-cli --features attunellm-cli/cuda,attunellm-cuda/cuda > "$W/build.log" 2>&1 || { say "BUILD FAILED"; grep -E "^error" -A8 "$W/build.log" | head -40; exit 1; }
step gputests gputests
step gemma4-12b compare gemma4-12b --chats 4 --gsm8k "$T/gsm8k" --questions 100 --engine "attunellm=$NEW $HOW --max-batch 4 --max-context 4096 --kv-cache int8 --model-dir $G"
step claude-27b-16 compare claude-27b-16 --chats 16 --engine "before=$BEFORE $HOW --max-batch 16 --max-context 4096 --model-dir $C" --engine "attunellm=$NEW $HOW --max-batch 16 --max-context 4096 --model-dir $C"
for m in Qwen3.5-0.8B Qwen3-4B-Instruct-2507; do
    step "$m" compare "$m" --chats 64 --engine "before=$OLD $HOW --max-context 2048 --model-dir $T/models/$m" --engine "attunellm=$NEW $HOW --max-context 2048 --model-dir $T/models/$m"
done
step auto-claude-27b auto auto-claude-27b "$C"
step auto-gemma4-12b auto auto-gemma4-12b "$G" --max-batch 4
say "RESULTS"
grep -h "GPU TESTS" "$W/gputests.txt"
"$PY" tools/compare.py --table "$W"/*.json
missing=$(for s in gputests gemma4-12b claude-27b-16 Qwen3.5-0.8B Qwen3-4B-Instruct-2507 auto-claude-27b auto-gemma4-12b; do [ -e "$W/$s.ok" ] || echo -n "$s "; done)
[ -z "$missing" ] || say "NOT OK: $missing"
say "MERGE16_DONE"

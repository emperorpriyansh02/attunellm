#!/bin/bash
# The kernel lab on this machine: the GPU tests with guards around every
# buffer, where the time of a prompt's step goes at the start of a text and
# deep in it, a step of a real text captured, and versions of the two kernels
# that take most of that time tried on it. About two hours. It may be killed at
# any moment; run again, it goes on where it was, the lab after the last
# version it finished. Downloads nothing, deletes nothing but its own files.
#
#   BEFORE=<attunellm of 0488bec> bash tools/l4_lab.sh >> ~/attunellm-test/lab20.log 2>&1
T=${T:-$HOME/attunellm-test}
W=$T/lab20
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
# step NAME COMMAND...: once; its output is the log's and NAME.txt's, with the
# GPU's clock and power meanwhile
step() {
    local name=$1 ok sampler; shift
    [ -e "$W/$name.ok" ] && { say "have $name"; return; }
    say "$name"; free_gpu
    while kill -0 $$ 2> /dev/null; do # it ends with this script, however that ends
        nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader,nounits
        sleep 5
    done > "$W/$name.clocks" 2> /dev/null < /dev/null &
    sampler=$!
    "$@" 2>&1 | tee "$W/$name.txt"
    ok=${PIPESTATUS[0]}
    kill $sampler 2> /dev/null; wait $sampler 2> /dev/null
    "$PY" - "$W/$name.clocks" <<'EOF' | tee -a "$W/$name.txt"
import sys
rows = [r.split(", ") for r in open(sys.argv[1]).read().splitlines() if r.count(", ") == 3]
busy = [(float(c), float(p), float(t), why) for c, p, t, why in rows if float(p) > 40]
for name, some in (("first", busy[:4]), ("last", busy[-8:])):
    if some:
        n = len(some)
        print(f"clock, {name} {5 * n} s of work: {sum(r[0] for r in some) / n:.0f} MHz, {sum(r[1] for r in some) / n:.0f} W, {some[-1][2]:.0f} C, held back by {some[-1][3]}")
EOF
    [ "$ok" = 0 ] && touch "$W/$name.ok"
}
gputests() {
    ATTUNELLM_GUARD=1 cargo test --release -p attunellm-cuda --features cuda --no-fail-fast -- --ignored --nocapture --test-threads=1 > "$W/gputests.log" 2>&1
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
profile() { # MODEL ROWS OPTIONS...: every operation of a step that reads ROWS tokens of a real text
    local model=$1 rows=$2; shift 2
    ( set -o pipefail; "$NEW" profile --device cuda --model-dir "$model" --prefill --max-batch 1 --context "$rows" --max-tokens "$rows" \
        --max-context 4096 --kv-cache int8 --steps 6 --text "$W/text.txt" "$@" | sed -n 1,26p )
}
lab() { # KERNEL: goes on by itself where it was; done when it says so
    ( set -o pipefail; NVCC=${NVCC:-nvcc} "$PY" tools/kernel_lab/lab.py "$1" --out "$W" --captured "$W/step" 2>&1 | tee -a "$W/lab-$1.all" )
    tail -1 "$W/lab-$1.all" | grep -q LAB_DONE
}

say "$(git log --oneline -1)"
say "build"
cargo build --release -p attunellm-cli --features attunellm-cli/cuda,attunellm-cuda/cuda > "$W/build.log" 2>&1 || { say "BUILD FAILED"; grep -E "^error" -A8 "$W/build.log" | head -40; exit 1; }
[ -e "$W/text.txt" ] || cat README.md docs/*.md crates/attunellm-core/src/*.rs > "$W/text.txt"
step gputests gputests
step profile-gemma profile "$G" 2048
step profile-gemma-deep profile "$G" 2048 --after 63488
step profile-27b-deep profile "$C" 1024 --after 64512
step capture profile "$G" 2048 --after 14336 --capture "$W/step"
step gemma-128k ours "$G" 131072 long --max-batch 4 --max-context 131072 --kv-cache int8
say "TIMINGS_DONE"
step lab-matmul lab matmul
step lab-attention lab attention
say "LABS_DONE"
step gemma4-12b compare gemma4-12b --chats 4 --gsm8k "$T/gsm8k" --questions 100 --engine "attunellm=$NEW $HOW --max-batch 4 --max-context 4096 --kv-cache int8 --model-dir $G"
for m in Qwen3.5-0.8B Qwen3-4B-Instruct-2507; do
    step "$m" compare "$m" --chats 64 --engine "before=$BEFORE $HOW --max-context 2048 --model-dir $T/models/$m" --engine "attunellm=$NEW $HOW --max-context 2048 --model-dir $T/models/$m"
done
say "RESULTS"
for s in gputests gemma-128k; do
    echo "-- $s"; grep -hE "GPU TESTS|FAILED|^one token at|^long prompt|^SHORT|^LONG|KV cache|^engine:|GPU memory|^clock" "$W/$s.txt" 2> /dev/null
    [ -e "$W/$s.ok" ] || echo "NOT OK"
done
for s in profile-gemma profile-gemma-deep profile-27b-deep lab-matmul lab-attention; do
    echo "-- $s"; cat "$W/$s.txt" 2> /dev/null
    [ -e "$W/$s.ok" ] || echo "NOT OK"
done
"$PY" tools/compare.py --table "$W"/*.json
missing=$(for s in capture gemma4-12b Qwen3.5-0.8B Qwen3-4B-Instruct-2507; do [ -e "$W/$s.ok" ] || echo -n "$s "; done)
[ -z "$missing" ] || say "NOT OK: $missing"
say "LAB20_DONE"

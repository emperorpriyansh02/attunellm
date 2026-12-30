#!/bin/bash
# After tools/l4_slice24.sh: this machine's own two models again, asked as chats,
# which the first run did not do; Gemma with four chats of 128K, as Ollama has it;
# 16 long chats on the 27B, where the scheduler read prompts again and again; and
# the two GPU tests whose limits were wrong. About 50 minutes. Downloads nothing
# and deletes nothing.
#
#   GEMMA=... CLAUDE27=... BEFORE=<the attunellm of 708f7c0, copied away before the build> \
#     nohup bash tools/l4_gemma.sh > ~/attunellm-test/gemma14.log 2>&1 &
T=${T:-$HOME/attunellm-test}
W=$T/gemma14
HERE=$(cd "$(dirname "$0")/.." && pwd)
export ATTUNELLM_CUDA_ARCH=${ATTUNELLM_CUDA_ARCH:-sm_89}
mkdir -p "$W"; cd "$HERE" || exit 1
say() { echo "=== $(date -u +%H:%M) $*"; }
PY=$T/vllm-env/bin/python; [ -x "$PY" ] || PY=python3
OURS="$HERE/target/release/attunellm serve --device cuda --served-model-name m --port {port}"
OLLAMA=http://${OLLAMA_HOST:-127.0.0.1:11434}

quiet_gpu() {
    for _ in 1 2 3 4 5 6; do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
        [ "$used" -lt 1200 ] && return 0
        sleep 10
    done
    say "BUSY: $used MB of the GPU are in use. STOPPED: free it, then run this again."; exit 3
}
# beside NAME CHATS OPTIONS...: with compare.py, unless it is measured already
beside() {
    local name=$1 chats=$2; shift 2
    [ -s "$W/$name.json" ] && ! grep -q '"error"' "$W/$name.json" && { say "have $name"; return; }
    say "$name"; quiet_gpu
    "$PY" tools/compare.py --port 8123 --chats "$chats" --out "$W/$name.json" "$@"
}

say "$(git log --oneline -1)"
[ -n "$GEMMA" ] && [ -n "$CLAUDE27" ] && [ -x "$BEFORE" ] || { say "STOPPED: set GEMMA, CLAUDE27 and BEFORE"; exit 2; }
quiet_gpu
say "build"
cargo build --release -p attunellm-cli --features attunellm-cli/cuda,attunellm-cuda/cuda > "$W/build.log" 2>&1 || { say "BUILD FAILED"; grep -E "^error" -A8 "$W/build.log" | head -40; exit 1; }
say "the GPU tests that failed"
cargo test --release -p attunellm-cuda --features cuda --no-fail-fast --test moe --test qwen35 -- --ignored --nocapture --test-threads=1 > "$W/gputests.log" 2>&1
grep -E "^test result|FAILED|panicked at|qwen35_moe f16" -A1 "$W/gputests.log" | cut -c1-300
awk '/^test result/{p+=$4; f+=$6} END{print "GPU TESTS: " p " passed, " f " failed"}' "$W/gputests.log"

G=$T/models/gemma4-12b-served/gemma4-12b.gguf
C=$T/models/claude-27b-served/claude-27b.gguf
maths() { echo --gsm8k "$T/gsm8k" --questions "$1"; }
beside gemma4-12b-4k 4 $(maths 100) --engine "attunellm=$OURS --max-batch 4 --max-context 4096 --kv-cache int8 --model-dir $G" --running "ollama=$OLLAMA $GEMMA"
ollama stop "$GEMMA" 2> /dev/null
beside gemma4-12b-128k 4 $(maths 100) --engine "attunellm=$OURS --max-batch 4 --max-context 131072 --kv-cache int8 --model-dir $G"
beside claude-27b-16 16 --engine "before=${OURS/#*attunellm serve/$BEFORE serve} --max-batch 16 --max-context 4096 --model-dir $C" --engine "attunellm=$OURS --max-batch 16 --max-context 4096 --model-dir $C"
beside claude-27b-4 4 $(maths 40) --engine "attunellm=$OURS --max-batch 4 --max-context 4096 --model-dir $C" --running "ollama=$OLLAMA $CLAUDE27"
ollama stop "$CLAUDE27" 2> /dev/null
say "RESULTS"
"$PY" tools/compare.py --table "$W"/*.json
say "GEMMA14_DONE"

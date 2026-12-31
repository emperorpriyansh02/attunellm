#!/bin/bash
# The Qwen models of the next release on this machine: all GPU tests with
# guards around every buffer (Qwen4's among them), then Qwen3.8-27B, a 35B
# mixture and Qwen4-35B beside the other engines. About two and a half hours,
# most of it downloads. It may be killed at any moment; run again, it goes on
# where it was. It holds one model at a time and deletes only what it
# downloaded.
#
#   BEFORE=<attunellm of 0488bec> nohup bash tools/l4_qwen.sh >> ~/attunellm-test/qwen21.log 2>&1 &
T=${T:-$HOME/attunellm-test}
W=$T/qwen21
HERE=$(cd "$(dirname "$0")/.." && pwd)
PORT=8123
export ATTUNELLM_CUDA_ARCH=${ATTUNELLM_CUDA_ARCH:-sm_89} HF_HUB_DISABLE_TELEMETRY=1
mkdir -p "$W"; cd "$HERE" || exit 1
say() { echo "=== $(date -u +%H:%M) $*"; }
PY=$T/vllm-env/bin/python; [ -x "$PY" ] || PY=python3
NEW="$HERE/target/release/attunellm"
OURS="$NEW serve --device cuda --served-model-name m --max-context 4096 --port {port}"
VLLM="$T/vllm-env/bin/vllm serve --served-model-name m --max-model-len 4096 --gpu-memory-utilization 0.94 --max-num-seqs 16 --host 127.0.0.1 --port {port}"
SGL="$T/sglang-env/bin/python -m sglang.launch_server --served-model-name m --context-length 4096 --mem-fraction-static 0.88 --max-running-requests 16 --host 127.0.0.1 --port {port}"
OLLAMA=http://${OLLAMA_HOST:-127.0.0.1:11434}

free_gpu() {
    ollama ps 2> /dev/null | awk '/^q21-/ {print $1}' | xargs -r -n1 ollama stop
    for _ in 1 2 3 4 5 6; do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
        [ "$used" -lt 1200 ] && return 0
        sleep 5
    done
    say "BUSY: $used MB of the GPU are in use. STOPPED."; exit 3
}
room() { # GB free where the models go
    free=$(df --output=avail -BG "$W" | tail -1 | tr -dc 0-9)
    [ "$free" -ge "$1" ] || { say "SKIP $2: needs $1 GB of disk, $free are free"; return 1; }
}
fetch() { "$PY" - "$@" <<'EOF'
import sys
from huggingface_hub import snapshot_download
repo, to, *only = sys.argv[1:]
snapshot_download(repo, local_dir=to, allow_patterns=only or None,
                  ignore_patterns=None if only else ["*.gguf", "original/*", "mtp*"])
EOF
}
compare() { "$PY" tools/compare.py --port $PORT --out "$W/$1.json" "${@:2}"; }
measured() { [ -s "$W/$1.json" ] && ! grep -Pzq '"attunellm": \{\s*"error"' "$W/$1.json"; }
maths=(--gsm8k "$T/gsm8k" --questions 100)

# file NAME GB REPO:QUANT CHATS: a GGUF, by Ollama and by us from Ollama's copy
file() {
    local name=$1 gb=$2 repo=$3 chats=$4 had=1 blob
    measured "$name" && { say "have $name"; return; }
    say "$name: $repo"
    if ! ollama show "$repo" > /dev/null 2>&1; then
        had=0; room $((gb + 1)) "$name" || return
        ollama pull "$repo" > "$W/$name.fetch.log" 2>&1 || { say "SKIP $name: $(tail -c 300 "$W/$name.fetch.log" | tr '\r' '\n' | tail -1)"; return; }
    fi
    blob=$(ollama show --modelfile "$repo" | awk '$1 == "FROM" && $2 ~ /^\// {print $2; exit}')
    mkdir -p "$W/g/$name"; ln -sfn "$blob" "$W/g/$name/$name.gguf"
    printf 'FROM %s\nPARAMETER num_ctx 4096\n' "$repo" > "$W/$name.modelfile"
    ollama create "q21-$name" -f "$W/$name.modelfile" > /dev/null 2>&1
    free_gpu
    compare "$name" --name "$repo" --chats "$chats" "${maths[@]}" \
        --engine "attunellm=$OURS --max-batch $chats --model-dir $W/g/$name/$name.gguf" \
        --running "ollama=$OLLAMA q21-$name"
    ollama stop "q21-$name" 2> /dev/null; ollama rm "q21-$name" > /dev/null 2>&1
    [ $had = 0 ] && ollama rm "$repo" > /dev/null 2>&1
}

# model NAME GB REPO CHATS: a safetensors model, by us, vLLM and SGLang
model() {
    local name=$1 gb=$2 repo=$3 chats=$4
    measured "$name" && { say "have $name"; return; }
    [ -e "$W/m/$name" ] || room $((gb + 1)) "$name" || return
    say "$name: $repo"
    if ! fetch "$repo" "$W/m/$name" > "$W/$name.fetch.log" 2>&1; then say "SKIP $name: $(tail -1 "$W/$name.fetch.log")"; rm -rf "$W/m/$name"; return; fi
    free_gpu
    compare "$name" --name "$repo" --chats "$chats" "${maths[@]}" \
        --engine "attunellm=$OURS --max-batch $chats --model-dir $W/m/$name" \
        --engine "vllm=${VLLM/ serve/ serve $W/m/$name}" \
        --engine "sglang=$SGL --model-path $W/m/$name"
    rm -rf "$W/m/$name"
}

# parts NAME GB REPO FOLDER CHATS: a GGUF in several files, which Ollama does
# not take: by us, and by llama.cpp where LLAMA is its llama-server
parts() {
    local name=$1 gb=$2 repo=$3 folder=$4 chats=$5 first how=()
    measured "$name" && { say "have $name"; return; }
    [ -e "$W/m/$name" ] || room $((gb + 1)) "$name" || return
    say "$name: $repo:$folder"
    if ! fetch "$repo" "$W/m/$name" "$folder/*" > "$W/$name.fetch.log" 2>&1; then say "SKIP $name: $(tail -1 "$W/$name.fetch.log")"; rm -rf "$W/m/$name"; return; fi
    first=$(ls "$W/m/$name/$folder"/*-00001-of-*.gguf)
    [ -x "$LLAMA" ] && how=(--engine "llama.cpp=$LLAMA -m $first --alias m -ngl 99 -c $((4096 * chats)) -np $chats --port {port}")
    free_gpu
    compare "$name" --name "$repo:$folder" --chats "$chats" "${maths[@]}" \
        --engine "attunellm=$OURS --max-batch $chats --model-dir $first" "${how[@]}"
    say "$name: a step, by operation"; free_gpu
    "$NEW" profile --device cuda --model-dir "$first" --max-batch 1 --max-context 4096 --steps 6 2>&1 | tee "$W/$name.profile" | head -40
    # Kept for another try if ours failed: it is the longest download.
    measured "$name" && rm -rf "$W/m/$name"
}

# same NAME: a model that ran before, by the build before and by this one
same() {
    measured "$1" && { say "have $1"; return; }
    [ -d "$T/models/$1" ] && [ -x "$BEFORE" ] || { say "SKIP $1: no $T/models/$1, or BEFORE is not set"; return; }
    say "$1: before and now"; free_gpu
    local how="serve --device cuda --served-model-name m --max-context 2048 --port {port} --model-dir $T/models/$1"
    compare "$1" --chats 64 --engine "before=$BEFORE $how" --engine "attunellm=$NEW $how"
}

say "$(git log --oneline -1)"; df -h "$W" | tail -1
say "build"
cargo build --release -p attunellm-cli --features attunellm-cli/cuda,attunellm-cuda/cuda > "$W/build.log" 2>&1 || { say "BUILD FAILED"; grep -E "^error" -A8 "$W/build.log" | head -40; exit 1; }
if ! grep -q "$(git rev-parse HEAD)" "$W/gputests.ok" 2> /dev/null; then
    say "GPU tests"; free_gpu
    ATTUNELLM_GUARD=1 cargo test --release -p attunellm-cuda --features cuda --no-fail-fast -- --ignored --nocapture --test-threads=1 > "$W/gputests.log" 2>&1
    grep -E "FAILED|panicked at" -A3 "$W/gputests.log" | cut -c1-300
    grep -i "qwen4\|qwen3_next\|stream" "$W/gputests.log" | cut -c1-200 | head -30
    awk '/^test result/{p+=$4; f+=$6} END{print "GPU TESTS: " p " passed, " f " failed"; exit !p}' "$W/gputests.log" && git rev-parse HEAD > "$W/gputests.ok"
fi
say "GPUTESTS_DONE"

same Qwen3.5-0.8B
same Qwen3-4B-Instruct-2507
file gguf-qwen38-27b 17 hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M 4
file gguf-35b-moe 18 hf.co/unsloth/Qwen3.6-35B-A3B-GGUF:UD-IQ4_XS 4
model awq-qwen38-27b 21 cyankiwi/Qwen3.8-27B-AWQ-INT4 16
parts qwen4-35b 29 unsloth/Qwen4-35B-A3B-GGUF UD-IQ3_XXS 4

say "RESULTS"
awk '/^test result/{p+=$4; f+=$6} END{print "GPU TESTS: " p " passed, " f " failed"}' "$W/gputests.log"
"$PY" tools/compare.py --table "$W"/*.json
missing=$(for s in Qwen3.5-0.8B Qwen3-4B-Instruct-2507 gguf-qwen38-27b gguf-35b-moe awq-qwen38-27b qwen4-35b; do measured $s || echo -n "$s "; done)
[ -z "$missing" ] || say "NOT OK: $missing"
say "QWEN21_DONE"

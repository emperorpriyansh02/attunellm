#!/bin/bash
# Slice 24 on the L4: GPU tests, then Qwen3.5 and Qwen3.6 in every format beside
# vLLM, SGLang and Ollama. Run it in the background; run it again to go on where
# it stopped (what has a result is not measured twice):
#
#   nohup bash tools/l4_slice24.sh > ~/attunellm-test/slice24.log 2>&1 &
#
# Everything it writes is in ~/attunellm-test/slice24. It downloads one model
# at a time and deletes only what it downloaded. It stops at once if another
# program holds the GPU: stopping illumine-router is its owner's decision.
T=${T:-$HOME/attunellm-test}
W=$T/slice24
HERE=$(cd "$(dirname "$0")/.." && pwd)
PORT=8123
export ATTUNELLM_CUDA_ARCH=${ATTUNELLM_CUDA_ARCH:-sm_89} HF_HUB_DISABLE_TELEMETRY=1
mkdir -p "$W"; cd "$HERE" || exit 1
say() { echo "=== $(date -u +%H:%M) $*"; }
PY=$T/vllm-env/bin/python; [ -x "$PY" ] || PY=python3
OURS="$HERE/target/release/attunellm serve --device cuda --served-model-name m --max-context 4096 --port {port}"
VLLM="$T/vllm-env/bin/vllm serve --served-model-name m --max-model-len 4096 --gpu-memory-utilization 0.94 --max-num-seqs 16 --host 127.0.0.1 --port {port}"
SGL="$T/sglang-env/bin/python -m sglang.launch_server --served-model-name m --context-length 4096 --mem-fraction-static 0.88 --max-running-requests 16 --host 127.0.0.1 --port {port}"

quiet_gpu() { # nothing else may hold the GPU: neither speed nor memory would be ours to judge
    # Only what this script loaded: another model in Ollama is someone's.
    ollama ps 2> /dev/null | awk '/^s24-/ {print $1}' | xargs -r -n1 ollama stop
    for _ in 1 2 3 4 5 6; do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
        [ "$used" -lt 1200 ] && return 0
        sleep 10
    done
    say "BUSY: $used MB of the GPU are in use:"; nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
    say "STOPPED. Free the GPU, then run this again."; exit 3
}
room() { # GB free where the models go
    free=$(df --output=avail -BG "$W" | tail -1 | tr -dc 0-9)
    [ "$free" -ge "$1" ] || { say "SKIP $2: needs $1 GB of disk, $free are free"; return 1; }
}
fetch() { "$PY" -c "import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1], local_dir=sys.argv[2], ignore_patterns=['*.gguf','original/*','mtp*'])" "$1" "$2"; }
compare() { "$PY" tools/compare.py --port $PORT --out "$W/$1.json" "${@:2}"; } # name, then its options
measured() { [ -s "$W/$1.json" ] && ! grep -Pzq '"attunellm": \{\s*"error"' "$W/$1.json"; } # our own failure is tried again

# model NAME GB REPO CHATS ENGINES...: a safetensors model, downloaded for this
model() {
    local name=$1 gb=$2 repo=$3 chats=$4; shift 4
    measured "$name" && { say "have $name"; return; }
    room $((gb + 1)) "$name" || return
    say "$name: $repo"
    if ! fetch "$repo" "$W/m/$name" > "$W/$name.fetch.log" 2>&1; then say "SKIP $name: $(tail -1 "$W/$name.fetch.log")"; rm -rf "$W/m/$name"; return; fi
    quiet_gpu
    local how=()
    for e in "$@"; do
        case $e in
            ours) how+=(--engine "attunellm=$OURS --max-batch 16 --model-dir $W/m/$name") ;;
            vllm) how+=(--engine "vllm=${VLLM/ serve/ serve $W/m/$name}") ;;
            sglang) how+=(--engine "sglang=$SGL --model-path $W/m/$name") ;;
            maths) how+=(--gsm8k "$T/gsm8k" --questions "${QUESTIONS:-100}") ;;
        esac
    done
    compare "$name" --name "$repo" --chats "$chats" "${how[@]}"
    rm -rf "$W/m/$name"
}

# file NAME GB REPO:QUANT CHATS [maths]: a GGUF, by Ollama and by us from Ollama's copy
file() {
    local name=$1 gb=$2 repo=$3 chats=$4 maths=()
    measured "$name" && { say "have $name"; return; }
    [ "$5" = maths ] && maths=(--gsm8k "$T/gsm8k" --questions "${QUESTIONS:-100}")
    say "$name: $repo"
    local had=1
    if ! ollama show "$repo" > /dev/null 2>&1; then
        had=0; room $((gb + 1)) "$name" || return
        ollama pull "$repo" > "$W/$name.fetch.log" 2>&1 || { say "SKIP $name: $(tail -c 300 "$W/$name.fetch.log" | tr '\r' '\n' | tail -1)"; return; }
    fi
    local blob; blob=$(ollama show --modelfile "$repo" | awk '$1 == "FROM" && $2 ~ /^\// {print $2; exit}')
    mkdir -p "$W/g/$name"; ln -sfn "$blob" "$W/g/$name/$name.gguf"
    printf 'FROM %s\nPARAMETER num_ctx 4096\n' "$repo" > "$W/$name.modelfile"
    ollama create "s24-$name" -f "$W/$name.modelfile" > /dev/null 2>&1
    quiet_gpu
    compare "$name" --name "$repo" --chats "$chats" "${maths[@]}" \
        --engine "attunellm=$OURS --max-batch $chats --model-dir $W/g/$name/$name.gguf" \
        --running "ollama=http://${OLLAMA_HOST:-127.0.0.1:11434} s24-$name"
    ollama stop "s24-$name" 2> /dev/null; ollama rm "s24-$name" > /dev/null 2>&1
    [ $had = 0 ] && ollama rm "$repo" > /dev/null 2>&1
}

# here NAME FILE OLLAMA-MODEL CHATS OPTIONS...: a GGUF that is on this machine, as Ollama serves it
here() {
    local name=$1 path=$2 served=$3 chats=$4; shift 4
    measured "$name" && { say "have $name"; return; }
    [ -e "$path" ] || { say "SKIP $name: no $path"; return; }
    say "$name: $path, and $served in Ollama"
    quiet_gpu
    compare "$name" --chats "$chats" --gsm8k "$T/gsm8k" --questions "${QUESTIONS:-100}" \
        --engine "attunellm=$OURS --max-batch $chats $* --model-dir $path" \
        --running "ollama=http://${OLLAMA_HOST:-127.0.0.1:11434} $served"
    ollama stop "$served" 2> /dev/null
}

# same NAME FOLDER: the build before this slice (OLD=its attunellm) beside this one, 64 chats
same() {
    measured "$1" && { say "have $1"; return; }
    [ -d "$2" ] && [ -x "$OLD" ] || { say "SKIP $1: no $2, or OLD is not set"; return; }
    say "$1: before and now"
    quiet_gpu
    local how="serve --device cuda --served-model-name m --max-context 2048 --port {port} --model-dir $2"
    compare "$1" --chats 64 --engine "before=$OLD $how" --engine "attunellm=$HERE/target/release/attunellm $how"
}

say "slice 24 at $(git log --oneline -1)"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; df -h "$W" | tail -1
quiet_gpu
if ! grep -q "^BUILT $(git rev-parse HEAD)" "$W/built" 2> /dev/null; then
    say "build"
    cargo build --release -p attunellm-cli --features attunellm-cli/cuda,attunellm-cuda/cuda > "$W/build.log" 2>&1 || { say "BUILD FAILED"; grep -E "^error" -A8 "$W/build.log" | head -40; exit 1; }
    echo "BUILT $(git rev-parse HEAD)" > "$W/built"
fi
if ! [ -s "$W/gputests.done" ]; then
    say "GPU tests"
    cargo test --release -p attunellm-cuda --features cuda --no-fail-fast -- --ignored --test-threads=1 > "$W/gputests.log" 2>&1
    grep -E "^test result|FAILED|panicked at|missed:" -A2 "$W/gputests.log" | cut -c1-400 | grep -v "^--" | head -60
    awk '/^test result/{p+=$4; f+=$6} END{print "GPU TESTS: " p " passed, " f " failed"}' "$W/gputests.log" | tee "$W/gputests.done"
fi

# The build's own files are done with, and the models need the disk; the engine stays.
if [ "$(tail -c 9 "$W/gputests.done")" = "0 failed" ]; then
    rm -rf "$HERE/target/release/deps" "$HERE/target/release/build" "$HERE/target/release/examples"
fi
free=$(df --output=avail -BG "$W" | tail -1 | tr -dc 0-9)
say "$free GB of disk are free"
[ "$free" -ge 22 ] || say "WARNING: the 27B models need 22 GB free, and some will be skipped: make room and run this again"

# Nothing that ran before may be slower.
same old-qwen3-4b "$T/models/Qwen3-4B-Instruct-2507"
same old-qwen35-08b "$T/models/Qwen3.5-0.8B"
# This machine's own two models: GEMMA and CLAUDE27 are their names in Ollama.
[ -n "$GEMMA" ] && here gemma4-12b "$T/models/gemma4-12b-served/gemma4-12b.gguf" "$GEMMA" 4 --kv-cache int8
[ -n "$CLAUDE27" ] && here claude-27b "$T/models/claude-27b-served/claude-27b.gguf" "$CLAUDE27" 4

# The model asked for first, then its formats from the most used on.
model nvfp4-27b 21 nvidia/Qwen3.6-27B-NVFP4 16 ours vllm sglang maths
file q4km-27b 18 hf.co/unsloth/Qwen3.6-27B-GGUF:Q4_K_M 4 maths
model int4-27b 20 cyankiwi/Qwen3.6-27B-AWQ-INT4 16 ours vllm sglang maths
file q5km-27b 20 hf.co/unsloth/Qwen3.6-27B-GGUF:Q5_K_M 4 maths
model nvfp4-9b 10 RedHatAI/Qwen3.5-9B-NVFP4 16 ours vllm sglang
model fp4mix-27b 22 unsloth/Qwen3.6-27B-NVFP4 16 ours vllm
model int8int4-4b 5 cyankiwi/Qwen3.5-4B-AWQ-INT8-INT4 16 ours vllm
model int8-4b 7 cyankiwi/Qwen3.5-4B-AWQ-BF16-INT8 16 ours vllm
model awq-9b 12 QuantTrio/Qwen3.5-9B-AWQ 16 ours vllm
file udq4-9b 7 hf.co/unsloth/Qwen3.5-9B-GGUF:UD-Q4_K_XL 4
file iq4xs-4b 4 hf.co/unsloth/Qwen3.5-4B-GGUF:IQ4_XS 4
model bf16-2b 5 Qwen/Qwen3.5-2B 16 ours vllm sglang
model mlx8-08b 2 lmstudio-community/Qwen3.5-0.8B-MLX-8bit 4 ours
say "RESULTS"
"$PY" tools/compare.py --table "$W"/*.json
say "SLICE24_DONE"

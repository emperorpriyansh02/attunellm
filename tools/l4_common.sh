# What the tests of a release on this machine share; sourced by l4_release_*.sh,
# which set RUN (the test's folder name) and HERE. Everything they make stands
# in $W. They may be killed at any moment and go on where they were.
T=${T:-$HOME/attunellm-test}
W=$T/$RUN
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
maths=(--gsm8k "$T/gsm8k" --questions 100)

free_gpu() {
    ollama ps 2> /dev/null | awk '/^attune-/ {print $1}' | xargs -r -n1 ollama stop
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

build() {
    say "build"
    cargo build --release -p attunellm-cli --features attunellm-cli/cuda,attunellm-cuda/cuda > "$W/build.log" 2>&1 || { say "BUILD FAILED"; grep -E "^error" -A8 "$W/build.log" | head -40; exit 1; }
    "$NEW" --version
}
gputests() { # all of them, with a guard around every buffer; kept for this commit
    grep -q "$(git rev-parse HEAD)" "$W/gputests.ok" 2> /dev/null && { say "have the GPU tests"; return; }
    say "GPU tests"; free_gpu
    ATTUNELLM_GUARD=1 cargo test --release -p attunellm-cuda --features cuda --no-fail-fast -- --ignored --nocapture --test-threads=1 > "$W/gputests.log" 2>&1
    grep -E "FAILED|panicked at" -A3 "$W/gputests.log" | cut -c1-300
    awk '/^test result/{p+=$4; f+=$6} END{print "GPU TESTS: " p " passed, " f " failed"; exit !p || f}' "$W/gputests.log" && git rev-parse HEAD > "$W/gputests.ok"
}
# The published package of VERSION, as anyone gets it: sets BEFORE
published() {
    local env=$W/pip-$1
    if [ ! -x "$env/bin/attunellm" ]; then
        say "the published package $1"
        "$PY" -m venv "$env" > "$W/pip.log" 2>&1 && "$env/bin/pip" install -q "attunellm==$1" >> "$W/pip.log" 2>&1 || { say "NO PACKAGE: $(tail -1 "$W/pip.log")"; return 1; }
    fi
    BEFORE=$env/bin/attunellm; "$BEFORE" --version
}

# same NAME DIR CHATS OPTIONS...: a model that ran before, by the version
# before and by this one
same() {
    local name=$1 dir=$2 chats=$3; shift 3
    measured "$name" && { say "have $name"; return; }
    [ -e "$dir" ] && [ -x "$BEFORE" ] || { say "SKIP $name: no $dir, or no version before"; return; }
    say "$name: before and now"; free_gpu
    local how="serve --device cuda --served-model-name m --port {port} --model-dir $dir"
    compare "$name" --chats "$chats" "${EXTRA[@]}" --engine "before=$BEFORE $how $*" --engine "attunellm=$NEW $how $*"
}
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
    ollama create "attune-$name" -f "$W/$name.modelfile" > /dev/null 2>&1
    free_gpu
    compare "$name" --name "$repo" --chats "$chats" "${maths[@]}" \
        --engine "attunellm=$OURS --max-batch $chats --model-dir $W/g/$name/$name.gguf" \
        --running "ollama=$OLLAMA attune-$name"
    ollama stop "attune-$name" 2> /dev/null; ollama rm "attune-$name" > /dev/null 2>&1
    [ $had = 0 ] && ollama rm "$repo" > /dev/null 2>&1
}
# model NAME GB REPO CHATS ENGINES OPTIONS...: a safetensors model, by us and
# by those of "vllm sglang" that ENGINES names; the options are ours
model() {
    local name=$1 gb=$2 repo=$3 chats=$4 engines=$5 how=(); shift 5
    measured "$name" && { say "have $name"; return; }
    [ -e "$W/m/$name" ] || room $((gb + 1)) "$name" || return
    say "$name: $repo"
    if ! fetch "$repo" "$W/m/$name" > "$W/$name.fetch.log" 2>&1; then say "SKIP $name: $(tail -1 "$W/$name.fetch.log")"; rm -rf "$W/m/$name"; return; fi
    [[ $engines = *vllm* ]] && how+=(--engine "vllm=${VLLM/ serve/ serve $W/m/$name}")
    [[ $engines = *sglang* ]] && how+=(--engine "sglang=$SGL --model-path $W/m/$name")
    free_gpu
    compare "$name" --name "$repo" --chats "$chats" "${maths[@]}" \
        --engine "attunellm=$OURS --max-batch $chats --model-dir $W/m/$name $*" "${how[@]}"
    [ -n "$KEEP" ] || rm -rf "$W/m/$name"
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

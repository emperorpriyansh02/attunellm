#!/bin/bash
# What 0.1.3 has to pass on this machine before it goes out: all GPU tests,
# models that ran before beside the version before, and Mistrals of every kind
# beside vLLM and Ollama: their speed, their sums, and whether they see, hear
# and write down speech as they should. About three hours, most of it downloads
# of 95 GB, one model at a time, 21 GB of disk at most (36 for the last, which
# is left out where there is less). It may be killed at any moment; run again,
# it goes on where it was. It deletes only what it downloaded.
#
#   bash tools/l4_release_mistral.sh >> ~/attunellm-test/mistral24.log 2>&1
RUN=mistral24
HERE=$(cd "$(dirname "$0")/.." && pwd)
. "$HERE/tools/l4_common.sh"
mkdir -p "$W/senses"
SAID="And so my fellow Americans ask not what your country can do for you ask what you can do for your country"

good() { # whether ours ran to its end there
    "$PY" -c 'import json, sys; sys.exit("error" in json.load(open(sys.argv[1]))["engines"].get("attunellm", {"error": 0}))' "$W/$1.json" 2> /dev/null
}

# mistral NAME GB REPO CHATS SENSES VLLM OPTIONS...: everything about one model
# while it is on the disk. CHATS 0: no speed, only its senses. VLLM: what it
# needs besides, or "no" for a model it is not asked about. The options are ours.
mistral() {
    local name=$1 gb=$2 repo=$3 chats=$4 senses=$5 beside=$6 dir=$W/m/$1 mine how=(); shift 6
    [ -e "$W/$name.done" ] && { say "have $name"; return; }
    [ -e "$dir" ] || room $((gb + 1)) "$name" || return
    say "$name: $repo"
    if ! fetch "$repo" "$dir" "${ONLY[@]}" > "$W/$name.fetch.log" 2>&1; then say "SKIP $name: $(tail -1 "$W/$name.fetch.log")"; rm -rf "$dir"; return; fi
    local model=$dir
    ls "$dir"/*.gguf > /dev/null 2>&1 && model=$(ls "$dir"/*.gguf | grep -v mmproj | head -1)
    mine="$OURS --model-dir $model $*"
    [ "$beside" = no ] || how=(--engine "vllm=${VLLM/ serve/ serve $dir} $beside")
    if [ "$chats" != 0 ] && ! measured "$name"; then
        free_gpu
        compare "$name" --name "$repo" --chats "$chats" "${maths[@]}" --engine "attunellm=$mine --max-batch $chats" "${how[@]}"
    fi
    if [ -n "$senses" ] && ! good "senses/$name"; then
        say "$name: its senses"; free_gpu
        "$PY" tools/senses.py --out "$W/senses/$name.json" --port $PORT $senses --said "$SAID" \
            --engine "attunellm=$mine --max-batch 4" "${how[@]}"
    fi
    { [ "$chats" = 0 ] || measured "$name"; } && { [ -z "$senses" ] || good "senses/$name"; } && touch "$W/$name.done"
    [ -e "$W/$name.done" ] && rm -rf "$dir"
}

say "$(git log --oneline -1)"; df -h "$W" | tail -1; free -g | sed -n 2p
build
gputests
say "GPUTESTS_DONE"
published 0.1.2 || published 0.1.1 || published 0.1.0
[ -s "$W/jfk.wav" ] || curl -sfL -o "$W/jfk.wav" https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.wav || say "NO CLIP"
SEE="--see 20" HEAR="--hear $W/jfk.wav" WRITE="--transcribe $W/jfk.wav"
OWN="--tokenizer-mode mistral --config-format mistral --load-format mistral"

same Qwen3-4B-Instruct-2507 "$T/models/Qwen3-4B-Instruct-2507" 64 --max-context 2048
EXTRA=("${maths[@]}")
same gemma4-12b "$T/models/gemma4-12b-served/gemma4-12b.gguf" 4 --max-batch 4 --max-context 4096 --kv-cache int8
EXTRA=()
say "BEFORE_DONE"
ALL=("*.json" "*.safetensors" "*.jinja" "*.txt")
ONLY=("${ALL[@]}")
mistral ministral3-3b 10 mistralai/Ministral-3-3B-Instruct-2512 16 "$SEE" "$OWN"
mistral voxtral-mini 19 mistralai/Voxtral-Mini-3B-2507 16 "$HEAR $WRITE" "$OWN"
mistral voxtral-realtime 18 mistralai/Voxtral-Mini-4B-Realtime-2602 0 "$WRITE" "$OWN"
mistral ministral3-8b 21 mistralai/Ministral-3-8B-Instruct-2512 16 "$SEE" "$OWN"
mistral nemo-fp8 14 mistralai/Mistral-Nemo-Instruct-FP8-2407 8 "" "$OWN"
file ministral3-14b-gguf 9 hf.co/mistralai/Ministral-3-14B-Instruct-2512-GGUF:Q4_K_M 8
file devstral2-24b-gguf 15 hf.co/unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF:Q4_K_M 2
ONLY=("*Q4_K_M.gguf" "*mmproj*")
mistral ministral3-14b-sees 10 mistralai/Ministral-3-14B-Instruct-2512-GGUF 0 "$SEE" no
ONLY=("*UD-Q4_K_XL.gguf" "mmproj-F16.gguf")
mistral small32-24b-sees 17 unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF 0 "$SEE" no
# Mistral Small 4, 119 billion weights: what does not fit the GPU waits in the computer's memory.
SMALL4=
if [ "$(free -g | awk 'NR == 2 {print $7}')" -ge 45 ]; then
    SMALL4=small4
    ONLY=("*UD-IQ2_XXS.gguf")
    mistral small4 35 unsloth/Mistral-Small-4-119B-2603-GGUF 1 "" no
    [ -s "$W/small4.json" ] || SMALL4=
else
    say "SKIP small4: needs 45 GB of free memory"
fi

say "RESULTS"
"$PY" tools/compare.py --table "$W"/*.json
for f in "$W"/senses/*.json; do echo "-- $f"; cut -c1-1500 "$f" | tr -d '\n' | tr -s ' ' | cut -c1-1500; echo; done
"$PY" tools/l4_gate.py "$W" Qwen3-4B-Instruct-2507 gemma4-12b ministral3-3b voxtral-mini ministral3-8b nemo-fp8 ministral3-14b-gguf devstral2-24b-gguf \
    senses/ministral3-3b senses/voxtral-mini senses/voxtral-realtime senses/ministral3-8b senses/ministral3-14b-sees senses/small32-24b-sees $SMALL4
say "MISTRAL24_DONE"

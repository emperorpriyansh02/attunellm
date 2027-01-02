#!/bin/bash
# What 0.1.2 has to pass on this machine before it goes out: all GPU tests,
# models that ran before beside the version before, and Gemmas of every kind
# beside vLLM and Ollama: their speed, their sums, and whether they see, hear
# and embed as they should. About three hours, most of it downloads of 90 GB,
# one model at a time, 20 GB of disk at most. It may be killed at any moment;
# run again, it goes on where it was. It deletes only what it downloaded.
#
#   bash tools/l4_release_gemma.sh >> ~/attunellm-test/gemma23.log 2>&1
RUN=gemma23
HERE=$(cd "$(dirname "$0")/.." && pwd)
. "$HERE/tools/l4_common.sh"
mkdir -p "$W/senses" "$W/drafts"
SAID="And so my fellow Americans ask not what your country can do for you ask what you can do for your country"

good() { # whether ours ran to its end there
    "$PY" -c 'import json, sys; sys.exit("error" in json.load(open(sys.argv[1]))["engines"].get("attunellm", {"error": 0}))' "$W/$1.json" 2> /dev/null
}

# gemma NAME GB REPO CHATS SENSES ASSISTANT OPTIONS...: everything about one
# model while it is on the disk. CHATS 0: no speed, only its senses. The
# options are ours.
gemma() {
    local name=$1 gb=$2 repo=$3 chats=$4 senses=$5 helper=$6 dir=$W/m/$1 mine theirs; shift 6
    [ -e "$W/$name.done" ] && { say "have $name"; return; }
    [ -e "$dir" ] || room $((gb + 1)) "$name" || return
    say "$name: $repo"
    if ! fetch "$repo" "$dir" ${ONLY:+"$ONLY"} > "$W/$name.fetch.log" 2>&1; then say "SKIP $name: $(tail -1 "$W/$name.fetch.log")"; rm -rf "$dir"; return; fi
    local model=$dir
    [ -n "$ONLY" ] && model=$(ls "$dir"/*.gguf | grep -v mmproj | head -1)
    mine="$OURS --model-dir $model $*"
    theirs=${VLLM/ serve/ serve $dir}
    if [ "$chats" != 0 ] && ! measured "$name"; then
        free_gpu
        local how=(); [ -n "$ONLY" ] || how=(--engine "vllm=$theirs")
        compare "$name" --name "$repo" --chats "$chats" "${maths[@]}" --engine "attunellm=$mine --max-batch $chats" "${how[@]}"
    fi
    if [ -n "$senses" ] && ! good "senses/$name"; then
        say "$name: its senses"; free_gpu
        local how=(); [ -n "$ONLY" ] || [[ $senses = *--write* ]] || how=(--engine "vllm=$theirs")
        [[ $senses = *--embed* ]] && how=(--engine "vllm=${theirs/ --max-model-len 4096/} --runner pooling")
        "$PY" tools/senses.py --out "$W/senses/$name.json" --port $PORT ${senses//MODEL/$dir} --said "$SAID" \
            --engine "attunellm=$mine --max-batch 4" "${how[@]}"
    fi
    if [ -n "$helper" ] && ! good "drafts/$name"; then
        say "$name: with $helper"
        if fetch "$helper" "$dir-helper" > "$W/$name-helper.fetch.log" 2>&1; then
            free_gpu
            "$PY" tools/l4_drafts.py --out "$W/drafts/$name.json" --port $PORT \
                --engine "attunellm=$mine --max-batch 8 --draft-model $dir-helper" --engine "plain=$mine --max-batch 8" \
                --engine "vllm=$theirs --speculative-config '{\"method\":\"mtp\",\"model\":\"$dir-helper\",\"num_speculative_tokens\":4}'"
        else
            say "SKIP $helper: $(tail -1 "$W/$name-helper.fetch.log")"
        fi
        rm -rf "$dir-helper"
    fi
    { [ "$chats" = 0 ] || measured "$name"; } && { [ -z "$senses" ] || good "senses/$name"; } && touch "$W/$name.done"
    rm -rf "$dir"
}

say "$(git log --oneline -1)"; df -h "$W" | tail -1
build
gputests
say "GPUTESTS_DONE"
published 0.1.1 || published 0.1.0
[ -s "$W/jfk.wav" ] || curl -sfL -o "$W/jfk.wav" https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.wav || say "NO CLIP"
SEE="--see 20" HEAR="--hear $W/jfk.wav"

same Qwen3-4B-Instruct-2507 "$T/models/Qwen3-4B-Instruct-2507" 64 --max-context 2048
EXTRA=("${maths[@]}")
same gemma4-12b "$T/models/gemma4-12b-served/gemma4-12b.gguf" 4 --max-batch 4 --max-context 4096 --kv-cache int8
EXTRA=()
say "BEFORE_DONE"
gemma diffusion 19 nvidia/diffusiongemma-26B-A4B-it-NVFP4 8 "$SEE" ""
gemma gemma4-12b-w4a16 11 google/gemma-4-12B-it-qat-w4a16-ct 16 "$SEE $HEAR" google/gemma-4-12B-it-assistant
gemma gemma4-e2b 11 google/gemma-4-E2B-it 16 "$SEE $HEAR" google/gemma-4-E2B-it-assistant
file gemma4-31b-gguf 19 hf.co/google/gemma-4-31B-it-qat-q4_0-gguf 2
ONLY="*.gguf" gemma gemma4-12b-gguf 8 google/gemma-4-12B-it-qat-q4_0-gguf 0 "$SEE $HEAR" ""
gemma gemma3n-e2b 11 unsloth/gemma-3n-E2B-it 16 "$SEE $HEAR" ""
gemma gemma3-4b 9 unsloth/gemma-3-4b-it 16 "$SEE" ""
gemma embeddinggemma 2 unsloth/embeddinggemma-300m 0 "--embed" ""
gemma t5gemma 1 jordimas/t5gemma-s-s-ul2 0 "--write MODEL" ""

say "RESULTS"
"$PY" tools/compare.py --table "$W"/*.json
for f in "$W"/senses/*.json; do echo "-- $f"; cut -c1-1500 "$f" | tr -d '\n' | tr -s ' ' | cut -c1-1500; echo; done
"$PY" tools/l4_gate.py "$W" Qwen3-4B-Instruct-2507 gemma4-12b diffusion gemma4-12b-w4a16 gemma4-e2b gemma4-31b-gguf gemma3n-e2b gemma3-4b \
    senses/diffusion senses/gemma4-12b-w4a16 senses/gemma4-e2b senses/gemma4-12b-gguf senses/gemma3n-e2b senses/gemma3-4b \
    senses/embeddinggemma senses/t5gemma drafts/gemma4-12b-w4a16 drafts/gemma4-e2b
say "GEMMA23_DONE"

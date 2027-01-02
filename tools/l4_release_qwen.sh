#!/bin/bash
# What 0.1.1 has to pass on this machine before it goes out: all GPU tests,
# models that ran before beside the published 0.1.0, and the new Qwens beside
# the other engines. About three hours, most of it downloads of 86 GB, one model
# at a time; Qwen4 needs 30 GB of disk for a while. It may be killed at any
# moment; run again, it goes on where it was. It deletes only what it
# downloaded.
#
#   bash tools/l4_release_qwen.sh >> ~/attunellm-test/qwen22.log 2>&1
RUN=qwen22
HERE=$(cd "$(dirname "$0")/.." && pwd)
. "$HERE/tools/l4_common.sh"

# Speculative decoding like for like: the same EAGLE-3 model and 5 guesses in
# each engine, then what each does with repeated text, and ours with both at
# once. By itself SGLang would guess 3 tokens with this model, and answer 48
# requests at a time. 35 minutes.
drafts() {
    local out=$W/drafts/eagle3.json q=$T/models/Qwen3-4B-Instruct-2507 head=$T/models/Qwen3-4B-Instruct-2507-Eagle3
    mkdir -p "$W/drafts"
    [ -e "$q" ] || { say "SKIP drafts: no $q"; return; }
    if [ ! -e "$head/model.safetensors" ]; then
        head=$W/eagle3-head
        fetch taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3 "$head" > "$W/eagle3.fetch.log" 2>&1 || { say "SKIP drafts: $(tail -1 "$W/eagle3.fetch.log")"; return; }
    fi
    say "speculative decoding, like for like"; free_gpu
    local ours="$NEW serve --device cuda --served-model-name m --max-context 2048 --port {port} --model-dir $q"
    local vllm="$T/vllm-env/bin/vllm serve $q --served-model-name m --max-model-len 2048 --host 127.0.0.1 --port {port}"
    local sgl="$T/sglang-env/bin/python -m sglang.launch_server --model-path $q --served-model-name m --context-length 2048 --max-running-requests 64 --host 127.0.0.1 --port {port}"
    "$PY" tools/l4_drafts.py --out "$out" --port $PORT --users 1,8,64 \
        --engine "attunellm-eagle3=$ours --draft-model $head --draft-match 100000 --draft-own-text" \
        --engine "vllm-eagle3=$vllm --speculative-config '{\"method\":\"eagle3\",\"model\":\"$head\",\"num_speculative_tokens\":5}'" \
        --engine "sglang-eagle3=$sgl --speculative-algorithm EAGLE3 --speculative-draft-model-path $head --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6" \
        --engine "attunellm=$ours --draft-model $head" \
        --engine "attunellm-text=$ours --draft-tokens 16 --draft-own-text" \
        --engine "vllm-text=$vllm --speculative-config '{\"method\":\"ngram\",\"num_speculative_tokens\":16,\"prompt_lookup_min\":2,\"prompt_lookup_max\":5}'" \
        --engine "sglang-text=$sgl --speculative-algorithm NGRAM --speculative-num-draft-tokens 16"
    grep -h "^drafts:" "$out".attunellm*.log | tail -3
}

say "$(git log --oneline -1)"; df -h "$W" | tail -1
build
gputests
say "GPUTESTS_DONE"
published 0.1.0

parts qwen4-35b 29 unsloth/Qwen4-35B-A3B-GGUF UD-IQ3_XXS 4
same Qwen3.5-0.8B "$T/models/Qwen3.5-0.8B" 64 --max-context 2048
same Qwen3-4B-Instruct-2507 "$T/models/Qwen3-4B-Instruct-2507" 64 --max-context 2048
EXTRA=("${maths[@]}")
same gemma4-12b "$T/models/gemma4-12b-served/gemma4-12b.gguf" 4 --max-batch 4 --max-context 4096 --kv-cache int8
same claude-27b "$T/models/claude-27b-served/claude-27b.gguf" 2 --max-batch 2 --max-context 4096 --kv-cache int8
EXTRA=()
say "BEFORE_DONE"
drafts
say "DRAFTS_DONE"
file gguf-qwen38-27b 17 hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M 4
file gguf-35b-moe 18 hf.co/unsloth/Qwen3.6-35B-A3B-GGUF:UD-IQ4_XS 4
model awq-qwen38-27b 21 cyankiwi/Qwen3.8-27B-AWQ-INT4 16 "vllm sglang"

say "RESULTS"
"$PY" tools/compare.py --table "$W"/*.json
[ -s "$W/drafts/eagle3.json" ] && "$PY" tools/l4_drafts.py --table "$W/drafts/eagle3.json"
"$PY" tools/l4_gate.py "$W" qwen4-35b Qwen3.5-0.8B Qwen3-4B-Instruct-2507 gemma4-12b claude-27b gguf-qwen38-27b gguf-35b-moe awq-qwen38-27b drafts/eagle3
say "QWEN22_DONE"

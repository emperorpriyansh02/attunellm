#!/bin/bash
# What 0.1.1 has to pass on this machine before it goes out: all GPU tests,
# models that ran before beside the published 0.1.0, and the new Qwens beside
# the other engines. About two and a half hours, most of it downloads of 86 GB,
# one model at a time; Qwen4 needs 30 GB of disk for a while. It may be killed
# at any moment; run again, it goes on where it was. It deletes only what it
# downloaded.
#
#   bash tools/l4_release_qwen.sh >> ~/attunellm-test/qwen22.log 2>&1
RUN=qwen22
HERE=$(cd "$(dirname "$0")/.." && pwd)
. "$HERE/tools/l4_common.sh"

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
file gguf-qwen38-27b 17 hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M 4
file gguf-35b-moe 18 hf.co/unsloth/Qwen3.6-35B-A3B-GGUF:UD-IQ4_XS 4
model awq-qwen38-27b 21 cyankiwi/Qwen3.8-27B-AWQ-INT4 16 "vllm sglang"

say "RESULTS"
"$PY" tools/compare.py --table "$W"/*.json
"$PY" tools/l4_gate.py "$W" qwen4-35b Qwen3.5-0.8B Qwen3-4B-Instruct-2507 gemma4-12b claude-27b gguf-qwen38-27b gguf-35b-moe awq-qwen38-27b
say "QWEN22_DONE"

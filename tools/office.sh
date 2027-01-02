#!/bin/bash
# The tests of the next three releases on this machine, one after another:
#
#   bash tools/office.sh kernels   every GPU test of the newest version (15 min)
#   bash tools/office.sh 22        what 0.1.1 has to pass: Qwen (3 h, 30 GB of disk)
#   bash tools/office.sh 23        what 0.1.2 has to pass: Gemma (3 h, 20 GB)
#   bash tools/office.sh 24        what 0.1.3 has to pass: Mistral (3 h, 21 GB)
#   bash tools/office.sh all       all of that, in this order
#   bash tools/office.sh status    how far they are, and what they found
#
# Each test runs the commit it is for, in a checkout of its own under
# ~/attunellm-test/src. Any of them may be stopped at any moment; the same
# command goes on where it was. They delete only what they downloaded.
T=${T:-$HOME/attunellm-test}
HERE=$(cd "$(dirname "$0")/.." && pwd)
QWEN=1fdf3a4 GEMMA=8109a80
mkdir -p "$T/src" "$T/target"
say() { echo "=== $(date -u +%H:%M) $*"; }

# The checkout of commit $2 for test $1; all share what they build.
checkout() {
    local dir=$T/src/$1
    if [ "$(git -C "$dir" rev-parse HEAD 2> /dev/null)" != "$(git -C "$HERE" rev-parse "$2^{commit}" 2> /dev/null)" ]; then
        git -C "$HERE" cat-file -e "$2^{commit}" 2> /dev/null || git -C "$HERE" fetch -q origin test/l4-22b test/l4-23 || return 1
        rm -rf "$dir"; git -C "$HERE" worktree prune
        git -C "$HERE" worktree add -q --detach "$dir" "$2" || return 1
    fi
    [ -e "$dir/target" ] || ln -s "$T/target" "$dir/target"
    cd "$dir" || return 1
}

run() {
    case $1 in
        22) checkout qwen22 $QWEN && bash tools/l4_release_qwen.sh 2>&1 | tee -a "$T/qwen22.log" ;;
        23) checkout gemma23 $GEMMA && bash tools/l4_release_gemma.sh 2>&1 | tee -a "$T/gemma23.log" ;;
        24) checkout mistral24 "$(git -C "$HERE" rev-parse HEAD)" && bash tools/l4_release_mistral.sh 2>&1 | tee -a "$T/mistral24.log" ;;
        kernels)
            checkout mistral24 "$(git -C "$HERE" rev-parse HEAD)" && (
                RUN=mistral24 HERE=$PWD; . tools/l4_common.sh; build; gputests; say KERNELS_DONE
            ) 2>&1 | tee -a "$T/kernels.log" ;;
        *) sed -n 2,14p "$HERE/tools/office.sh"; return 2 ;;
    esac
}

status() {
    local name done
    for name in kernels qwen22 gemma23 mistral24; do
        [ -s "$T/$name.log" ] || { echo "$name: not started"; continue; }
        done=$(grep -ciE '^=== [0-9:]+ [A-Z0-9]+[0-9]_DONE|KERNELS_DONE' "$T/$name.log")
        echo "$name: $([ "$done" -gt 0 ] && echo finished || echo "at: $(grep '^===' "$T/$name.log" | tail -1)")"
        grep -E '^GPU TESTS:' "$T/$name.log" | tail -1
        grep -E '^GATE:' "$T/$name.log" | tail -1
        # Of the last time through only.
        tac "$T/$name.log" | sed '/^=== .*RESULTS/q' | tac | grep -E '^(FAIL|BEHIND|NOTE) ' | head -40
        grep -E '^=== [0-9:]+ (SKIP|BUSY|BUILD FAILED|NO )' "$T/$name.log" | sort -u | tail -12
    done
}

case ${1:-} in
    status) status ;;
    all) for t in kernels 22 23 24; do run $t; done; status ;;
    *) run "${1:-}" ;;
esac

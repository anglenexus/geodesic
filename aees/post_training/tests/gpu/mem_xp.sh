#!/usr/bin/env bash
# Training memory on one 8xH100 node, TP4 + SP + DP2 at a 65,536-token pass: the plain setup against
# --recompute-num-layers 2/4/8 and --logits-chunk-size 8192/16384/32768 (grpo/logits_chunk.patch: the 65,536-token
# pass in 8/4/2 chunks). One GRPO step on
# E1's synthetic 160-trajectory batch (TB 2.1 lengths, one 65,536-token trajectory), same starting adapter in every
# case. Per case: PyTorch's allocator statistics per rank and phase (grpo/mem_probe.py), the training step's
# allocation history on the first rank of each DP group, GPU memory used every 100 ms (nvidia-smi), the near-OOM
# refusals torch_memory_saver logs, and the LoRA gradient, compared with the plain case (grad_compare.py).
#
#   bash tests/gpu/mem_xp.sh                     # every case, then tests/gpu/mem_report.py
#   CASES="c0 c3" bash tests/gpu/mem_xp.sh       # a subset (finished cases are skipped)
#
# Case = name:recompute layers per checkpoint:logits chunk (0 = off). Needs setup.sh steps 2-4, 6, 7, 9, 10.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)                # aees/post_training
source "$HERE/configs/pins.sh"
DATA=${DATA:-/data}
ROOT=${ROOT:-$DATA/ckpt/memxp}
CROOT=/root/ckpt/${ROOT#"$DATA/ckpt/"}
INIT=${INIT:-/root/models/qfunc_h1115}
ALL="c0:1:0 c3:2:8192 c1:2:0 c2:1:8192 c6:4:0 c7:8:0 c4:1:16384 c5:1:32768"   # in this order; the fast ones first
CASES=${CASES:-c0 c3 c1 c2}
PATCHES="$HERE/grpo/aux_reward.patch $HERE/grpo/resubmit_group.patch $HERE/grpo/logits_chunk.patch"
IMG() { docker run --rm -v "$DATA/ckpt:/root/ckpt" -v "$DATA/src/miles:/root/miles" -v "$HERE:/root/post_training" "$MILES_IMAGE" "$@"; }

# The Miles patches setup.sh step 6 applies, reapplied only if one is missing.
git -C "$DATA/src/miles" apply --check -R $PATCHES 2>/dev/null \
  || { git -C "$DATA/src/miles" checkout -- . && git -C "$DATA/src/miles" clean -fdq miles tests \
       && git -C "$DATA/src/miles" apply $PATCHES; }

mkdir -p "$ROOT"
if [ ! -f "$ROOT/rollout_0.pt" ]; then
  IMG bash -c "pip install -e /root/miles --no-deps -q && PYTHONPATH=/root/miles python3 \
    /root/post_training/tests/gpu/e1_rollout.py $CROOT/rollout_0.pt"
  for i in $(seq 20); do printf '{"prompt": "x%s", "metadata": {}}\n' "$i"; done > "$ROOT/prompts.jsonl"
fi

COMPARE=""
for c in $ALL; do
  IFS=: read -r name rl chunk <<< "$c"
  [[ " $CASES " == *" $name "* ]] || continue
  W=$ROOT/$name
  if [ -f "$W/save/mem/rank0.json" ]; then echo "MEM_CASE $name: done before, skipped"; continue; fi
  sudo rm -rf "$W"; mkdir -p "$W"
  # unix time (the probe's clock), gpu, used MiB, total MiB
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits -lms 100 \
    | while read -r l; do echo "$(date +%s.%N), $l"; done > "$W/gpu_mem.csv" &
  SMI=$!
  start=$(date +%s)
  NODE_PROFILE=h100x8 TP=4 CP=1 RECOMPUTE_NUM_LAYERS=$rl LOGITS_CHUNK=$chunk NUM_ROLLOUT=1 \
    SAVE_INTERVAL=1000 INIT_ADAPTER=$INIT PROMPT_DATA=$CROOT/prompts.jsonl SAVE_DIR=$CROOT/$name/save \
    MILES_EXTRA="--debug-train-only --load-debug-rollout-data $CROOT/rollout_{rollout_id}.pt \
--custom-megatron-before-log-prob-hook-path grpo.mem_probe.before_log_prob \
--custom-megatron-before-train-step-hook-path grpo.mem_probe.before_train_step" \
    bash "$HERE/scripts/run.sh" grpo > "$W/run.log" 2>&1 && rc=0 || rc=$?
  kill $SMI 2>/dev/null || true; pkill -f "nvidia-smi --query-gpu=index,memory.used" || true
  echo "MEM_CASE $name recompute_num_layers=$rl logits_chunk=$chunk exit=$rc ranks=$(ls "$W/save/mem" 2>/dev/null | grep -c json) \
grad_ranks=$(ls "$W/save/grad_dump" 2>/dev/null | wc -l) secs=$(( $(date +%s) - start ))"
  [ "$rc" = 0 ] || grep -E "Error|error:|Traceback|OutOfMemory" "$W/run.log" | grep -v -i warn | tail -5
  # on the CPU while the next case trains: this case's report, and its gradient against c0's
  IMG python3 /root/post_training/tests/gpu/mem_report.py $CROOT --case $name > "$W/report.txt" 2>&1 &
  if [ "$name" != c0 ] && [ -f "$ROOT/c0/save/grad_dump/rank0.pt" ]; then
    mkdir -p "$ROOT/cmp_$name"; ln -sfn ../c0 "$ROOT/cmp_$name/c0"; ln -sfn ../$name "$ROOT/cmp_$name/$name"
    IMG python3 /root/post_training/tests/gpu/grad_compare.py $CROOT/cmp_$name --ref c0 > "$ROOT/cmp_$name/compare.txt" 2>&1 &
    COMPARE="$COMPARE $!"
  fi
done
wait
IMG python3 /root/post_training/tests/gpu/mem_report.py $CROOT | tee "$ROOT/report.txt"
for n in c1 c2 c3 c4 c5 c6 c7; do [ -f "$ROOT/cmp_$n/compare.txt" ] && { echo "== gradient $n vs c0"; grep -E "grad norm|whole gradient|tokens|copies|starting" "$ROOT/cmp_$n/compare.txt"; }; done
echo MEMXP_DONE

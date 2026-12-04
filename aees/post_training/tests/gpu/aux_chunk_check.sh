#!/usr/bin/env bash
# Run 3 check on one 8xH100 node: the auxiliary reward (β = 0.91 on thinking and reply, Q-function qfunc_h1115) with
# the logits unchunked (a0) and in 4 chunks of the 65,536-token pass (a4), on TP4 + SP + DP2 at 65k. One GRPO step on
# a small batch: one group of 8 trajectories (one of 65,536 tokens, tool/terminal output rows in each), 4 passed /
# 4 failed. Per case: A^Q and the advantages (grpo/aux_dump_hook.py), the memory record (grpo/mem_probe.py) and the
# LoRA gradient. Then tests/gpu/aux_compare.py (A^Q, masking) and grad_compare.py (gradient), a4 against a0.
#
#   bash tests/gpu/aux_chunk_check.sh
#   CASE_SPECS="a0b:0" CMP=a0b bash tests/gpu/aux_chunk_check.sh   # a repeat of a0: the run-to-run floor
#
# Case = name:logits chunk (0 = off). Needs setup.sh steps 2-4, 6, 7, 9, 10 (the Q-function adapter).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)                # aees/post_training
source "$HERE/configs/pins.sh"
DATA=${DATA:-/data}
ROOT=${ROOT:-$DATA/ckpt/auxchunk}
CROOT=/root/ckpt/${ROOT#"$DATA/ckpt/"}
INIT=${INIT:-/root/models/qfunc_h1115}
ALL=${CASE_SPECS:-"a0:0 a4:16384"}
CMP=${CMP:-a4}                                       # the case compared with a0
LENGTHS=65536,4000,6000,8000,3000,5000,7000,2000
REWARDS=1,0,1,0,1,0,1,0
IMG() { docker run --rm -v "$DATA/ckpt:/root/ckpt" -v "$DATA/src/miles:/root/miles" -v "$HERE:/root/post_training" "$MILES_IMAGE" "$@"; }

# The three Miles patches, applied fresh (setup.sh step 6 does the same).
git -C "$DATA/src/miles" checkout -- . && git -C "$DATA/src/miles" clean -fdq miles tests \
  && git -C "$DATA/src/miles" apply "$HERE/grpo/aux_reward.patch" "$HERE/grpo/resubmit_group.patch" "$HERE/grpo/logits_chunk.patch"

mkdir -p "$ROOT"
if [ ! -f "$ROOT/rollout_0.pt" ]; then
  IMG bash -c "pip install -e /root/miles --no-deps -q && PYTHONPATH=/root/miles python3 \
    /root/post_training/tests/gpu/e1_rollout.py $CROOT/rollout_0.pt --lengths $LENGTHS --rewards $REWARDS"
  echo '{"prompt": "x", "metadata": {}}' > "$ROOT/prompts.jsonl"
fi

for c in $ALL; do
  IFS=: read -r name chunk <<< "$c"
  W=$ROOT/$name
  if [ -f "$W/save/aux_dump/rank0.pt" ]; then echo "AUX_CASE $name: done before, skipped"; continue; fi
  sudo rm -rf "$W"; mkdir -p "$W"
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits -lms 100 \
    | while read -r l; do echo "$(date +%s.%N), $l"; done > "$W/gpu_mem.csv" &
  start=$(date +%s)
  NODE_PROFILE=h100x8 TP=4 CP=1 LOGITS_CHUNK=$chunk AUX=1 AUX_BETA=0.91 Q_TEACHER=qfunc_h1115 \
    NUM_ROLLOUT=1 ROLLOUT_BATCH=1 N_SAMPLES=8 GLOBAL_BATCH=8 SAVE_INTERVAL=1000 INIT_ADAPTER=$INIT \
    PROMPT_DATA=$CROOT/prompts.jsonl SAVE_DIR=$CROOT/$name/save \
    MILES_EXTRA="--debug-train-only --load-debug-rollout-data $CROOT/rollout_{rollout_id}.pt \
--custom-megatron-before-log-prob-hook-path grpo.aux_dump_hook.before_log_prob \
--custom-megatron-before-train-step-hook-path grpo.aux_dump_hook.before_train_step" \
    bash "$HERE/scripts/run.sh" grpo > "$W/run.log" 2>&1 && rc=0 || rc=$?
  pkill -f "nvidia-smi --query-gpu=index,memory.used" || true
  echo "AUX_CASE $name logits_chunk=$chunk exit=$rc aux_ranks=$(ls "$W/save/aux_dump" 2>/dev/null | wc -l) \
grad_ranks=$(ls "$W/save/grad_dump" 2>/dev/null | wc -l) secs=$(( $(date +%s) - start ))"
  [ "$rc" = 0 ] || { grep -E "Error|error:|Traceback|OutOfMemory" "$W/run.log" | grep -v -i warn | tail -5; exit 1; }
done

mkdir -p "$ROOT/cmp_$CMP"; ln -sfn ../a0 "$ROOT/cmp_$CMP/a0"; ln -sfn ../$CMP "$ROOT/cmp_$CMP/$CMP"
IMG python3 /root/post_training/tests/gpu/mem_report.py $CROOT | tee "$ROOT/report.txt"
IMG python3 /root/post_training/tests/gpu/aux_compare.py $CROOT --ref a0 --case $CMP | tee "$ROOT/aux_compare_$CMP.txt"
IMG python3 /root/post_training/tests/gpu/grad_compare.py $CROOT/cmp_$CMP --ref a0 | tee "$ROOT/grad_compare_$CMP.txt"
echo AUXCHECK_DONE

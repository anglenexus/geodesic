#!/usr/bin/env bash
# Gradient check across parallel layouts: one GRPO step's LoRA gradient on a small fixed batch (one group of 8
# trajectories, 2.2k-3.8k tokens, random token ids, 4 passed / 4 failed), from the same starting adapter, under each
# layout. tests/gpu/grad_compare.py then compares every layout with the one-GPU reference (no parallelism).
#
#   bash tests/gpu/grad_check.sh                       # every case, then the comparison
#   CASES="ref tp4_cp2" bash tests/gpu/grad_check.sh   # a subset (finished cases are skipped)
#
# Case = name:GPUs:TP:CP:max tokens per GPU. A micro-batch holds max tokens x CP, so 4096 (CP1) and 2048 (CP2) keep
# one trajectory per micro-batch; 8192 packs several (the packed path of the DeltaNet context-parallel code).
# Sequence parallel is on whenever TP > 1 (configs/common.sh). Needs setup.sh steps 2-4, 6, 7, 9 and 10.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)                # aees/post_training
source "$HERE/configs/pins.sh"
DATA=${DATA:-/data}
ROOT=$DATA/ckpt/gradcheck
INIT=${INIT:-/root/models/qfunc_h1115}   # the same starting adapter everywhere (B != 0: A gets a gradient); Miles key layout
ALL="ref:1:1:1:4096 tp4:4:4:1:4096 tp4_dp2:8:4:1:4096 tp4_cp2:8:4:2:2048 tp4_cp2_packed:8:4:2:8192 tp1_cp2:2:1:2:2048
     ref_packed:1:1:1:8192 tp4_packed:4:4:1:8192"   # the last two: the same layouts packed (noise floor)
CASES=${CASES:-ref tp4 tp4_dp2 tp4_cp2 tp4_cp2_packed tp1_cp2}
LENGTHS=2200,2600,3000,3400,3800,2400,3200,3600
REWARDS=1,0,1,0,1,0,1,0

# The Miles patches setup.sh step 6 applies (aux reward + resubmit), reapplied only if either is missing.
{ git -C "$DATA/src/miles" apply --check -R "$HERE/grpo/aux_reward.patch" && \
  git -C "$DATA/src/miles" apply --check -R "$HERE/grpo/resubmit_group.patch"; } 2>/dev/null \
  || { git -C "$DATA/src/miles" checkout -- . && git -C "$DATA/src/miles" clean -fdq miles tests \
       && git -C "$DATA/src/miles" apply "$HERE/grpo/aux_reward.patch" "$HERE/grpo/resubmit_group.patch"; }

mkdir -p "$ROOT"
if [ ! -f "$ROOT/rollout_0.pt" ]; then
  docker run --rm -v "$DATA/ckpt:/root/ckpt" -v "$DATA/src/miles:/root/miles" -v "$HERE:/root/post_training" \
    "$MILES_IMAGE" bash -c "pip install -e /root/miles --no-deps -q && PYTHONPATH=/root/miles python3 \
      /root/post_training/tests/gpu/e1_rollout.py /root/ckpt/gradcheck/rollout_0.pt --lengths $LENGTHS --rewards $REWARDS"
  echo '{"prompt": "x", "metadata": {}}' > "$ROOT/prompts.jsonl"
fi

for c in $ALL; do
  IFS=: read -r name gpus tp cp mt <<< "$c"
  [[ " $CASES " == *" $name "* ]] || continue
  W=$ROOT/$name
  if [ -f "$W/save/grad_dump/rank0.pt" ]; then echo "GRAD_CASE $name: done before, skipped"; continue; fi
  sudo rm -rf "$W"; mkdir -p "$W"                         # the container writes as root
  start=$(date +%s)
  GPUS=$gpus TP=$tp CP=$cp MAX_TOKENS_PER_GPU=$mt NUM_ROLLOUT=1 ROLLOUT_BATCH=1 N_SAMPLES=8 GLOBAL_BATCH=8 \
    SAVE_INTERVAL=1000 INIT_ADAPTER=$INIT PROMPT_DATA=/root/ckpt/gradcheck/prompts.jsonl \
    SAVE_DIR=/root/ckpt/gradcheck/$name/save \
    MILES_EXTRA="--debug-train-only --load-debug-rollout-data /root/ckpt/gradcheck/rollout_{rollout_id}.pt \
--custom-megatron-before-train-step-hook-path grpo.grad_dump_hook.before_train_step" \
    bash "$HERE/scripts/run.sh" grpo > "$W/run.log" 2>&1 && rc=0 || rc=$?
  ranks=$(ls "$W/save/grad_dump" 2>/dev/null | wc -l)
  norm=$(grep -oE "'train/grad_norm': [0-9.e-]+" "$W/save/train.log" 2>/dev/null | tail -1 | grep -oE "[0-9.e-]+$" || true)
  loss=$(grep -oE "pg_loss': [0-9.e-]+" "$W/save/train.log" 2>/dev/null | tail -1 | grep -oE "[0-9.e-]+$" || true)
  echo "GRAD_CASE $name gpus=$gpus tp=$tp cp=$cp max_tokens=$mt exit=$rc ranks_dumped=$ranks grad_norm=$norm pg_loss=$loss secs=$(( $(date +%s) - start ))"
  [ "$rc" = 0 ] || grep -E "Error|error:|Traceback|OutOfMemory" "$W/run.log" | grep -v -i warn | tail -5
done

docker run --rm -v "$DATA/ckpt:/root/ckpt" -v "$HERE:/root/post_training" "$MILES_IMAGE" \
  python3 /root/post_training/tests/gpu/grad_compare.py /root/ckpt/gradcheck --ref ref | tee "$ROOT/compare.txt"

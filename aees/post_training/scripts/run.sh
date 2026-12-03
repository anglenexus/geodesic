#!/usr/bin/env bash
# Start an SFT or GRPO run in the pinned Miles container on this box (one H200, or a node profile).
#
#   SAVE_DIR=/root/ckpt/sft_smoke1  bash scripts/run.sh sft
#   SAVE_DIR=/root/ckpt/grpo_pilot1 bash scripts/run.sh grpo    # needs scripts/agent_server.sh running
#   NODE_PROFILE=h100x8 SAVE_DIR=... bash scripts/run.sh grpo    # one 8xH100 node (configs/h100x8.sh)
#
# Host side: docker run with the data disk mounted, then this same script runs again inside the container:
# start Ray and submit Miles' train_async.py (sft) or train.py (grpo) with configs/common.sh + configs/<mode>.sh.
# Container paths: /root/models, /root/ckpt, /root/miles (pinned source), /root/post_training (this folder).
set -euo pipefail
MODE=${1:?usage: run.sh sft|grpo}
HERE=$(cd "$(dirname "$0")/.." && pwd)                  # aees/post_training
source "$HERE/configs/pins.sh"
DATA=${DATA:-/data}

if [ "${2:-}" != inside ]; then
  exec docker run --rm --gpus all --ipc=host --network host --shm-size 32g \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$DATA/models:/root/models" -v "$DATA/ckpt:/root/ckpt" -v "$DATA/src/miles:/root/miles" \
    -v "$HERE:/root/post_training" -v "$DATA/cache:/root/.cache" \
    -e SAVE_DIR -e SFT_DATA -e PROMPT_DATA -e NUM_ROLLOUT -e INIT_ADAPTER -e SGLANG_MEM -e AGENT_SERVER_URL \
    -e MODEL -e MODEL_TYPE -e MAX_LEN -e SAVE_INTERVAL -e ROLLOUT_BATCH -e N_SAMPLES -e GLOBAL_BATCH -e SGLANG_EXTRA -e RESUME_FROM \
    -e AUX -e AUX_BETA -e Q_TEACHER -e AUX_REPLY_ONLY -e NODE_PROFILE -e MILES_EXTRA \
    -e ACTOR_WORLD_SIZE -e JOURNAL -e JOURNAL_INNER_GENERATE -e TP -e CP -e GPUS -e MAX_TOKENS_PER_GPU -e RECOMPUTE_NUM_LAYERS -e LOGITS_CHUNK \
    "$MILES_IMAGE" bash /root/post_training/scripts/run.sh "$MODE" inside
fi

# --- inside the container ---
pip install -e /root/miles --no-deps -q                 # the pinned source mounted over the image's copy
[ -z "${NODE_PROFILE:-}" ] || source "/root/post_training/configs/$NODE_PROFILE.sh"   # e.g. h100x8, before defaults
STATE="python3 /root/post_training/grpo/run_state.py"
# GRPO resumes by itself (aux_reward_post_train_cost_roi.md, E4): RESUME_FROM=auto (the default) is the newest sealed
# checkpoint in SAVE_DIR, or a fresh start if there is none. On resume, --load becomes a view of the base weights
# plus SAVE_DIR/rollout, where Miles reloads its data cursor from.
if [ "$MODE" = grpo ]; then
  if [ "${RESUME_FROM:-auto}" = auto ]; then
    K=$($STATE latest --save-dir "${SAVE_DIR:?}")
    RESUME_FROM=$([ "$K" -ge 0 ] && echo "$SAVE_DIR/iter_$(printf %07d "$K")/adapter" || true)
  fi
  if [ -n "$RESUME_FROM" ]; then
    LOAD_DIR=$($STATE load-view --base "/root/models/${MODEL:-Qwen3.6-27B}_torch_dist" --save-dir "$SAVE_DIR")
    export LOAD_DIR
  fi
  export RESUME_FROM
fi
source /root/post_training/configs/common.sh
source "/root/post_training/configs/$MODE.sh"
case "$MODE" in
  sft)  SCRIPT=train_async.py; MODE_ARGS=("${SFT_ARGS[@]}" "${OPTIM_ARGS[@]}" "${SAVE_ARGS[@]}") ;;   # as Miles' SFT script
  grpo) SCRIPT=train.py;       MODE_ARGS=("${GRPO_ARGS[@]}" "${OPTIM_ARGS[@]}" "${SAVE_ARGS[@]}") ;; # as Miles' Harbor examples
  *) echo "unknown mode: $MODE (use sft or grpo)"; exit 2 ;;
esac
mkdir -p "$SAVE_DIR"
cp /root/post_training/configs/{pins,common,$MODE}.sh "$SAVE_DIR/"     # the run's exact config, kept with it
[ -z "${NODE_PROFILE:-}" ] || cp "/root/post_training/configs/$NODE_PROFILE.sh" "$SAVE_DIR/"
if [ "$MODE" = grpo ]; then
  # Same arguments and data as when the run started, or no resume (the step count would mean something else).
  printf '%s\n' "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${LORA_ARGS[@]}" "${PERF_ARGS[@]}" "${CLUSTER_ARGS[@]}" \
    "${MODE_ARGS[@]}" > "$SAVE_DIR/miles_args.txt"
  $STATE fingerprint --save-dir "$SAVE_DIR" --args-file "$SAVE_DIR/miles_args.txt" \
    --data "$PROMPT_DATA" /root/post_training/configs/pins.sh ${RESUME_FROM:+--resume} > /dev/null || exit 3
  # Marks where this process starts in the log: monitor/compare.py drops step metrics from before it for the
  # steps this process redoes.
  START=0
  if [[ $RESUME_FROM =~ iter_([0-9]{7}) ]]; then START=$((10#${BASH_REMATCH[1]} + 1)); fi   # Miles' rollout id
  echo "aees-resume start_rollout=$START from=${RESUME_FROM:-fresh} at $(date -u +%FT%TZ)" >> "$SAVE_DIR/train.log"
fi

ray start --head --node-ip-address 127.0.0.1 --num-gpus "${GPUS:-1}" --disable-usage-stats
HARBOR_EXAMPLE=/root/miles/examples/swe-agent-harbor-docker     # swe_agent_function.py, generate.py (GRPO)
# AGENT_TRIAL_TIMEOUT 12 h: counts queue time behind the 16 running trials; Harbor's own timeouts fire first.
# PYTORCH_CUDA_ALLOC_CONF as Miles' Harbor LoRA recipe: variable-length agent batches fragment the pool (step 2 OOMed
# on the 24 GB logits with 44 GB reserved but free); expandable_segments breaks torch_memory_saver under colocate.
ENV='{"env_vars": {"PYTHONPATH": "/root/miles:/root/Megatron-LM:/root/post_training:'"$HARBOR_EXAMPLE"'",
      "CUDA_DEVICE_MAX_CONNECTIONS": "1", "PYTHONUNBUFFERED": "1", "NCCL_NVLS_ENABLE": "0",
      "AGENT_SERVER_URL": "'"${AGENT_SERVER_URL:-http://127.0.0.1:11000}"'",
      "AGENT_TRIAL_TIMEOUT": "43200",
      "MILES_AUX_Q_DIR": "'"${SAVE_DIR%/*}/.aux_q_${SAVE_DIR##*/}"'",
      "ACTOR_WORLD_SIZE": "'"${ACTOR_WORLD_SIZE:-}"'", "INIT_ADAPTER": "'"${INIT_ADAPTER:-}"'",
      "JOURNAL_INNER_GENERATE": "'"${JOURNAL_INNER_GENERATE:-miles.rollout.generate_hub.agentic_tool_call.generate}"'",
      "PYTORCH_CUDA_ALLOC_CONF": "garbage_collection_threshold:0.8,max_split_size_mb:512"}}'
# MILES_AUX_Q_DIR: the aux teacher pass's hidden states (one file per rank and micro-batch; ~4 GB per rank per step
# at TP4, 160 thinking-on trajectories), on the data disk next to the run, not inside it (backups sync the run).
# MILES_EXTRA: extra Miles flags, e.g. for a train-only test (tests/gpu/e1_node8_step.sh).
read -ra EXTRA <<< "${MILES_EXTRA:-}"
ray job submit --address http://127.0.0.1:8265 --runtime-env-json "$ENV" -- \
  python3 "/root/miles/$SCRIPT" "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${LORA_ARGS[@]}" "${PERF_ARGS[@]}" \
  "${CLUSTER_ARGS[@]}" "${MODE_ARGS[@]}" ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee -a "$SAVE_DIR/train.log"

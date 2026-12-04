#!/usr/bin/env bash
# E1 (aux_reward_post_train_cost_roi.md): ONE vanilla GRPO step on one 8xH100 node with configs/h100x8.sh (thinking
# on, 65k, 4 SGLang engines x TP2, trainer TP4 x DP2 on all 8 GPUs). Reports the training-phase time and the peak
# GPU memory. Needs setup.sh steps 2-4, 6, 7, 9 (Miles, image, Qwen3.6-27B, its torch_dist checkpoint).
#
#   bash tests/gpu/e1_node8_step.sh            # train-only: a synthetic 160-trajectory thinking-on batch (no agents)
#   REAL=1 bash tests/gpu/e1_node8_step.sh     # a real step: rollouts through the agent server on :11000 first
#
# Prints E1_STEP_OK with the times Miles logs (perf/*_time, seconds) and the peak memory.used per GPU (MiB).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)                # aees/post_training
source "$HERE/configs/pins.sh"
DATA=${DATA:-/data}
RUN=${RUN:-e1_node8_$(date +%m%d_%H%M)}
W=$DATA/ckpt/$RUN
mkdir -p "$W"
# The Miles patches setup.sh step 6 applies (aux reward + resubmit), reapplied only if either is missing.
{ git -C "$DATA/src/miles" apply --check -R "$HERE/grpo/aux_reward.patch" && \
  git -C "$DATA/src/miles" apply --check -R "$HERE/grpo/resubmit_group.patch"; } 2>/dev/null \
  || { git -C "$DATA/src/miles" checkout -- . && git -C "$DATA/src/miles" clean -fdq miles tests \
       && git -C "$DATA/src/miles" apply "$HERE/grpo/aux_reward.patch" "$HERE/grpo/resubmit_group.patch"; }

export NUM_ROLLOUT=${NUM_ROLLOUT:-1} SAVE_INTERVAL=1      # one step (E4: more), each checkpoint save timed too
EXTRA=""
if [ "${REAL:-0}" != 1 ]; then
  sudo docker run --rm -v "$DATA/ckpt:/root/ckpt" -v "$DATA/src/miles:/root/miles" -v "$HERE:/root/post_training" \
    "$MILES_IMAGE" bash -c "pip install -e /root/miles --no-deps -q && \
      PYTHONPATH=/root/miles python3 /root/post_training/tests/gpu/e1_rollout.py /root/ckpt/$RUN/rollout_0.pt"
  for k in $(seq 1 $((NUM_ROLLOUT - 1))); do sudo ln -sf rollout_0.pt "$W/rollout_$k.pt"; done   # same batch each step
  for i in $(seq 20); do printf '{"prompt": "x%s", "metadata": {}}\n' "$i"; done > "$W/prompts.jsonl"
  export PROMPT_DATA=/root/ckpt/$RUN/prompts.jsonl
  EXTRA="--debug-train-only --load-debug-rollout-data /root/ckpt/$RUN/rollout_{rollout_id}.pt"
fi

nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 2 > "$W/gpu_mem.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT
NODE_PROFILE=h100x8 SAVE_DIR=/root/ckpt/$RUN/save MILES_EXTRA="$EXTRA" bash "$HERE/scripts/run.sh" grpo
kill $SMI 2>/dev/null || true

LOG=$W/save/train.log
times=$(grep -oE "'perf/(train|actor_train|log_probs|teacher_log_probs|step|train_wait|update_weights|save_model|wake_up|sleep)_time': [0-9.]+" "$LOG" \
  | sed -E "s/'perf\/([a-z_]+)': ([0-9.]+)/\1=\2/" | sort -u | paste -sd' ' -)
peak=$(awk -F', ' '{if ($2 > m[$1]) m[$1] = $2} END {for (g in m) printf "gpu%s=%s ", g, m[g]}' "$W/gpu_mem.csv")
[ -n "$times" ] || { echo "E1_STEP_FAILED: no perf times in $LOG"; tail -40 "$LOG"; exit 1; }
# Tokens per trajectory: Miles' rollout/total_lengths (mean over the step's samples), else the synthetic batch's
tok=$(grep -oE "'rollout/total_lengths': [0-9.]+" "$LOG" | tail -1 | grep -oE "[0-9.]+$" || true)
[ -n "$tok" ] || tok=$(sudo docker run --rm -v "$DATA/ckpt:/root/ckpt" "$MILES_IMAGE" python3 -c \
  "import torch; s=torch.load('/root/ckpt/$RUN/rollout_0.pt', weights_only=False)['samples']; print(sum(len(x['tokens']) for x in s)/len(s))")
train=$(sed -nE 's/.*\btrain_time=([0-9.]+).*/\1/p' <<< "$times")
echo "E1_STEP_OK run=$RUN real=${REAL:-0} $times"
echo "E1_PEAK_MIB $peak"
# Baseline (measured): 1xH200, thinking off, vanilla grpoc/grpo10h steps 1-10 (monitor/vanilla_steps.json):
# perf/train_time median 1178.5 s = 19.6 min at 16,375 tokens per trajectory -> 0.450 s per 1k trajectory-tokens
# (160 trajectories); aux (aux_steps.json) 1538.8 s = 25.6 min.
python3 - "$train" "$tok" <<'EOF'
import sys
train, tok = float(sys.argv[1]), float(sys.argv[2])
base_s, base_tok = 1178.5, 16375
per_k = train / (160 * tok / 1000)
print(f"E1_TRAINING train_min={train/60:.2f} usd_per_step={train/3600*11:.2f} tokens_per_traj={tok:,.0f} "
      f"s_per_1k_traj_tokens={per_k:.4f} | baseline_H200 train_min={base_s/60:.2f} tokens_per_traj={base_tok:,} "
      f"s_per_1k_traj_tokens={base_s/(160*base_tok/1000):.4f} usd_per_step={base_s/3600*5.40:.2f} (1xH200 $5.40/h) | "
      f"delta_min={(train-base_s)/60:+.2f} delta_usd={train/3600*11 - base_s/3600*5.40:+.2f}")
EOF

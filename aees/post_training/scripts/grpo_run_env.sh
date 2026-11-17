#!/usr/bin/env bash
# On the GPU node: write $DATA/ckpt/<run>.env, the settings scripts/grpo_launch.sh reads on every (re)launch, for one
# of the three one-node GRPO runs (aux_reward_post_train_cost_roi.md). Thinking on, 65k, 20 tasks x 8 per step,
# 45 agents with containers on this node, training rollouts capped at 15 min, previous-step priorities.
#
#   RUN=grpo_vanilla_1116 PROFILE=vanilla bash scripts/grpo_run_env.sh
#   RUN=grpo_qinit_1116   PROFILE=qinit   bash scripts/grpo_run_env.sh      # policy starts from the Q-function
#   RUN=grpo_aux_1116     PROFILE=aux AUX_BETA=<beta> bash scripts/grpo_run_env.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
DATA=${DATA:-/data}
RUN=${RUN:?set RUN}
PROFILE=${PROFILE:?vanilla, qinit or aux}
SLOTS=${SLOTS:-45}
OUT=$DATA/ckpt/$RUN.env
mkdir -p "$DATA/ckpt"
{
  echo "NODE_PROFILE=h100x8"
  echo "TP=${TP:-4}"
  echo "CP=${CP:-2}"                 # TP4 x CP2 (DP1) with sequence parallel: E1, e4_kill_cp2
  echo "ACTOR_WORLD_SIZE=8"
  echo "NUM_ROLLOUT=${NUM_ROLLOUT:-50}"
  echo "PROMPT_DATA=/root/post_training/data/grpo_train_split1114.jsonl"
  echo "AGENT_SERVER_URL=http://127.0.0.1:11000"
  echo "DEST=${DEST:-s3://aees-grpo-backups-611728564241}"
  echo "SERVICES=\"SANDBOX_DATA=$DATA AGENT_PORT=11001 PHASE1_SLOTS=$SLOTS TRAIN_AGENT_CAP_SEC=900 bash scripts/ec2_box.sh serve $RUN train && RUN=$RUN SLOTS=$SLOTS MINUTES=$HERE/grpo/task_minutes_split1114.json LOCAL_SANDBOXES=1 bash scripts/links.sh start && sleep infinity\""
  case "$PROFILE" in
    vanilla) ;;
    qinit)   echo "INIT_ADAPTER=/root/models/qfunc_h1115" ;;   # Miles key layout (setup.sh step 10), not the raw PEFT copy
    aux)     echo "AUX=1"; echo "AUX_BETA=${AUX_BETA:?set AUX_BETA}"; echo "Q_TEACHER=qfunc_h1115"; echo "AUX_REPLY_ONLY=1" ;;
    *) echo "PROFILE: vanilla, qinit or aux"; exit 2 ;;
  esac
} > "$OUT"
echo "wrote $OUT"; cat "$OUT"

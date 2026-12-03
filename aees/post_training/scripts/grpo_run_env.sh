#!/usr/bin/env bash
# On the GPU node: write $DATA/ckpt/<run>.env, the settings scripts/grpo_launch.sh reads on every (re)launch, for one
# of the three one-node GRPO runs (aux_reward_post_train_cost_roi.md). Thinking on, 65k, 20 tasks x 8 per step,
# 45 agents with containers on this node, training rollouts capped at 15 min, previous-step priorities.
#
#   RUN=grpo_vanilla_1117 PROFILE=vanilla bash scripts/grpo_run_env.sh
#   RUN=grpo_qinit_1117   PROFILE=qinit   bash scripts/grpo_run_env.sh      # policy starts from the Q-function
#   RUN=grpo_aux_1117     PROFILE=aux AUX_BETA=0.91 bash scripts/grpo_run_env.sh   # β: aq_report.py on thinking + reply
#   RUN=grpo_gen2_<MMDD> PROFILE=qinit INIT_NAME=gen2_sft NUM_ROLLOUT=20 bash scripts/grpo_run_env.sh
#       # gen 2's GRPO (aees/reward GENERATIONS.md): starts from gen 2's SFT adapter, which setup.sh step 10 puts in
#       # Miles' key layout: STEPS=10 Q_ADAPTER=s3://…/qfunc/<sft run>/final/adapter Q_TEACHER=gen2_sft bash setup.sh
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
  echo "CP=${CP:-1}"                 # TP4 x DP2 with sequence parallel; no context parallel (gradient checks)
  echo "LOGITS_CHUNK=${LOGITS_CHUNK:-16384}"   # logits in 4 chunks of the 65,536-token pass (memxp_1117 c4)
  echo "ACTOR_WORLD_SIZE=8"
  echo "NUM_ROLLOUT=${NUM_ROLLOUT:-50}"
  echo "PROMPT_DATA=/root/post_training/data/grpo_train_split1114.jsonl"
  echo "AGENT_SERVER_URL=http://127.0.0.1:11000"
  echo "DEST=${DEST:-s3://aees-grpo-backups-611728564241}"
  echo "SERVICES=\"SANDBOX_DATA=$DATA AGENT_PORT=11001 PHASE1_SLOTS=$SLOTS TRAIN_AGENT_CAP_SEC=900 bash scripts/ec2_box.sh serve $RUN train && RUN=$RUN SLOTS=$SLOTS MINUTES=$HERE/grpo/task_minutes_split1114.json LOCAL_SANDBOXES=1 bash scripts/links.sh start && sleep infinity\""
  case "$PROFILE" in
    vanilla) ;;
    qinit)   echo "INIT_ADAPTER=/root/models/${INIT_NAME:-qfunc_h1115}" ;;   # Miles key layout (setup.sh step 10), not the raw PEFT copy
    aux)     echo "AUX=1"; echo "AUX_BETA=${AUX_BETA:?set AUX_BETA}"; echo "Q_TEACHER=qfunc_h1115" ;;   # β·A^Q on thinking and reply
    *) echo "PROFILE: vanilla, qinit or aux"; exit 2 ;;
  esac
} > "$OUT"
echo "wrote $OUT"; cat "$OUT"

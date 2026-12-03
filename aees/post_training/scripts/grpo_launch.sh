#!/usr/bin/env bash
# On the GPU node: start a GRPO run, or bring it back after a preemption or crash, from one place
# (aux_reward_post_train_cost_roi.md, E4). The laptop's scripts/grpo_preempt_watch.py runs this after every restart.
#
#   RUN=<run> bash scripts/grpo_launch.sh
#
# The run's settings live in $DATA/ckpt/<run>.env (PROMPT_DATA, NUM_ROLLOUT, AUX, AUX_BETA, Q_TEACHER, INIT_ADAPTER,
# ACTOR_WORLD_SIZE, DEST, SERVICES, ...), written once before the first launch, so every relaunch is the same run.
# Starts, each in its own tmux session unless it is already running:
#   services    $SERVICES (agent servers, dispatcher, task containers; supplied by the node setup), after clearing
#               containers left from before the restart
#   ckptsync    scripts/ckpt_sync.py: seals each checkpoint, uploads it, marks it S3_COMPLETE, prunes the disk
#   train       scripts/run.sh grpo with RESUME_FROM=auto: the newest sealed checkpoint, or a fresh start;
#               its exit code goes to $SAVE_DIR/train.exit
#   finish      waits for train; runs scripts/finish.sh (backup, teardown) only if train exited 0, i.e. all steps ran
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)                   # aees/post_training
DATA=${DATA:-/data}
RUN=${RUN:?set RUN}
RUN_ENV=${RUN_ENV:-$DATA/ckpt/$RUN.env}
[ -f "$RUN_ENV" ] || { echo "no $RUN_ENV: write the run's settings there first"; exit 2; }
set -a; source "$RUN_ENV"; set +a
# The same folder seen from the host (HOST_SAVE) and from the Miles container (SAVE_DIR, as run.sh mounts $DATA/ckpt).
HOST_SAVE=$DATA/ckpt/$RUN
export SAVE_DIR=/root/ckpt/$RUN DEST=${DEST:-s3://aees-grpo-backups-611728564241}
mkdir -p "$HOST_SAVE" "$DATA/monitor/$RUN"
up() { tmux has-session -t "$1" 2>/dev/null; }
# Every session reloads the run's settings: a tmux server keeps the environment it started with, so a relaunch
# would otherwise run with the first launch's values.
ENV_LOAD="set -a; source $RUN_ENV; set +a; export SAVE_DIR=$SAVE_DIR DEST=$DEST;"
# Docker doesn't come back by itself after a preemption reboot on the Nebius image; the task containers need it.
systemctl is-active --quiet docker || sudo systemctl start docker
# Inbound only ssh (scripts/node_firewall.sh): Ray's job API has no authentication. A reboot clears the rules.
bash "$HERE/scripts/node_firewall.sh" > /dev/null
# ... and keeps it so: reapplies the firewall, stops foreign Ray jobs, kills intrusion processes (scripts/node_guard.py).
up guard || tmux new -d -s guard "sudo python3 $HERE/scripts/node_guard.py 2>&1 | tee -a $DATA/monitor/node_guard.out"

if up train; then echo "train is already running"; exit 0; fi
if [ -f "$HOST_SAVE/train.exit" ] && [ "$(cat "$HOST_SAVE/train.exit")" = 0 ]; then
  echo "train already finished (exit 0)"
  up finish || tmux new -d -s finish "$ENV_LOAD cd $HERE && RUN=$RUN DEST=$DEST bash scripts/finish.sh 2>&1 | tee -a $DATA/monitor/$RUN/finish.log"
  exit 0
fi

if [ -n "${SERVICES:-}" ] && ! up services; then
  # Trials of the interrupted step died with the node; their containers would hold slots and memory.
  sudo docker ps -q --filter "label=${CONTAINER_LABEL:-com.docker.compose.project}" | xargs -r sudo docker rm -f > /dev/null || true
  tmux new -d -s services "$ENV_LOAD cd $HERE && $SERVICES 2>&1 | tee -a $DATA/monitor/$RUN/services.log"
  sleep "${SERVICES_SETTLE_SEC:-30}"
fi
up ckptsync || tmux new -d -s ckptsync "$ENV_LOAD cd $HERE && python3 scripts/ckpt_sync.py --save-dir $HOST_SAVE --dest $DEST \
  --run $RUN ${ACTOR_WORLD_SIZE:+--world-size $ACTOR_WORLD_SIZE} 2>&1 | tee -a $DATA/monitor/$RUN/ckpt_sync.log"

rm -f "$HOST_SAVE/train.exit"
tmux new -d -s train "$ENV_LOAD cd $HERE && RESUME_FROM=auto bash scripts/run.sh grpo 2>&1 | tee -a $DATA/monitor/$RUN/train.log; echo \${PIPESTATUS[0]} > $HOST_SAVE/train.exit"
up finish || tmux new -d -s finish "$ENV_LOAD cd $HERE && while tmux has-session -t train 2>/dev/null; do sleep 60; done; \
  if [ \"\$(cat $HOST_SAVE/train.exit 2>/dev/null)\" = 0 ]; then RUN=$RUN DEST=$DEST bash scripts/finish.sh; \
  else echo \"train exited \$(cat $HOST_SAVE/train.exit 2>/dev/null || echo '?'): no backup/teardown; the watcher decides\"; fi \
  2>&1 | tee -a $DATA/monitor/$RUN/finish.log"
echo "launched $RUN (resumes from the newest sealed checkpoint in $HOST_SAVE, if any)"

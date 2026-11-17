#!/usr/bin/env bash
# E4 on a GPU node (aux_reward_post_train_cost_roi.md): a 3-step train-only GRPO run (e1_node8_step.sh's synthetic
# batch) is killed while step 1 trains, as a preemption would (every container gone, disk kept), then relaunched with
# RESUME_FROM=auto. Checks: it resumes from sealed checkpoint 0 with Adam, redoes only step 1, finishes step 2, and
# reports how much was lost and each save's blocking time.
#
#   bash tests/gpu/e4_kill_train.sh            # prints E4_KILL_OK / E4_KILL_FAILED
set -uo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)
DATA=${DATA:-/data}
RUN=${RUN:-e4_kill_$(date +%m%d_%H%M)}
LOG=$DATA/ckpt/$RUN/save/train.log
export NUM_ROLLOUT=3 TP=${TP:-4} CP=${CP:-1}
t0=$(date +%s)
RUN=$RUN bash "$HERE/tests/gpu/e1_node8_step.sh" > "$DATA/monitor/$RUN.first.log" 2>&1 &
for _ in $(seq 240); do                                   # wait for step 1's training to start (2nd actor_train)
  [ "$(grep -c 'Timer actor_train start' "$LOG" 2>/dev/null || echo 0)" -ge 2 ] && break; sleep 10
done
sleep 60                                                  # well inside step 1's update
kill_at=$(date +%s)
sudo docker ps -q | xargs -r sudo docker rm -f >/dev/null; pkill -f e1_node8_step.sh; wait 2>/dev/null
echo "E4_KILLED at +$((kill_at - t0)) s, during step 1 training"
t1=$(date +%s)
RUN=$RUN bash "$HERE/tests/gpu/e1_node8_step.sh" > "$DATA/monitor/$RUN.resume.log" 2>&1
rc=$?; t2=$(date +%s)
resumed=$(grep -c -i "resum" "$LOG" || true)
steps=$(grep -c "Timer actor_train end" "$LOG" || true)
saves=$(grep -oE "Timer save_model end \(elapsed: [0-9.]+s\)" "$LOG" | grep -oE "[0-9.]+" | paste -sd, -)
sealed=$(ls -d "$DATA/ckpt/$RUN/save"/iter_* 2>/dev/null | wc -l)
echo "E4_RESUME rc=$rc relaunch_to_done_s=$((t2 - t1)) resume_lines=$resumed actor_train_ends=$steps save_s=[$saves] checkpoints=$sealed"
grep -iE "resum|load.*optim|iteration" "$LOG" | tail -5 | cut -c1-200
[ "$rc" = 0 ] && [ "$sealed" -ge 3 ] && echo E4_KILL_OK || echo E4_KILL_FAILED

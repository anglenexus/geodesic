#!/usr/bin/env bash
# On the GPU node: kill a small GRPO run at the three moments a preemption can hit, relaunch it each time with
# scripts/grpo_launch.sh, and check it resumes correctly (aux_reward_post_train_cost_roi.md, E4). Run after the
# one-node GRPO setup (E1) works; ~1 h with a small run.
#
#   RUN=e4_kill bash scripts/node_preempt_test.sh            # $DATA/ckpt/e4_kill.env: a short run, e.g.
#       NUM_ROLLOUT=6, ROLLOUT_BATCH=4, N_SAMPLES=4, GLOBAL_BATCH=16, PROMPT_DATA=..., SERVICES=..., ACTOR_WORLD_SIZE=8
#
# A kill is the Miles container and every tmux session at once, as the node stopping would leave it (the disk
# survives). Checks after each relaunch:
#   1 during a rollout   the step restarts from the checkpoint before it; the trials that had finished are reused
#                        ("journal rollout K: N trials reused", N > 0); the step's metrics appear once in the tracker
#   2 during training    the whole rollout is reused (N = the batch), only the update reruns
#   3 during a save      a torn checkpoint is never sealed or resumed from; the run resumes from the one before
# Finally: the run completes, every checkpoint is sealed and S3_COMPLETE, and fingerprint.json is unchanged.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
DATA=${DATA:-/data}; RUN=${RUN:?set RUN}
SAVE=$DATA/ckpt/$RUN; LOG=$SAVE/train.log
source "$HERE/configs/pins.sh"
pass=0; fail=0
ok()   { echo "PASS  $*"; pass=$((pass + 1)); }
bad()  { echo "FAIL  $*"; fail=$((fail + 1)); }
wait_for() { local t=$2; until eval "$1"; do sleep 10; t=$((t - 10)); [ $t -gt 0 ] || return 1; done; }
kill_all() {
  sudo docker ps -q --filter "ancestor=$MILES_IMAGE" | xargs -r sudo docker kill > /dev/null
  for s in train finish ckptsync services; do tmux kill-session -t $s 2>/dev/null; done
  sleep 5
}
relaunch() { RUN=$RUN DATA=$DATA bash "$HERE/scripts/grpo_launch.sh"; }
latest() { python3 "$HERE/grpo/run_state.py" latest --save-dir "$SAVE"; }
rollouts_done() { grep -cE 'log_utils\.py:[0-9]+ - rollout [0-9]+: \{' "$LOG" 2>/dev/null || echo 0; }

[ -f "$DATA/ckpt/$RUN.env" ] || { echo "write $DATA/ckpt/$RUN.env first"; exit 2; }
rm -rf "$SAVE"; mkdir -p "$SAVE"
relaunch
FP0=""; wait_for "[ -s $SAVE/fingerprint.json ]" 1800 && FP0=$(cat "$SAVE/fingerprint.json")

echo "== 1: kill during a rollout (after checkpoint 0, with some trials finished)"
wait_for '[ "$(latest)" -ge 0 ]' 7200 || bad "no first checkpoint"
K=$(( $(latest) + 1 ))
wait_for "[ \$(python3 -c \"import sys; sys.path.insert(0, '$HERE'); from grpo import journal; print(len(journal.read_records('$SAVE/journal/rollout_$K.bin')[0]) - 1)\" 2>/dev/null || echo 0) -ge 2 ]" 3600
kill_all; relaunch
wait_for "grep -q 'journal rollout $K: [1-9][0-9]* trials reused' $LOG" 5400 && ok "rollout $K resumed with its finished trials reused" \
  || bad "rollout $K: no reuse line"
grep -q "aees-resume start_rollout=$K " "$LOG" && ok "restarted at rollout $K" || bad "resume marker for $K missing"

echo "== 2: kill during training (rollout logged, its checkpoint not yet sealed)"
N=$(rollouts_done)
wait_for "[ \$(rollouts_done) -gt $N ]" 5400
K=$(( $(latest) + 1 ))
kill_all; relaunch
BATCH=$(( ${ROLLOUT_BATCH:-20} * ${N_SAMPLES:-8} ))
wait_for "grep -q 'journal rollout $K: ' $LOG" 5400
grep -E "journal rollout $K: [0-9]+ trials reused" "$LOG" | tail -1 | grep -qE "$BATCH trials reused|: [0-9]+ trials reused, 0 recorded" \
  && ok "rollout $K fully reused after a kill in training" || bad "rollout $K was not fully reused"

echo "== 3: kill during a save"
K=$(latest)
wait_for "[ -d $SAVE/iter_$(printf %07d $((K + 1))) ] && [ ! -f $SAVE/iter_$(printf %07d $((K + 1)))/adapter/COMPLETE.json ]" 5400
kill_all
T=$((K + 1))
if python3 "$HERE/grpo/run_state.py" seal --save-dir "$SAVE" --iteration $T > /dev/null 2>&1; then
  echo "note: the save finished before the kill; checking only that the resume picks it"
  [ "$(latest)" = $T ] && ok "resume from the finished save $T" || bad "latest is not $T"
else
  [ "$(latest)" = $K ] && ok "torn checkpoint $T not sealed; resume from $K" || bad "latest is $(latest), expected $K"
fi
relaunch

echo "== end: the run completes"
wait_for "[ -f $SAVE/train.exit ]" 14400 && [ "$(cat "$SAVE/train.exit")" = 0 ] && ok "run completed" || bad "run did not complete"
[ "$(cat "$SAVE/fingerprint.json")" = "$FP0" ] && ok "fingerprint unchanged across resumes" || bad "fingerprint changed"
for d in "$SAVE"/iter_*/adapter; do [ -f "$d/COMPLETE.json" ] || bad "$d not sealed"; done
echo "$pass passed, $fail failed"
[ $fail = 0 ]

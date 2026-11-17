#!/usr/bin/env bash
# On one EC2 sandbox box (run by scripts/ec2_sandboxes.sh). Same layout as the H200 (DATA=~/data), same scripts.
#
#   bash ec2_box.sh prepare            # Docker, Harbor's agent server, 20 training-task images, the H200's keys
#   bash ec2_box.sh serve <run> [t3|phase1|train]   # (re)start the agent server in tmux "agent" on 127.0.0.1:11000
# Also on the GPU node itself (LOCAL_SANDBOXES=1 in scripts/phase1.sh): SANDBOX_DATA=/data AGENT_PORT=11001.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)                   # aees/post_training
export DATA=${SANDBOX_DATA:-$HOME/data} PATH="$HOME/.local/bin:$PATH"
AGENT_PORT=${AGENT_PORT:-11000}                         # the dispatcher's own port (11000) when on the GPU node
SLOTS=${SLOTS:-32}                                       # trials at once (dist_setup.md: <= ~50 per box)
FWD_PORTS=$(seq -s ' ' 30000 30015)                      # Miles' session servers, reached through the H200's -R

case "${1:-}" in
prepare)
  mkdir -p "$DATA"/{tasks,src,trials,docker}
  DATA=$DATA STEPS="2 3 5 8" TASK_LISTS="${BOX_TASK_LISTS:-tb21_selected_tasks.txt}" bash "$HERE/setup.sh"   # default: the 20 training tasks
  command -v rrsync >/dev/null || { echo "rrsync missing (rsync >= 3.2.4 ships it)"; exit 1; }
  # The agent server refuses to start without a Docker Hub entry in ~/.docker/config.json. Trials never pull: the
  # 20 images are pre-pulled, the prebuilt compose file has no pull policy, and `down --rmi local` keeps them. An
  # anonymous entry passes the check without credentials (a real `docker login` also works).
  mkdir -p ~/.docker
  [ -f ~/.docker/config.json ] || echo '{"auths": {"https://index.docker.io/v1/": {}}}' > ~/.docker/config.json
  # The H200's two keys: one may only forward the agent server and session-server ports, one may only read trials.
  listen=$(for p in $FWD_PORTS; do printf 'permitlisten="127.0.0.1:%s",' "$p"; done)
  touch ~/.ssh/authorized_keys
  grep -qF "$(cut -d' ' -f2 ~/tunnel_key.pub)" ~/.ssh/authorized_keys || \
    echo "restrict,port-forwarding,permitopen=\"127.0.0.1:11000\",${listen%,} $(cat ~/tunnel_key.pub)" >> ~/.ssh/authorized_keys
  grep -qF "$(cut -d' ' -f2 ~/sync_key.pub)" ~/.ssh/authorized_keys || \
    echo "restrict,command=\"rrsync -ro $DATA/trials\" $(cat ~/sync_key.pub)" >> ~/.ssh/authorized_keys
  sg docker -c "docker images --format '{{.Repository}}' | grep -c . | sed 's/^/task images: /'"
  echo "prepared: $(nproc) vCPU, $(free -g | awk '/Mem/{print $2}') GB RAM, disk free $(df -h ~ | tail -1 | awk '{print $4}')" ;;
serve)
  RUN=${2:?usage: ec2_box.sh serve <run> [t3|phase1|train]}
  # Verifier: each task's own task.toml limit, as Tmax and the TB leaderboard run it. VERIFIER_TIMEOUT_SEC sets a
  # flat cap (opt-in; auxr_1103_0033 used 600, which cut off 16 verifiers on mailman / large-scale-text-editing).
  t3=${VERIFIER_TIMEOUT_SEC:+HARBOR_VERIFIER_TIMEOUT_SEC=$VERIFIER_TIMEOUT_SEC}
  [ "${3:-}" = t3 ] && t3="HARBOR_AGENT_MAX_ITERATIONS=2 HARBOR_VERIFIER_TIMEOUT_SEC=60"   # integration test T3
  # Tmax-aligned rollouts (align_tmax_plan.md): 65k context, 16k tokens per call, 64 model calls, 120 s per command;
  # a call that hits 16k tokens is kept and the agent told to retry ("recover", as Tmax's format-error path), not
  # ended ("abort" is for Miles' session server, which phase 1 doesn't use)
  if [ "${3:-}" = phase1 ] || [ "${3:-}" = train ]; then
    SLOTS=${PHASE1_SLOTS:-20}
    t3="$t3 MAX_LEN=65536 AGENT_MAX_OUTPUT_TOKENS=16384 HARBOR_AGENT_MAX_ITERATIONS=64 HARBOR_TERMINUS_2_COMMAND_TIMEOUT_SEC=120"
    t3="$t3 HARBOR_RESPONSE_LENGTH_POLICY=recover"
    t3="$t3 HARBOR_TERMINUS_2_STOP_AT_CONTEXT=1"            # at the 65k limit the agent stops and the verifier grades
  fi
  # Training rollouts only (aux_reward_post_train_cost_roi.md): agent time = min(task limit, TRAIN_AGENT_CAP_SEC).
  # "phase1" is the evaluation mode and never gets the cap, whatever the environment says.
  [ "${3:-}" = train ] && t3="$t3 HARBOR_AGENT_MAX_TIMEOUT_SEC=${TRAIN_AGENT_CAP_SEC:-900}"
  # The box's scheduled shutdown (user-data: TTL_MIN), epoch seconds, where the H200's read-only key can fetch it
  # (scripts/box_check.sh, before a launch). Empty when none is scheduled.
  sudo sed -n 's/^USEC=//p' /run/systemd/shutdown/scheduled 2>/dev/null | cut -c1-10 > "$DATA/trials/shutdown_at" || true
  tmux kill-session -t agent 2>/dev/null || true
  sudo fuser -k -TERM "$AGENT_PORT/tcp" >/dev/null 2>&1 || true   # the server outlives its tmux session (sg docker child)
  for _ in $(seq 30); do curl -sf "127.0.0.1:$AGENT_PORT/health" >/dev/null 2>&1 || break; sleep 1; done
  sudo fuser -k -KILL "$AGENT_PORT/tcp" >/dev/null 2>&1 || true
  tmux new -d -s agent "sg docker -c 'env $t3 DATA=$DATA RUN=$RUN CONCURRENCY=$SLOTS AGENT_PORT=$AGENT_PORT bash $HERE/scripts/agent_server.sh'"
  for _ in $(seq 120); do curl -sf "127.0.0.1:$AGENT_PORT/health" >/dev/null 2>&1 && { echo "agent server up ($RUN ${3:-normal}, port $AGENT_PORT)"; exit 0; }; sleep 1; done
  echo "agent server did not come up:"; tail -20 "$DATA/trials/$RUN/agent_server.log" 2>/dev/null; exit 1 ;;
*) sed -n 2,5p "$0"; exit 2 ;;
esac

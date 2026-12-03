# GRPO set (PLAN.md §3d). Sourced after configs/common.sh by scripts/run.sh grpo.
# Rollouts: SGLang serves the policy; the Harbor agent server (scripts/agent_server.sh, on the host)
# runs terminus-2 in Docker and returns the verifier reward. Miles trains on the sampled tokens (TITO, D9).

PROMPT_DATA=${PROMPT_DATA:-/root/post_training/data/grpo_train.jsonl}   # from grpo/split_tasks.py
SAVE_DIR=${SAVE_DIR:?set SAVE_DIR to a new folder per run, e.g. /root/ckpt/grpo_pilot1}
NUM_ROLLOUT=${NUM_ROLLOUT:-50}                  # steps; the Phase 3 pilot stops at 50 (§4)
MAX_TURN_TOKENS=${MAX_TURN_TOKENS:-8192}        # output cap per model call (Harbor's default; 16,384 in h100x8.sh)

GRPO_ARGS=(
  --prompt-data "$PROMPT_DATA" --input-key prompt --metadata-key metadata   # rows: {"prompt", "metadata"}
  --num-rollout "$NUM_ROLLOUT"
  --rollout-batch-size "${ROLLOUT_BATCH:-20}" --n-samples-per-prompt "${N_SAMPLES:-8}"   # all 20 tasks x G = 8 (§3f)
  --global-batch-size "${GLOBAL_BATCH:-160}"      # one optimizer update per step: fully on-policy
  --rollout-temperature "${ROLLOUT_TEMPERATURE:-1.0}" --rollout-top-p "${ROLLOUT_TOP_P:-0.95}"   # user, 2026-11-19: T 1 as in
                                                  #   SFT (plain softmax), for rollouts and training alike; top_p in SGLang only
  --rollout-truncation-without-replay             # top_p cuts the sampled tail in SGLang; training scores the sampled tokens
                                                  #   with the full-vocabulary softmax, as at top_p 1 (grpo/rollout_truncation.patch)
  --max-seq-len "$MAX_LEN"                        # 65k per trajectory: Harbor ends the trial there and
                                                  #   the session server cuts the sample there (D10)
  --rollout-max-response-len "$MAX_TURN_TOKENS"
  --apply-chat-template-kwargs "${CHAT_TEMPLATE_KWARGS:-{\"enable_thinking\": false\}}"   # thinking off (D13) unless a
                                                  #   node profile turns it on; reaches the session server
  --advantage-estimator grpo                      # (r - group mean) / (group std + 1e-6)
  --eps-clip 0.2 --loss-type policy_loss          # no --eps-clip-high (§3d)
  --kl-loss-coef 0 --kl-coef 0 --entropy-coef 0   # no extras (D7)
)
# Auxiliary reward (aees/reward/auxiliary_reward_first_run_plan.md): every generated token's advantage gets
# + β·(Q(s,x) − Σ_a π(a|s)·Q(s,a)), Q = the Q-function's raw logits: the base + its PEFT adapter (setup.sh step 10),
# swapped into the policy's LoRA for the teacher pass; exact baseline V(s) under π, no entropy term
# (grpo/aux_reward.patch: --opd-teacher-lora-path, --opd-baseline exact). β from aq_report.py. Off by default.
if [ "${AUX:-0}" = 1 ]; then
  GRPO_ARGS+=(--use-opd --opd-type megatron --opd-teacher-lora-path "/root/models/${Q_TEACHER:-qfunc_adapter}"
              --opd-kl-coef "${AUX_BETA:?set AUX_BETA (aq_report.py beta_b1)}" --opd-baseline exact)
  # β·A^Q goes on every generated token, thinking included: the Q-function was trained on successful trajectories
  # with their thinking (user, 2026-11-17). AUX_REPLY_ONLY=1 limits it to reply tokens (after each turn's </think>).
  [ "${AUX_REPLY_ONLY:-0}" != 1 ] || GRPO_ARGS+=(--opd-aux-reply-only --opd-think-end-token-id "${THINK_END_ID:-248069}")
fi
OPTIM_ARGS=(
  --optimizer adam --lr 1e-5 --lr-decay-style constant     # §3a
  --adam-beta1 0.9 --adam-beta2 0.98 --adam-eps 1e-8 --weight-decay 0
  --clip-grad 0                                            # off (§3d); the grad norm is still logged
)
SAVE_ARGS=(
  --save "$SAVE_DIR" --save-interval "${SAVE_INTERVAL:-1}"    # adapter + optimizer state every step: a preemption
                                                              #   loses at most one step (cost_roi.md E4)
)
# Continue a run from a saved iteration: adapter, Adam, scheduler and step count (Miles restore_lora_adapter).
# NUM_ROLLOUT stays the total, so the run goes on from the saved step. common.sh drops --no-load-optim for it.
# scripts/run.sh sets it to the newest sealed checkpoint in SAVE_DIR (RESUME_FROM=auto, the default).
RESUME_FROM=${RESUME_FROM:-}                               # e.g. /root/ckpt/grpo10h_1026_1924/iter_0000007/adapter
# Optional warm start from an SFT adapter (D15): its weights only. The SFT folder also holds SFT's step
# count, which Miles would restore and then skip that many GRPO steps; copying the weights avoids that.
# A resumed run already carries the warm start in its checkpoint, so INIT_ADAPTER only applies to a fresh start.
INIT_ADAPTER=${INIT_ADAPTER:-}                             # e.g. /root/ckpt/sft_smoke1/iter_0000007/adapter
# An HF/PEFT adapter (adapter_model.safetensors, e.g. the Q-function via grpo/q_adapter.py) loads weights only and is
# sliced for any TP; native shards (adapter_megatron_rank*.pt) need the parallel layout they were saved with.
if [ -n "$RESUME_FROM" ]; then
  GRPO_ARGS+=(--lora-adapter-path "$RESUME_FROM")
elif [ -n "$INIT_ADAPTER" ]; then
  mkdir -p "$SAVE_DIR/init_adapter"
  if [ -f "$INIT_ADAPTER/adapter_model.safetensors" ]; then
    cp "$INIT_ADAPTER"/adapter_config.json "$INIT_ADAPTER"/adapter_model.safetensors "$SAVE_DIR/init_adapter/"
  else
    cp "$INIT_ADAPTER"/adapter_config.json "$INIT_ADAPTER"/adapter_megatron_rank*.pt "$SAVE_DIR/init_adapter/"
  fi
  GRPO_ARGS+=(--lora-adapter-path "$SAVE_DIR/init_adapter")   # same LoRA shape: both use common.sh
fi
SGLANG_MEM=${SGLANG_MEM:-0.85}                   # GPU share for SGLang weights + KV pool; Phase 2 tunes it
SGLANG_SERVER=(                                  # SGLang's own flags; Miles takes each as --sglang-<flag>, test T2 as is
  --mem-fraction-static "$SGLANG_MEM"             # 0.85 x 141 = 120 GB: 55 weights + adapter, ~65 KV pool
  --context-length "${SGLANG_CONTEXT:-$((MAX_LEN + MAX_TURN_TOKENS))}"   # MAX_LEN + one turn: the turn crossing MAX_LEN can finish
  --dtype bfloat16 --lora-backend triton          # as Miles' native LoRA example; rank = --lora-rank
  --reasoning-parser qwen3                        # thinking comes back as reasoning_content, apart from the reply: the
                                                  #   agent records it and parses clean JSON. Without it (to 2026-11-18)
                                                  #   terminus-2 dropped all thinking and 4-8% of replies failed to
                                                  #   parse. Miles' parser for --tito-model qwen36; phase1_serve.sh's too
  ${SGLANG_EXTRA:-}                               # set from integration test T2 (integration_tests.md)
)
SGLANG_ARGS=(--rollout-num-gpus "${GPUS:-1}" --rollout-num-gpus-per-engine "${ENGINE_GPUS:-1}" "${SGLANG_SERVER[@]/#--/--sglang-}")
# Rollout journal (grpo/journal.py): finished trials are kept per step, so a step resumed after a preemption reruns
# only the unfinished ones. JOURNAL=0: Miles' own functions, as before.
if [ "${JOURNAL:-1}" = 1 ]; then
  GENERATE_FN=grpo.journal_rollout.generate ROLLOUT_FN=grpo.journal_rollout.RolloutFn   # wrap the two below
else
  GENERATE_FN=miles.rollout.generate_hub.agentic_tool_call.generate ROLLOUT_FN=generate.RolloutFn
fi
AGENT_ARGS=(
  --custom-generate-function-path "$GENERATE_FN"           # agent loop, TITO (agentic_tool_call.generate)
  --custom-agent-function-path swe_agent_function.run      # POSTs each trial to $AGENT_SERVER_URL/run
  --custom-rm-path generate.reward_func                    # reward = the verifier's, from the agent server
  --rollout-function-path "$ROLLOUT_FN"                    # Miles' rollout + agent timing metrics (generate.RolloutFn)
  --dynamic-sampling-filter-path miles.rollout.filter_hub.dynamic_sampling_filters.check_no_aborted
  --resubmit-dropped-groups 3                              # a dropped group reruns its own task (resubmit_group.patch)
  --custom-reward-post-process-path grpo.infra_filter.post_process_rewards   # infra out per attempt (§8 item 6)
  --tito-model qwen36                                      # Qwen3.6 token stream with preserve_thinking (D9)
  --use-session-server --session-server-port 30000 --session-server-workers 16   # ports 30000-30015
  --session-server-ip 0.0.0.0 --session-server-external-host 127.0.0.1   # agents on EC2 reach them through the
                                                  #   H200's reverse tunnels; eth0 is firewalled (dist_setup.md)
  --sglang-router-port 31000
)
GRPO_ARGS+=("${SGLANG_ARGS[@]}" "${AGENT_ARGS[@]}")

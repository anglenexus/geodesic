# Node profile: one 8xH100 (80 GB) node per GRPO run (aux_reward_post_train_cost_roi.md, E1; one_node_grpo.md).
# Sourced by scripts/run.sh before configs/common.sh and configs/<mode>.sh, which read these as their defaults.
#
# Rollouts: 4 SGLang engines x TP2, as in the Phase 1 / full TB 2.1 serving (78 tok/s per agent at 40 agents), with
# Tmax's eval settings: thinking on and kept across turns, 65,536 tokens of context in total (prompt + output),
# 16,384 output tokens per call. With the session server, Miles routes each trial to one engine for its whole life
# (router policy "manual", min-load assignment), so its growing prompt stays in that engine's prefix cache.
#
# Training: Megatron TP4 x DP2 with sequence parallel, recompute of every layer, at most 65,536 tokens per pass.
# Per GPU at a 65,536-token pass (one_node_grpo.md, "Memory"): base weights 13.5 GB, LoRA + Adam ~1 GB, saved layer
# inputs 10.7 GB, one layer's recompute ~4 GB, logits + their gradient (bf16, V/4 per rank) 8-16 GB: ~37-46 GB of 80.
# TP2 would need ~71-88 GB (27 GB weights, 21.5 GB layer inputs, 16-33 GB logits + gradient): too close to 80.

GPUS=8                                           # trainer and rollout share all 8 (colocate)
ENGINE_GPUS=2                                    # 4 SGLang engines x TP2
TP=${TP:-4}                                      # trainer: TP4 x DP2, sequence parallel (common.sh)
MAX_LEN=${MAX_LEN:-65536}                        # per trajectory and per training pass
MAX_TURN_TOKENS=${MAX_TURN_TOKENS:-16384}        # per model call, as Tmax's eval
SGLANG_CONTEXT=${SGLANG_CONTEXT:-65536}          # prompt + output <= 65,536 (Tmax's vLLM --max-model-len)
CHAT_TEMPLATE_KWARGS=${CHAT_TEMPLATE_KWARGS:-'{"enable_thinking": true, "preserve_thinking": true}'}
SGLANG_MEM=${SGLANG_MEM:-0.85}                   # 68 GB per GPU: 27 GB weights (TP2) + KV / DeltaNet state
SGLANG_EXTRA=${SGLANG_EXTRA:---max-running-requests 16}   # per engine, as Phase 1 (10-12 agents per engine)

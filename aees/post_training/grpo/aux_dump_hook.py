"""Run 3 check (tests/gpu/aux_chunk_check.sh): Miles hooks that save the first step's auxiliary-reward terms, on top of
grpo/mem_probe.py's memory record and gradient dump.

    --custom-megatron-before-log-prob-hook-path grpo.aux_dump_hook.before_log_prob
    --custom-megatron-before-train-step-hook-path grpo.aux_dump_hook.before_train_step

The first log-probs pass wraps opd.apply_opd_exact_to_advantages (looked up by name when advantages are made), so its
first call saves, per sample on this rank: A^Q, the advantage before and after the aux term, and the local loss mask.
Writes <--save>/aux_dump/rank<r>.pt.
"""
from pathlib import Path

import torch
import torch.distributed as dist

from grpo import mem_probe

_state = {"installed": False}


def _install(args) -> None:
    from miles.backends.training_utils.data.context_parallel import get_local_response_loss_masks
    from miles.backends.training_utils.loss.hub import opd

    inner = opd.apply_opd_exact_to_advantages

    def wrapped(args_, rollout_data, advantages, student_log_probs):
        before = [a.detach().float().cpu().clone() for a in advantages]
        inner(args_, rollout_data, advantages, student_log_probs)
        masks = get_local_response_loss_masks(rollout_data["total_lengths"], rollout_data["response_lengths"],
                                              [torch.as_tensor(m).float() for m in rollout_data["loss_masks"]],
                                              args_.qkv_format, rollout_data.get("max_seq_lens"))
        out = Path(args.save) / "aux_dump"
        out.mkdir(parents=True, exist_ok=True)
        torch.save(dict(beta=float(args_.opd_kl_coef), logits_chunk_size=getattr(args_, "logits_chunk_size", 0),
                        aux_q=[q.detach().float().cpu() for q in rollout_data["aux_q"]], adv_before=before,
                        adv_after=[a.detach().float().cpu() for a in advantages],
                        loss_mask=[m.float().cpu() for m in masks]),
                   out / f"rank{dist.get_rank()}.pt")
        opd.apply_opd_exact_to_advantages = inner                  # the first step only

    opd.apply_opd_exact_to_advantages = wrapped


def before_log_prob(args, model, store_prefix):
    if not _state["installed"]:
        _install(args)
        _state["installed"] = True
    mem_probe.before_log_prob(args, model, store_prefix)


def before_train_step(args, rollout_id, step_id, model, optimizer, opt_param_scheduler):
    mem_probe.before_train_step(args, rollout_id, step_id, model, optimizer, opt_param_scheduler)

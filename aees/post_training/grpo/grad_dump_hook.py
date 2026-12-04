"""Gradient check across parallel layouts (tests/gpu/grad_check.sh): a Miles before-train-step hook that saves, on the
first step only, every rank's LoRA gradient exactly as the optimizer gets it, plus the adapter weights it was taken at.

    --custom-megatron-before-train-step-hook-path grpo.grad_dump_hook.before_train_step

It wraps the step's finalize_model_grads (Miles' LoRA TP sum, then Megatron's DP x CP reduction, the TP all-reduce of
sequence-parallel params and the division by the global token count) and calls it with force_all_reduce=True, so
every rank holds the whole reduced gradient instead of its distributed-optimizer shard. The sum is the same; only
the collective differs. Writes <--save>/grad_dump/rank<global rank>.pt.
"""
from pathlib import Path

import torch
import torch.distributed as dist


def before_train_step(args, rollout_id, step_id, model, optimizer, opt_param_scheduler):
    if rollout_id != 0 or step_id != 0:
        return
    from megatron.core import parallel_state as ps
    from megatron.core.utils import get_model_config

    from miles.backends.megatron_utils.lora.utils import _adapter_shard_params

    config = get_model_config(model[0])
    inner = config.finalize_model_grads_func
    out = Path(args.save) / "grad_dump"

    def finalize(*a, **kw):
        num_tokens = a[1] if len(a) > 1 else kw.get("num_tokens")
        local_tokens = None if num_tokens is None else float(num_tokens.detach().float().sum().item())
        kw["force_all_reduce"] = True
        result = inner(*a, **kw)
        grads, weights, meta = {}, {}, {}
        for name, p in _adapter_shard_params(model).items():
            g = getattr(p, "main_grad", None)
            g = p.grad if g is None else g
            grads[name] = None if g is None else g.detach().float().cpu()
            weights[name] = p.detach().cpu()
            meta[name] = dict(tp_split=bool(getattr(p, "tensor_model_parallel", False)),
                              dim=getattr(p, "partition_dim", None), shape=tuple(p.shape),
                              sum_group=getattr(p, "_lora_grad_sum_group", None),
                              sequence_parallel=bool(getattr(p, "sequence_parallel", False)))
        rank = dist.get_rank()
        out.mkdir(parents=True, exist_ok=True)
        torch.save(dict(rank=rank,
                        tp=(ps.get_tensor_model_parallel_rank(), ps.get_tensor_model_parallel_world_size()),
                        cp=(ps.get_context_parallel_rank(), ps.get_context_parallel_world_size()),
                        dp=(ps.get_data_parallel_rank(), ps.get_data_parallel_world_size()),
                        local_tokens=local_tokens,
                        total_tokens=None if num_tokens is None else float(num_tokens.float().sum().item()),
                        grads=grads, weights=weights, meta=meta), out / f"rank{rank}.pt")
        config.finalize_model_grads_func = inner            # first step only
        return result

    config.finalize_model_grads_func = finalize


def post_process_rewards_all(args, samples):
    """Gradient check with a group under grpo.infra_filter.MIN_VALID trajectories (e.g. 2 full-length ones):
    Miles' own GRPO advantages over every whole group, nothing excluded.
        --custom-reward-post-process-path grpo.grad_dump_hook.post_process_rewards_all"""
    from miles.ray.rollout.train_data_conversion import _normalize_rewards_by_rollout

    n, raw = args.n_samples_per_prompt, [s.get_reward_value(args) for s in samples]
    return raw, _normalize_rewards_by_rollout(args, samples, raw, [n] * (len(samples) // n))

"""Memory experiment (tests/gpu/mem_xp.sh): Miles hooks that record, per rank and per phase of the first step,
PyTorch's CUDA allocator statistics, and dump the gradient as grpo/grad_dump_hook.py does.

    --custom-megatron-before-log-prob-hook-path grpo.mem_probe.before_log_prob
    --custom-megatron-before-train-step-hook-path grpo.mem_probe.before_train_step

Phases: each log-probs pass (from its hook to the train-step hook, or to the next pass), and the training step's
forward and backward over every micro-batch (from the train-step hook to the gradient reduction). Each phase starts
with torch.cuda.reset_peak_memory_stats, so its peaks are its own; the event counters are differences. Free memory
is cudaMemGetInfo at the phase's end, so it counts every process on the GPU. Writes <--save>/mem/rank<r>.json.

The first rank of each data-parallel group (TP rank 0) also records the training step's allocations
(torch.cuda.memory._record_memory_history) and saves them to <--save>/mem/history_rank<r>.pickle, for
tests/gpu/mem_report.py to list what is alive at the peak.
"""
import json
import time
from pathlib import Path

import torch
import torch.distributed as dist

from grpo import grad_dump_hook

PEAKS = ["allocated_bytes.all.peak", "reserved_bytes.all.peak", "active_bytes.all.peak",
         "inactive_split_bytes.all.peak", "requested_bytes.all.peak"]
COUNTS = ["num_alloc_retries", "num_ooms", "num_sync_all_streams", "num_device_alloc", "num_device_free"]
_state = {"phases": [], "open": None, "done": False}


def _stats() -> dict:
    s = torch.cuda.memory_stats()
    free, total = torch.cuda.mem_get_info()
    return dict({k: s.get(k, 0) for k in PEAKS + COUNTS}, free_bytes=free, total_bytes=total,
                allocated_now=s.get("allocated_bytes.all.current", 0), reserved_now=s.get("reserved_bytes.all.current", 0))


def _start(name: str) -> None:
    _close()
    torch.cuda.synchronize()
    start = _stats()
    torch.cuda.reset_peak_memory_stats()
    _state["open"] = dict(name=name, t0=time.time(), start=start)


def _close() -> None:
    ph = _state["open"]
    if ph is None:
        return
    torch.cuda.synchronize()
    end = _stats()
    ph.update(t1=time.time(), peaks={k: end[k] for k in PEAKS},
              counts={k: end[k] - ph["start"][k] for k in COUNTS},
              free_bytes_end=end["free_bytes"], total_bytes=end["total_bytes"],
              allocated_end=end["allocated_now"], reserved_end=end["reserved_now"])
    _state["phases"].append(ph)
    _state["open"] = None


def _write(args) -> None:
    from megatron.core import parallel_state as ps

    rank = dist.get_rank()
    out = Path(args.save) / "mem"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"rank{rank}.json").write_text(json.dumps(dict(
        rank=rank, tp=ps.get_tensor_model_parallel_rank(), dp=ps.get_data_parallel_rank(),
        recompute_num_layers=args.recompute_num_layers, logits_chunk_size=getattr(args, "logits_chunk_size", 0),
        max_tokens_per_gpu=args.max_tokens_per_gpu, phases=_state["phases"]), indent=1))


def _history_rank() -> bool:
    from megatron.core import parallel_state as ps

    return ps.get_tensor_model_parallel_rank() == 0


def before_log_prob(args, model, store_prefix):
    if not _state["done"]:
        _start(f"log_probs{':' + store_prefix if store_prefix else ''}")


def before_train_step(args, rollout_id, step_id, model, optimizer, opt_param_scheduler):
    grad_dump_hook.before_train_step(args, rollout_id, step_id, model, optimizer, opt_param_scheduler)
    if rollout_id != 0 or step_id != 0 or _state["done"]:
        return
    from megatron.core.utils import get_model_config

    config = get_model_config(model[0])
    inner = config.finalize_model_grads_func         # the gradient dump's wrapper, which then calls Megatron's
    history = _history_rank()
    _start("train_step")
    if history:
        torch.cuda.memory._record_memory_history(max_entries=400_000, stacks="python")

    def finalize(*a, **kw):
        _close()                                     # before the gradient dump copies anything
        if history:
            path = Path(args.save) / "mem" / f"history_rank{dist.get_rank()}.pickle"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.cuda.memory._dump_snapshot(str(path))
            torch.cuda.memory._record_memory_history(enabled=None)
        _state["done"] = True
        _write(args)
        config.finalize_model_grads_func = inner
        return inner(*a, **kw)

    config.finalize_model_grads_func = finalize

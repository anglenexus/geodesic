"""tests/gpu/mem_report.py on synthetic probe output: phases, refusal counting with Ray's folded lines, the
nvidia-smi window, and the allocation-history replay."""
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "gpu"))
import mem_report as mr  # noqa: E402

G = 1024 ** 3


def phase(name, t0, t1, alloc, retries):
    peaks = {k: 0 for k in ["allocated_bytes.all.peak", "reserved_bytes.all.peak", "active_bytes.all.peak",
                            "inactive_split_bytes.all.peak", "requested_bytes.all.peak"]}
    peaks["allocated_bytes.all.peak"] = alloc * G
    counts = dict(num_alloc_retries=retries, num_ooms=0, num_sync_all_streams=0, num_device_alloc=3, num_device_free=1)
    return dict(name=name, t0=t0, t1=t1, start=dict(allocated_now=10 * G), peaks=peaks, counts=counts,
                free_bytes_end=2 * G, total_bytes=80 * G, allocated_end=0, reserved_end=0)


def test_report(tmp_path):
    case = tmp_path / "c0"
    mem = case / "save" / "mem"
    mem.mkdir(parents=True)
    for rank, alloc in [(0, 60), (4, 70)]:
        (mem / f"rank{rank}.json").write_text(json.dumps(dict(
            rank=rank, tp=0, dp=rank // 4, recompute_num_layers=2, logits_chunk_size=8192, max_tokens_per_gpu=65536,
            phases=[phase("log_probs", 100, 200, 40, 1), phase("train_step", 200, 500, alloc, 7 * (rank + 1))])))
    (case / "gpu_mem.csv").write_text("50.0, 0, 1000, 81559\n200.0, 0, 70000, 81559\n500.0, 0, 79000, 81559\n")
    (case / "run.log").write_text(
        "x TorchMemorySaver::malloc return OOM since memory_margin_bytes=1073741824 allocation_size=1069547520 free_bytes=2118975488\n"
        "y TorchMemorySaver::malloc return OOM since memory_margin_bytes=1073741824 allocation_size=641728512 free_bytes=1414332416 [repeated 10x across cluster]\n")
    ev = lambda a, addr, size, fn="megatron/core/x.py": dict(action=a, addr=addr, size=size, frames=[
        dict(filename="/usr/lib/torch/nn.py", line=1, name="f"), dict(filename=f"/root/{fn}", line=7, name="g")])
    trace = [ev("alloc", 1, 2 * G), ev("alloc", 2, 5 * G, "miles/loss.py"), ev("free_completed", 1, 2 * G),
             ev("alloc", 3, 1 * G), ev("free_completed", 2, 5 * G)]
    pickle.dump(dict(device_traces=[[], trace]), open(mem / "history_rank0.pickle", "wb"))
    s = mr.summarize(case)
    tr = s["phases"]["train_step"]
    assert tr["allocated_peak_max"] == 70 and tr["alloc_retries"] == 7 + 35 and tr["alloc_retries_max_rank"] == 35
    assert tr["gpu_samples"] == 2 and abs(tr["gpu_used_max"] - 79000 / 1024) < 1e-9
    assert s["refusals"]["count"] == 11 and s["refusals"]["printed"] == 2
    assert abs(s["refusals"]["min_free"] - 1414332416 / G) < 1e-9
    h = s["history"][0]
    assert h["peak"] == 10 + 7 and h["alive_from_step"] == 7       # 2 + 5 alive together, before any free
    assert h["top"][0][2].startswith("miles/loss.py:7") and h["largest"][0][0] == 5

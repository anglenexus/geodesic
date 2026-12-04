"""Memory report for tests/gpu/mem_xp.sh: per case and phase, from grpo/mem_probe.py's per-rank allocator
statistics, the GPU timeline nvidia-smi sampled every 100 ms, the near-OOM refusals torch_memory_saver logged, and
the training step's allocation history (what is alive at the peak).

    python3 tests/gpu/mem_report.py /root/ckpt/memxp              # every case: the summary table
    python3 tests/gpu/mem_report.py /root/ckpt/memxp --case c0    # one case in full, with the history

GiB throughout. Writes <root>/<case>/report.json too.
"""
import argparse
import json
import pickle
import re
from collections import defaultdict
from pathlib import Path

G = 1024 ** 3
REFUSAL = re.compile(r"malloc return OOM since memory_margin_bytes=(\d+) allocation_size=(\d+) free_bytes=(\d+)"
                     r"(?:.*?repeated (\d+)x)?")


def ranks(case: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((case / "save" / "mem").glob("rank*.json"),
                                                      key=lambda p: int(p.stem[4:]))]


def gpu_timeline(case: Path) -> list[tuple[float, int, float, float]]:
    """(unix time, gpu, used GiB, total GiB) from nvidia-smi."""
    out = []
    f = case / "gpu_mem.csv"
    if not f.exists():
        return out
    for line in f.read_text().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 4:
            continue
        try:
            t = float(parts[0])
            out.append((t, int(parts[1]), float(parts[2]) / 1024, float(parts[3]) / 1024))
        except ValueError:
            continue
    return out


def refusals(case: Path) -> dict:
    """torch_memory_saver's refusals: every logged line, counting Ray's 'repeated Nx' folds; the folded lines'
    sizes are unknown, so the min free / max size are over the printed lines only."""
    n, printed, free, size = 0, 0, [], []
    for f in [case / "run.log"]:
        if not f.exists():
            continue
        for line in f.read_text(errors="ignore").splitlines():
            m = REFUSAL.search(line)
            if not m:
                continue
            printed += 1
            n += 1 + (int(m.group(4)) - 1 if m.group(4) else 0)
            size.append(int(m.group(2)) / G)
            free.append(int(m.group(3)) / G)
    return dict(count=n, printed=printed, min_free=min(free) if free else None, max_request=max(size) if size else None)


def perf_times(case: Path) -> dict:
    log = case / "save" / "train.log"
    if not log.exists():
        return {}
    return {k: float(v) for k, v in re.findall(r"'perf/(log_probs_time|actor_train_time|train_time)': ([0-9.]+)",
                                               log.read_text(errors="ignore"))}


def history(pickle_path: Path, start_allocated: int, top: int = 15) -> dict:
    """Replay the allocation history: the peak of allocated memory (the step's start plus allocs minus frees), the
    allocations alive at it grouped by the first non-PyTorch Python frame, and the largest single requests."""
    snap = pickle.load(open(pickle_path, "rb"))
    trace = max(snap["device_traces"], key=len)
    actions = {ev["action"] for ev in trace}
    free = "free_completed" if "free_completed" in actions else "free_requested"
    cur, peak, peak_i, largest, ooms = start_allocated, start_allocated, -1, [], 0
    for i, ev in enumerate(trace):                       # pass 1: where the peak is
        if ev["action"] == "alloc":
            cur += ev["size"]
            largest.append((ev["size"], i))
            if cur > peak:
                peak, peak_i = cur, i
        elif ev["action"] == free:
            cur -= ev["size"]
        elif ev["action"] == "oom":
            ooms += 1
    at_peak = {}
    for ev in trace[:peak_i + 1]:                        # pass 2: what is alive there
        if ev["action"] == "alloc":
            at_peak[ev["addr"]] = ev
        elif ev["action"] == free:
            at_peak.pop(ev["addr"], None)
    largest = [(s, site(trace[i])) for s, i in sorted(largest, key=lambda x: -x[0])[:8]]
    groups = defaultdict(lambda: [0, 0])
    for ev in at_peak.values():
        g = groups[site(ev)]
        g[0] += ev["size"]
        g[1] += 1
    return dict(peak=peak / G, step_start=start_allocated / G, alive_from_step=sum(e["size"] for e in at_peak.values()) / G,
                events=len(trace), oom_events=ooms,
                top=[(s / G, n, k) for k, (s, n) in sorted(groups.items(), key=lambda x: -x[1][0])[:top]],
                largest=[(s / G, k) for s, k in largest])


def site(ev) -> str:
    frames = ev.get("frames") or []
    for f in frames:
        name = f.get("filename", "")
        if "/torch/" in name or name.startswith("<"):
            continue
        return f"{shorten(name)}:{f.get('line')} {f.get('name')}"
    return f"{shorten(frames[0]['filename'])}:{frames[0]['line']}" if frames else "?"


def shorten(path: str) -> str:
    for key in ("megatron/", "miles/", "grpo/", "transformer_engine/", "fla/", "miles_plugins/"):
        i = path.find(key)
        if i >= 0:
            return path[i:]
    return path.rsplit("/", 2)[-1]


def summarize(case: Path) -> dict:
    rs = ranks(case)
    out = dict(case=case.name, ranks=len(rs), refusals=refusals(case), perf=perf_times(case), phases={})
    if rs:
        out.update(recompute_num_layers=rs[0]["recompute_num_layers"], logits_chunk_size=rs[0]["logits_chunk_size"])
    tl = gpu_timeline(case)
    for name in sorted({p["name"] for r in rs for p in r["phases"]}):
        ph = [(r, p) for r in rs for p in r["phases"] if p["name"] == name]
        t0, t1 = min(p["t0"] for _, p in ph), max(p["t1"] for _, p in ph)
        used = [u for t, _, u, _ in tl if t0 <= t <= t1]
        out["phases"][name] = dict(
            seconds=t1 - t0,
            allocated_peak_max=max(p["peaks"]["allocated_bytes.all.peak"] for _, p in ph) / G,
            reserved_peak_max=max(p["peaks"]["reserved_bytes.all.peak"] for _, p in ph) / G,
            inactive_split_peak_max=max(p["peaks"]["inactive_split_bytes.all.peak"] for _, p in ph) / G,
            alloc_retries=sum(p["counts"]["num_alloc_retries"] for _, p in ph),
            alloc_retries_max_rank=max(p["counts"]["num_alloc_retries"] for _, p in ph),
            ooms=sum(p["counts"]["num_ooms"] for _, p in ph),
            device_allocs=sum(p["counts"]["num_device_alloc"] for _, p in ph),
            free_end_min=min(p["free_bytes_end"] for _, p in ph) / G,
            gpu_used_max=max(used) if used else None,
            gpu_samples=len(used),
            per_rank=[dict(rank=r["rank"], dp=r["dp"], allocated_peak=p["peaks"]["allocated_bytes.all.peak"] / G,
                           reserved_peak=p["peaks"]["reserved_bytes.all.peak"] / G,
                           retries=p["counts"]["num_alloc_retries"]) for r, p in ph])
    hist = {}
    for p in sorted((case / "save" / "mem").glob("history_rank*.pickle")):
        rank = int(p.stem.split("rank")[1])
        start = next((ph["start"]["allocated_now"] for r in rs if r["rank"] == rank for ph in r["phases"]
                      if ph["name"] == "train_step"), 0)
        try:
            hist[rank] = history(p, start)
        except Exception as e:                                  # a partial dump: report it, keep the rest
            hist[rank] = dict(error=repr(e))
    out["history"] = hist
    (case / "report.json").write_text(json.dumps(out, indent=1))
    return out


def fmt(x, d=1):
    return "-" if x is None else f"{x:.{d}f}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--case")
    a = p.parse_args()
    cases = [a.root / a.case] if a.case else sorted(d for d in a.root.iterdir() if (d / "save" / "mem").is_dir())
    rows = [summarize(c) for c in cases]
    print(f"{'case':<5}{'rl':>3}{'chunk':>6}  {'phase':<11}{'secs':>6}{'alloc pk':>9}{'resv pk':>8}{'frag pk':>8}"
          f"{'retries':>8}{'max/rk':>7}{'ooms':>5}{'free min':>9}{'smi max':>8}")
    for s in rows:
        for name, ph in s["phases"].items():
            print(f"{s['case']:<5}{s.get('recompute_num_layers', '-'):>3}{s.get('logits_chunk_size', '-'):>6}  "
                  f"{name:<11}{ph['seconds']:>6.0f}{ph['allocated_peak_max']:>9.1f}{ph['reserved_peak_max']:>8.1f}"
                  f"{ph['inactive_split_peak_max']:>8.1f}{ph['alloc_retries']:>8}{ph['alloc_retries_max_rank']:>7}"
                  f"{ph['ooms']:>5}{ph['free_end_min']:>9.1f}{fmt(ph['gpu_used_max']):>8}")
        r = s["refusals"]
        print(f"      torch_memory_saver refusals {r['count']} ({r['printed']} lines printed); min free at a refusal "
              f"{fmt(r['min_free'], 2)}; largest refused request {fmt(r['max_request'], 2)}; perf {s['perf']}")
        if a.case:
            for rank, h in s["history"].items():
                if "error" in h:
                    print(f"  history rank {rank}: {h['error']}")
                    continue
                print(f"  history rank {rank}: peak allocated {h['peak']:.2f} (step start {h['step_start']:.2f}, "
                      f"alive from the step {h['alive_from_step']:.2f}), {h['events']} events, {h['oom_events']} oom")
                for size, n, k in h["top"]:
                    print(f"    {size:7.2f} GiB {n:5d} blocks  {k}")
                print("   largest single requests: " + "; ".join(f"{s_:.2f} {k}" for s_, k in h["largest"][:5]))


if __name__ == "__main__":
    main()

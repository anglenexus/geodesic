"""Compare each layout's LoRA gradient with the one-GPU reference (tests/gpu/grad_check.sh, grpo/grad_dump_hook.py).

    python3 tests/gpu/grad_compare.py /root/ckpt/gradcheck --ref ref

Per case: every rank's dump holds the whole reduced gradient of its tensor-parallel shard. Shards are put back
together along their partition dim; fused layers (e.g. gate and up in one weight) are split per rank, so the order
of the pieces is chosen by matching the assembled starting weights to the reference's, which are the same adapter
in every case. Copies across context- and data-parallel ranks must agree, and are checked.

Prints, against the reference: the global gradient norm and its ratio; per tensor the cosine, the norm ratio and the
relative error ||g - g_ref|| / ||g_ref||, summarized per component (layer index dropped); the worst tensors; the
token counts.
"""
import argparse
import re
import statistics
from collections import defaultdict
from pathlib import Path

import torch


def load_case(d: Path) -> list[dict]:
    files = sorted((d / "save" / "grad_dump").glob("rank*.pt"))
    return [torch.load(f, map_location="cpu", weights_only=False) for f in files]


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


def assemble(shards: list[torch.Tensor], dim: int, ref_w: torch.Tensor | None, w_shards: list[torch.Tensor]):
    """(order k, assembled weights) for the k-way interleave that reproduces the reference weights, k=1 a plain
    concat; (None, None) if none does."""
    for k in (1, 2, 3, 4, 6, 8):
        if any(s.shape[dim] % k for s in w_shards):
            continue
        pieces = [s.chunk(k, dim) for s in w_shards]
        full = torch.cat([p[j] for j in range(k) for p in pieces], dim)
        if ref_w is None or (full.shape == ref_w.shape and rel(full, ref_w) < 1e-2):
            return k, full
    return None, None


def interleave(shards: list[torch.Tensor], dim: int, k: int) -> torch.Tensor:
    pieces = [s.chunk(k, dim) for s in shards]
    return torch.cat([p[j] for j in range(k) for p in pieces], dim)


def full_tensors(ranks: list[dict], ref: dict | None):
    """{name: (grad, weight)} assembled from the cp=0, dp=0 ranks; plus the replica disagreements and the names
    whose shards couldn't be aligned with the reference."""
    by_tp = {r["tp"][0]: r for r in ranks if r["cp"][0] == 0 and r["dp"][0] == 0}
    tp = ranks[0]["tp"][1]
    assert sorted(by_tp) == list(range(tp)), f"missing tp ranks: {sorted(by_tp)}"
    replica_err = 0.0
    for r in ranks:                                         # other cp/dp ranks must hold the same reduced gradient
        base = by_tp[r["tp"][0]]
        if r is base:
            continue
        for n, g in r["grads"].items():
            if g is not None and base["grads"][n] is not None:
                replica_err = max(replica_err, rel(g, base["grads"][n]))
    out, unaligned, tp_replica_err = {}, [], 0.0
    for n, meta in by_tp[0]["meta"].items():
        gs = [by_tp[t]["grads"][n] for t in range(tp)]
        ws = [by_tp[t]["weights"][n] for t in range(tp)]
        if gs[0] is None:
            continue
        ref_w = ref[n][1] if ref is not None and n in ref else None
        if tp > 1 and meta["tp_split"]:
            k, w = assemble(gs, meta["dim"], ref_w, ws)
            if k is None:
                unaligned.append(n)
                out[n] = (None, None, sum(float(g.float().pow(2).sum()) for g in gs) ** 0.5)
                continue
            out[n] = (interleave(gs, meta["dim"], k), w, None)
        else:
            for t in range(1, tp):
                tp_replica_err = max(tp_replica_err, rel(gs[t], gs[0]))
            out[n] = (gs[0], ws[0], None)
    return out, replica_err, tp_replica_err, unaligned


def component(name: str) -> str:
    return re.sub(r"\.layers\.\d+\.", ".layers.*.", name)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--ref", default="ref")
    a = p.parse_args()
    cases = sorted(d.name for d in a.root.iterdir() if (d / "save" / "grad_dump" / "rank0.pt").exists())
    assert a.ref in cases, f"no reference case {a.ref!r} among {cases}"
    ref_ranks = load_case(a.root / a.ref)
    ref, _, _, _ = full_tensors(ref_ranks, None)
    ref = {n: (g, w) for n, (g, w, _) in ref.items()}
    ref_norm = sum(float(g.float().pow(2).sum()) for g, _ in ref.values()) ** 0.5
    print(f"reference {a.ref}: {len(ref)} tensors, grad norm {ref_norm:.6g}, tokens {ref_ranks[0]['total_tokens']}")

    for case in [c for c in cases if c != a.ref]:
        ranks = load_case(a.root / case)
        r0 = ranks[0]
        got, replica_err, tp_replica_err, unaligned = full_tensors(ranks, ref)
        norm = sum(float(g.float().pow(2).sum()) if g is not None else extra ** 2
                   for g, _, extra in got.values()) ** 0.5
        print(f"\n== {case}: tp={r0['tp'][1]} cp={r0['cp'][1]} dp={r0['dp'][1]}, {len(ranks)} ranks")
        print(f"  grad norm {norm:.6g}  ratio to reference {norm / ref_norm:.5f}")
        print(f"  tokens: total {r0['total_tokens']}, per rank {sorted({r['local_tokens'] for r in ranks})}")
        print(f"  copies across cp/dp ranks: max rel diff {replica_err:.2e}; replicated params across tp: "
              f"{tp_replica_err:.2e}")
        if unaligned:
            print(f"  {len(unaligned)} tensors not aligned with the reference (norm only), e.g. {unaligned[:3]}")
        init_err = max((rel(w, ref[n][1]) for n, (g, w, _) in got.items() if w is not None), default=0.0)
        print(f"  starting weights vs reference: max rel diff {init_err:.2e}")
        rows, comp = [], defaultdict(list)
        num = den = dot = gsq = 0.0
        for n, (g, w, _) in got.items():
            if g is None:
                continue
            gr = ref[n][0].float()
            g = g.float()
            cos = float(torch.nn.functional.cosine_similarity(g.flatten(), gr.flatten(), dim=0))
            ratio = float(g.norm() / gr.norm().clamp_min(1e-30))
            err = rel(g, gr)
            num += float((g - gr).pow(2).sum())
            den += float(gr.pow(2).sum())
            dot += float((g * gr).sum())
            gsq += float(g.pow(2).sum())
            rows.append((err, cos, ratio, n))
            comp[component(n)].append((err, cos, ratio))
        print(f"  whole gradient (aligned tensors): rel error {(num / den) ** 0.5:.3e}  "
              f"cosine {dot / max((gsq * den) ** 0.5, 1e-30):.6f}")
        print(f"  {'component':<72} {'n':>3} {'cos min':>9} {'cos med':>9} {'ratio med':>9} {'ratio min':>9} {'ratio max':>9} "
              f"{'err med':>9} {'err max':>9}")
        for c, v in sorted(comp.items()):
            errs, coss, ratios = zip(*v)
            print(f"  {c[-72:]:<72} {len(v):>3} {min(coss):>9.6f} {statistics.median(coss):>9.6f} {statistics.median(ratios):>9.5f} "
                  f"{min(ratios):>9.5f} {max(ratios):>9.5f} {statistics.median(errs):>9.2e} {max(errs):>9.2e}")
        print("  worst tensors:")
        for err, cos, ratio, n in sorted(rows, reverse=True)[:8]:
            print(f"    err {err:.2e} cos {cos:.6f} ratio {ratio:.5f}  {n}")


if __name__ == "__main__":
    main()

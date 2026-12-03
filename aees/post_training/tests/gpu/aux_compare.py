"""Run 3 check (tests/gpu/aux_chunk_check.sh): the auxiliary-reward terms of two cases, from grpo/aux_dump_hook.py's
dumps, and the masking rule within each case.

    python3 tests/gpu/aux_compare.py <root> --ref a0 --case a4

Per case: on every generated token (loss mask 1) the advantage moved by exactly β·A^Q, and on every other response
row (tool and terminal output) not at all. Between the cases, per rank: A^Q and the advantages, max abs and relative
difference.
"""
import argparse
from pathlib import Path

import torch


def load(root: Path, case: str) -> dict[int, dict]:
    return {int(p.stem[4:]): torch.load(p) for p in sorted((root / case / "save" / "aux_dump").glob("rank*.pt"))}


def masking(d: dict) -> dict:
    """Largest violation of: after − before == β·A^Q where the loss mask is 1, == 0 where it is 0."""
    on, off, n_on, n_off = 0.0, 0.0, 0, 0
    for q, b, a, m in zip(d["aux_q"], d["adv_before"], d["adv_after"], d["loss_mask"]):
        delta, m = a - b, m.bool()
        on = max(on, float((delta[m] - d["beta"] * q[m]).abs().max()) if m.any() else 0.0)
        off = max(off, float(delta[~m].abs().max()) if (~m).any() else 0.0)
        n_on, n_off = n_on + int(m.sum()), n_off + int((~m).sum())
    return dict(generated_rows=n_on, other_rows=n_off, max_err_generated=on, max_delta_other=off)


def diff(xs: list[torch.Tensor], ys: list[torch.Tensor]) -> dict:
    assert len(xs) == len(ys) and all(x.shape == y.shape for x, y in zip(xs, ys)), "different samples or lengths"
    x, y = torch.cat(xs).double(), torch.cat(ys).double()
    return dict(rows=x.numel(), max_abs=float((x - y).abs().max()) if x.numel() else 0.0,
                rel=float((x - y).norm() / y.norm().clamp_min(1e-30)), ref_rms=float(y.pow(2).mean().sqrt()))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--ref", default="a0")
    p.add_argument("--case", default="a4")
    a = p.parse_args()
    ref, case = load(a.root, a.ref), load(a.root, a.case)
    assert ref and sorted(ref) == sorted(case), f"ranks: {sorted(ref)} vs {sorted(case)}"
    for name, dumps in ((a.ref, ref), (a.case, case)):
        d0 = next(iter(dumps.values()))
        print(f"{name}: beta {d0['beta']}, logits chunk {d0['logits_chunk_size']}")
        for r, d in dumps.items():
            print(f"  rank {r} masking: {masking(d)}")
    for r in sorted(ref):
        print(f"rank {r} A^Q {a.case} vs {a.ref}: {diff(case[r]['aux_q'], ref[r]['aux_q'])}")
        print(f"rank {r} advantage {a.case} vs {a.ref}: {diff(case[r]['adv_after'], ref[r]['adv_after'])}")


if __name__ == "__main__":
    main()

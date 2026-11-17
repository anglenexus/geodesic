"""GPU test of --opd-baseline exact: checks Miles' dumped train data against an independent HF computation.

    python3 aux_q_check.py <train dump .pt or dir of rank dumps> <rollout .pt> <base HF dir> <teacher HF dir> <coef>
        [--reply-only <think end id>]

With context parallel each rank's dump holds its own rows of every sample (the zigzag halves, in the log-probs'
layout); they are put back together with Miles' assemble_log_prob_from_cp before the comparison. --reply-only: the
advantages carry coef·A^Q on reply tokens only (Miles' aux_reply_mask on the whole response).

Reference, per sample and response position t (target x = token t+1): A^Q = Q(s_t, x) − Σ_a softmax(z_π)(a)·Q(s_t, a),
Q = the teacher's raw logits, z_π = the base model's (the policy at step 0: LoRA B = 0). Checks Miles' aux_q against
it, and advantages − GRPO term = coef·aux_q.
"""
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM


def load(path):
    cfg = AutoConfig.from_pretrained(path)
    cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    return AutoModelForCausalLM.from_pretrained(path, config=cfg, dtype=torch.bfloat16).cuda().eval()


def grpo(rewards, groups):
    out = torch.zeros(len(rewards))
    for g in set(groups):
        idx = [i for i, x in enumerate(groups) if x == g]
        r = torch.tensor([rewards[i] for i in idx])
        a = r - r.mean()
        if len(r) > 1 and r.std() > 0:
            a = a / (r.std() + 1e-6)
        out[idx] = a
    return out


def load_dump(dump: str) -> dict:
    """One rank's rollout data, or, for a directory of rank dumps (context parallel, TP rank 0 of each CP rank),
    the per-sample aux_q and advantages put back together over the CP ranks."""
    p = Path(dump)
    if p.is_file():
        d = torch.load(p, weights_only=False)
        return d.get("rollout_data", d)
    dumps = [torch.load(f, weights_only=False) for f in sorted(p.glob("*.pt"))]
    assert dumps, f"no dumps in {dump}"
    by_cp = {d["cp_rank"]: d for d in dumps}
    cp, fmt = dumps[0]["cp_size"], dumps[0]["qkv_format"]
    assert sorted(by_cp) == list(range(cp)) and len(dumps) == cp, "one dump per CP rank (DP 1) expected"
    data = dict(by_cp[0]["rollout_data"])
    if cp == 1:
        return data
    from miles.backends.training_utils.data.context_parallel import assemble_log_prob_from_cp

    seq = [x["rollout_data"] for x in (by_cp[r] for r in range(cp))]
    assert all([int(i) for i in x["sample_indices"]] == [int(i) for i in data["sample_indices"]] for x in seq)
    msl = data.get("max_seq_lens")
    for key in ("aux_q", "advantages"):
        data[key] = [assemble_log_prob_from_cp({r: torch.as_tensor(seq[r][key][j]).float().cpu() for r in range(cp)},
                                               data["total_lengths"][j], data["response_lengths"][j], cp, fmt,
                                               msl[j] if msl is not None else None)
                     for j in range(len(data["aux_q"]))]
    print(f"assembled aux_q and advantages from {cp} context-parallel ranks")
    return data


def main(dump, roll, base, teacher, coef, think_end=None):
    data = load_dump(dump)
    print("dump keys:", sorted(k for k in data if not k.startswith("_"))[:40])
    samples = torch.load(roll, weights_only=False)["samples"]
    pi_model, q_model = load(base), load(teacher)
    assert torch.equal(pi_model.lm_head.weight, q_model.lm_head.weight), "the teacher must share the output layer"
    g = grpo([s["reward"] for s in samples], [s["group_index"] for s in samples])
    worst, corr_in = 0.0, []
    order = [int(x) for x in data["sample_indices"]]               # Miles' row j holds rollout sample order[j]
    assert sorted(order) == list(range(len(samples))), order
    for j, i in enumerate(order):
        s = samples[i]
        ids = torch.tensor(s["tokens"], device="cuda")[None]
        R, T = s["response_length"], len(s["tokens"])
        with torch.no_grad():
            zp, zq = pi_model(input_ids=ids).logits[0].float(), q_model(input_ids=ids).logits[0].float()
        rows = torch.arange(T - R - 1, T - 1, device="cuda")
        x = ids[0, rows + 1]
        ref = zq[rows].gather(-1, x[:, None]).squeeze(-1) - (zp[rows].softmax(-1) * zq[rows]).sum(-1)
        got = torch.as_tensor(data["aux_q"][j]).float().cuda()
        assert got.shape == ref.shape, (got.shape, ref.shape)
        err = (got - ref).abs().mean().item() / (ref.abs().mean().item() + 1e-3)
        c = torch.corrcoef(torch.stack([got, ref]))[0, 1].item()
        worst = max(worst, err); corr_in.append(c)
        adv = torch.as_tensor(data["advantages"][j]).float().cuda()
        aux = got
        if think_end is not None:                                   # --opd-aux-reply-only
            from miles.backends.training_utils.loss.hub.opd import aux_reply_mask

            aux = got * aux_reply_mask(torch.tensor(s["tokens"][-R:]), torch.tensor(s["loss_mask"]), think_end).cuda()
        diff = (adv - g[i].item() - coef * aux).abs().max().item()
        print(f"sample {i} (row {j}): R={R} rel_err={err:.4f} corr={c:.5f} |adv - grpo - coef*aux_q|max={diff:.2e} "
              f"aux_q mean={got.mean():.3f} std={got.std():.3f}")
        assert diff < 1e-3, "advantages != GRPO + coef·A^Q"
    assert worst < 0.05 and min(corr_in) > 0.99, (worst, min(corr_in))
    print(f"AUX_Q_E2E_OK worst_rel_err={worst:.4f} min_corr={min(corr_in):.5f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], a[3], float(a[4]), int(a[6]) if len(a) > 6 and a[5] == "--reply-only" else None)

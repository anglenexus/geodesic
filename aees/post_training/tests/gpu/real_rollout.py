"""A gradient-check rollout from real trajectories (tests/gpu/grad_check.sh with ROLLOUT_NPZ): token ids and a 0/1
loss mask per trajectory (1 = model-generated, 0 = context and tool observations), read from an .npz with arrays
tokens<i>, mask<i> and rewards. Prompt = the tokens before the first generated one, response = the rest.

    python3 tests/gpu/real_rollout.py <in .npz> <out .pt>      # inside the Miles image (miles.utils.types)

The .npz holds token ids only and stays off the repo.
"""
import argparse
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("npz", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    from miles.utils.types import Sample

    d = np.load(a.npz)
    rewards = d["rewards"].tolist()
    samples, total, trained = [], 0, 0
    for i, reward in enumerate(rewards):
        tokens, mask = d[f"tokens{i}"].tolist(), d[f"mask{i}"].astype(int).tolist()
        first = mask.index(1)
        response_mask = mask[first:]
        s = Sample(group_index=i // 8, index=i, prompt="x", tokens=tokens, response_length=len(tokens) - first,
                   reward=float(reward), loss_mask=response_mask, rollout_log_probs=[-0.3] * (len(tokens) - first),
                   status=Sample.Status.COMPLETED,
                   metadata={"reward": float(reward), "exit_status": "Submitted", "agent_metrics": {}})
        samples.append(s.to_dict())
        total += len(tokens); trained += sum(response_mask)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(rollout_id=0, metadata={}, samples=samples), a.out)
    print(f"REAL_ROLLOUT_OK samples={len(samples)} tokens={total:,} trained={trained:,} rewards={rewards}")


if __name__ == "__main__":
    main()

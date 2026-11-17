"""A synthetic GRPO step shaped like the real one, for timing the training phase on one 8xH100 node (E1,
tests/gpu/e1_node8_step.sh): 20 tasks x 8 trajectories, lengths drawn from the full TB 2.1 run's thinking-on
trajectories on the 20 training tasks (final context, truncated at a 15-min agent cap), plus one 65,536-token
trajectory for the memory peak. Token ids are random; each turn is a generated run (thinking, </think>, reply) then a
tool observation, so --opd-aux-reply-only has replies to find.

    python3 tests/gpu/e1_rollout.py <out .pt> [--vocab 248320]      # inside the Miles image (miles.utils.types)
"""
import argparse
import random
from pathlib import Path

import torch

# Final context (prompt + last output) of the 95 trajectories with a model call, tb21full_1112_1454b, 20 training
# tasks, steps within 15 min of the agent start (mean 20,162, median 14,614, p90 46,108).
LENGTHS = [1042, 1087, 2385, 2397, 3043, 4867, 4882, 5016, 5176, 5230, 6117, 6242, 7087, 7160, 7308, 7709, 7762, 7876,
           7945, 8040, 8392, 8599, 8803, 8824, 8874, 8932, 8933, 9083, 9085, 9185, 9600, 9954, 10358, 10456, 10943,
           10979, 11083, 11145, 11488, 12687, 12877, 12955, 13395, 14135, 14310, 14392, 14464, 14614, 14987, 15588,
           15724, 15798, 15922, 16208, 16452, 16839, 17380, 17875, 18068, 18302, 18673, 18976, 23723, 24586, 25678,
           26261, 26268, 28021, 29993, 31516, 31857, 32106, 32801, 33757, 33919, 35096, 35640, 36446, 36786, 36859,
           38655, 38780, 38826, 40356, 42679, 46108, 47376, 48319, 49206, 49241, 50150, 50880, 51475, 52815, 55498]
THINK_END = 248069
PROMPT = 1500                       # system prompt + task instruction
TURN_GENERATED, TURN_OBSERVATION = (300, 1500), (100, 1200)   # tokens per turn: model output, then tool output


def trajectory(total: int, rng: random.Random, vocab: int) -> tuple[list[int], list[int], list[int]]:
    """(prompt ids, response ids, loss mask) with len(prompt) + len(response) == total."""
    tok = lambda n: [rng.randrange(1000, min(vocab, 240000)) for _ in range(n)]
    prompt, response, mask = tok(min(PROMPT, total - 1)), [], []
    while len(prompt) + len(response) < total:
        room = total - len(prompt) - len(response)
        n = min(rng.randint(*TURN_GENERATED), room)
        run = tok(n)
        if n > 20:
            run[rng.randrange(n // 2, n - 5)] = THINK_END            # thinking, then the reply
        response += run; mask += [1] * n
        room -= n
        if room > 0:
            m = min(rng.randint(*TURN_OBSERVATION), room)
            response += tok(m); mask += [0] * m
    return prompt, response, mask


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--vocab", type=int, default=248320)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lengths", help="comma-separated trajectory lengths instead of the 160 drawn ones (grad_check.sh)")
    p.add_argument("--rewards", help="comma-separated rewards, one per trajectory (with --lengths)")
    a = p.parse_args()
    from miles.utils.types import Sample

    rng = random.Random(a.seed)
    if a.lengths:
        lengths = [int(x) for x in a.lengths.split(",")]
    else:
        lengths = [rng.choice(LENGTHS) for _ in range(160)]
        lengths[0] = 65536                                              # the longest a trajectory can be
    rewards = [float(x) for x in a.rewards.split(",")] if a.rewards else None
    samples = []
    for i, total in enumerate(lengths):
        prompt, response, mask = trajectory(total, rng, a.vocab)
        reward = rewards[i] if rewards else float(rng.random() < 0.46)  # Qwen's pass rate on these tasks
        s = Sample(group_index=i // 8, index=i, prompt="x", tokens=prompt + response, response_length=len(response),
                   reward=reward, loss_mask=mask, rollout_log_probs=[-0.3] * len(response),
                   status=Sample.Status.COMPLETED,
                   metadata={"reward": reward, "exit_status": "Submitted", "agent_metrics": {}})   # as the agent
                                                                    # server replies, so infra_filter keeps it
        samples.append(s.to_dict())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(rollout_id=0, metadata={}, samples=samples), a.out)
    print(f"E1_ROLLOUT_OK samples={len(samples)} tokens={sum(lengths):,} max={max(lengths):,}")


if __name__ == "__main__":
    main()

"""monitor/compare.py parse(): a resumed run's log keeps only the steps up to its checkpoint from before the resume."""
from monitor import compare


def line(kind, k, metrics):
    return f"[2026-11-16 10:00:00] log_utils.py:12 - {kind} {k}: {metrics}\n"


def test_resume_marker_drops_the_redone_steps():
    log = (line("rollout", 0, {"rollout/raw_reward": 0.2}) + line("step", 0, {"train/loss": 1.0})
           + line("rollout", 1, {"rollout/raw_reward": 0.3}) + line("step", 1, {"train/loss": 0.9})
           + line("rollout", 2, {"rollout/raw_reward": 0.9, "rollout/stale_only": 1.0})   # cut off: not saved
           + "aees-resume start_rollout=2 from=/root/ckpt/r/iter_0000001/adapter at 2026-11-16T11:00:00Z\n"
           + line("rollout", 2, {"rollout/raw_reward": 0.4}) + line("step", 2, {"train/loss": 0.8}))
    steps = compare.parse(log)
    assert sorted(steps) == [1, 2, 3]
    assert steps[3] == {"rollout/raw_reward": 0.4, "train/loss": 0.8}          # no stale key from the lost attempt
    assert steps[2]["train/loss"] == 0.9


def test_fresh_marker_and_no_marker():
    log = line("rollout", 0, {"rollout/raw_reward": 0.5})
    assert compare.parse(log) == {1: {"rollout/raw_reward": 0.5}}
    assert compare.parse("aees-resume start_rollout=0 from=fresh at x\n" + log) == {1: {"rollout/raw_reward": 0.5}}

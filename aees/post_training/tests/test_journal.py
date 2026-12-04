"""grpo/journal.py with a fake Miles: a rollout cut off by a preemption resumes with its finished trials reused
exactly and only the rest rerun; torn and corrupt journals are detected; journals of other weights are not reused."""
import asyncio
import dataclasses
import enum
import random
from pathlib import Path

import pytest

from grpo import journal, run_state
from test_run_state import make_ckpt


class Status(enum.Enum):
    COMPLETED = "completed"
    TRUNCATED = "truncated"
    ABORTED = "aborted"
    FAILED = "failed"


@dataclasses.dataclass
class Sample:                                              # the fields of Miles' Sample the journal must keep
    index: int
    prompt: str
    label: str
    tokens: list = dataclasses.field(default_factory=list)
    rollout_log_probs: list | None = None
    loss_mask: list | None = None
    status: Status = Status.COMPLETED
    metadata: dict = dataclasses.field(default_factory=dict)

    def to_dict(self):
        d = dataclasses.asdict(self)
        d["status"] = self.status.value
        return d

    @staticmethod
    def from_dict(d):
        return Sample(**{**d, "status": Status(d["status"])})


@dataclasses.dataclass(frozen=True)
class Out:
    samples: object


@dataclasses.dataclass
class Inp:
    sample: Sample
    evaluation: bool = False


TASKS = [f"task{i}" for i in range(4)]
GROUP = 4


def prompts():
    return [Sample(index=t * GROUP + g, prompt=f"solve {name}", label=name) for t, name in enumerate(TASKS)
            for g in range(GROUP)]


class Agent:
    """The agent loop: each trial is random. deterministic=True: seeded by the trial, as if the same weights and seed
    gave the same trial; False: a rerun gives a different trial (what really happens)."""

    def __init__(self, deterministic=True, aborted=(), unreachable=()):
        self.calls, self.deterministic, self.aborted = [], deterministic, set(aborted)
        self.unreachable = set(unreachable)                # the agent server died: no exit_status in the reply

    async def __call__(self, inp):
        s = inp.sample
        self.calls.append(s.index)
        rng = random.Random(s.index if self.deterministic else random.random())
        n = rng.randint(3, 9)
        out = dataclasses.replace(s, tokens=[rng.randint(0, 50000) for _ in range(n)],
                                  rollout_log_probs=[-rng.random() for _ in range(n)], loss_mask=[1] * n,
                                  metadata={"reward": 0.0, "agent_metrics": {}} if s.index in self.unreachable else
                                  {"reward": float(rng.random() < 0.5), "exit_status": "Submitted",
                                   "agent_metrics": {"turns": n}},
                                  status=Status.ABORTED if s.index in self.aborted else Status.COMPLETED)
        return Out(samples=out)


def gen(agent):
    return lambda inp: journal.journaled_generate(inp, inner=agent, to_dict=Sample.to_dict,
                                                  from_dict=Sample.from_dict, wrap=Out)


async def rollout(j, agent, stop_after=None, evaluation=False):
    """Miles' rollout: every trial at once; stop_after: the node dies after that many trials finished."""
    journal.ACTIVE = j
    g, done = gen(agent), []
    try:
        for s in prompts():
            if stop_after is not None and len(done) >= stop_after:
                raise KeyboardInterrupt                   # the preemption
            done.append((await g(Inp(s, evaluation))).samples)
    finally:
        journal.ACTIVE = None
    return done


def next_step(samples):
    """A stand-in for the training step: GRPO advantages per group, then a deterministic 'update'."""
    by_task = {}
    for s in samples:
        by_task.setdefault(s.label, []).append(s)
    update = 0.0
    for group in by_task.values():
        rewards = [s.metadata["reward"] for s in group]
        mean = sum(rewards) / len(rewards)
        for s, r in zip(group, rewards):
            update += (r - mean) * sum(s.rollout_log_probs)
    return update


def run(coro):
    return asyncio.run(coro)


def test_resume_reuses_finished_trials_and_gives_the_same_next_step(tmp_path):
    full = run(rollout(journal.Journal(tmp_path / "ref", 7, "ckpt:abc"), Agent()))

    agent1 = Agent()
    j1 = journal.Journal(tmp_path / "j", 7, "ckpt:abc")
    with pytest.raises(KeyboardInterrupt):
        run(rollout(j1, agent1, stop_after=9))
    j1.close()                                            # the process is gone; the file is what survives

    agent2 = Agent()
    j2 = journal.Journal(tmp_path / "j", 7, "ckpt:abc")
    resumed = run(rollout(j2, agent2))
    assert agent2.calls == list(range(9, 16))             # only the unfinished trials ran again
    assert j2.reused == 9 and j2.recorded == 7
    assert [s.to_dict() for s in resumed] == [s.to_dict() for s in full]
    assert next_step(resumed) == next_step(full)


def test_reused_trials_are_the_originals_even_when_a_rerun_would_differ(tmp_path):
    agent1 = Agent(deterministic=False)
    j1 = journal.Journal(tmp_path, 3, "ckpt:w")
    with pytest.raises(KeyboardInterrupt):
        first = run(rollout(j1, agent1, stop_after=10))
    j1.close()
    j1_samples = {i: journal.read_records(j1.path)[0][1 + i]["samples"][0] for i in range(10)}
    resumed = run(rollout(journal.Journal(tmp_path, 3, "ckpt:w"), Agent(deterministic=False)))
    assert [s.to_dict() for s in resumed[:10]] == [j1_samples[i] for i in range(10)]


def test_torn_last_record_is_dropped_and_appends_continue(tmp_path):
    j = journal.Journal(tmp_path, 1, "ckpt:w")
    with pytest.raises(KeyboardInterrupt):
        run(rollout(j, Agent(), stop_after=5))
    j.close()
    with open(j.path, "ab") as f:                         # the write the preemption cut: header, half a payload
        f.write(journal._frame({"index": 5, "key": "k", "samples": [], "is_list": False})[:30])
    records, good, torn = journal.read_records(j.path)
    assert torn and len(records) == 6                     # header + 5
    agent = Agent()
    j2 = journal.Journal(tmp_path, 1, "ckpt:w")
    run(rollout(j2, agent))
    j2.close()
    assert agent.calls == list(range(5, 16))
    records, _, torn = journal.read_records(j2.path)
    assert not torn and len(records) == 17


def test_corrupt_record_sets_the_journal_aside(tmp_path):
    j = journal.Journal(tmp_path, 2, "ckpt:w")
    run(rollout(j, Agent()))
    j.close()
    data = bytearray(j.path.read_bytes())
    data[len(data) // 2] ^= 0xFF                          # a flipped byte in a middle record
    j.path.write_bytes(bytes(data))
    with pytest.raises(journal.JournalCorrupt):
        journal.read_records(j.path)
    agent = Agent()
    j2 = journal.Journal(tmp_path, 2, "ckpt:w")
    run(rollout(j2, agent))
    assert agent.calls == list(range(16)) and j2.reused == 0
    assert len(list(tmp_path.glob("rollout_2.bin.stale-*"))) == 1     # kept for a look, never reused


@pytest.mark.parametrize("second", ["ckpt:other", None])
def test_journal_of_other_or_unnamed_weights_is_not_reused(tmp_path, second):
    first = "ckpt:w" if second else None
    j = journal.Journal(tmp_path, 4, first)
    run(rollout(j, Agent()))
    j.close()
    agent = Agent()
    run(rollout(journal.Journal(tmp_path, 4, second), agent))
    assert agent.calls == list(range(16))


def test_a_different_prompt_at_the_same_index_reruns(tmp_path):
    j = journal.Journal(tmp_path, 0, "init:x")
    run(rollout(j, Agent()))
    j.close()
    j2 = journal.Journal(tmp_path, 0, "init:x")
    j2.restored[3]["key"] = "another prompt"
    agent = Agent()
    run(rollout(j2, agent))
    assert agent.calls == [3]


def test_aborted_and_eval_trials_are_not_journaled(tmp_path):
    j = journal.Journal(tmp_path, 6, "ckpt:w")
    run(rollout(j, Agent(aborted={2, 11})))
    assert j.recorded == 14
    j2 = journal.Journal(tmp_path / "eval", 6, "ckpt:w")
    run(rollout(j2, Agent(), evaluation=True))
    assert j2.recorded == 0


def test_prune_keeps_the_last_two_rollouts_and_moves_trained_ones_for_upload(tmp_path):
    for k in range(5):
        journal.Journal(tmp_path, k, "ckpt:w").close()
    (tmp_path / "rollout_1.bin.stale-x").write_bytes(b"")
    gone = journal.prune(tmp_path, keep_from=3)
    assert sorted(p.name for p in tmp_path.glob("rollout_*")) == ["rollout_3.bin", "rollout_4.bin"]
    assert sorted(p.name for p in (tmp_path / "trained").iterdir()) == ["rollout_0.bin", "rollout_1.bin", "rollout_2.bin"]
    assert len(gone) == 4                                         # the set-aside journal is deleted


def test_with_run_state_a_resume_from_the_same_checkpoint_reuses_and_a_retrained_one_does_not(tmp_path):
    """The real chain: rollout k's journal is keyed on sealed checkpoint k-1."""
    save = tmp_path / "run"
    make_ckpt(save, 4)
    wid = run_state.weights_id(save, 5, 2)
    j = journal.Journal(save / "journal", 5, wid)
    with pytest.raises(KeyboardInterrupt):
        run(rollout(j, Agent(), stop_after=12))
    j.close()
    agent = Agent()                                       # restart: same disk, same checkpoint 4
    run(rollout(journal.Journal(save / "journal", 5, run_state.weights_id(save, 5, 2)), agent))
    assert agent.calls == [12, 13, 14, 15]
    import shutil                                         # checkpoint 4 replaced by a retrained one
    shutil.rmtree(run_state.iter_dir(save, 4).parent)
    make_ckpt(save, 4, payload=b"z" * 1000)
    agent = Agent()
    run(rollout(journal.Journal(save / "journal", 5, run_state.weights_id(save, 5, 2)), agent))
    assert agent.calls == list(range(16))


def test_miles_glue_journals_a_rollout_and_resumes_it(tmp_path, monkeypatch):
    """grpo/journal_rollout.py against fake Miles modules: RolloutFn opens the journal keyed on the sealed checkpoint,
    generate() goes through it; a second process reuses what the first finished."""
    import importlib
    import sys
    import types

    agent = Agent()
    calls = {"stop_after": 6}

    class BaseRolloutFn:                                  # Miles' Harbor example RolloutFn: runs every trial
        def __init__(self, args):
            self.state = types.SimpleNamespace(args=args)

        async def _call_train(self, input):
            from grpo import journal_rollout
            out = []
            for s in prompts():
                if calls["stop_after"] is not None and len(out) >= calls["stop_after"]:
                    raise KeyboardInterrupt
                out.append((await journal_rollout.generate(Inp(s))).samples)
            return out

    fakes = {
        "generate": types.SimpleNamespace(RolloutFn=BaseRolloutFn),
        "miles": types.ModuleType("miles"), "miles.rollout": types.ModuleType("miles.rollout"),
        "miles.rollout.base_types": types.SimpleNamespace(GenerateFnOutput=Out),
        "miles.rollout.inference_rollout": types.ModuleType("miles.rollout.inference_rollout"),
        "miles.rollout.inference_rollout.compatibility": types.SimpleNamespace(load_generate_function=lambda path: agent),
        "miles.utils": types.ModuleType("miles.utils"),
        "miles.utils.types": types.SimpleNamespace(Sample=Sample),
    }
    for name, mod in fakes.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setenv("ACTOR_WORLD_SIZE", "2")
    monkeypatch.delitem(sys.modules, "grpo.journal_rollout", raising=False)
    jr = importlib.import_module("grpo.journal_rollout")

    save = tmp_path / "run"
    make_ckpt(save, 2)                                    # rollout 3 runs with checkpoint 2's weights
    args = types.SimpleNamespace(save=str(save))
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(jr.RolloutFn(args)._call_train(types.SimpleNamespace(rollout_id=3)))
    assert journal.ACTIVE is None                         # cleared even when the rollout dies
    assert agent.calls == list(range(6))
    assert (run_state.iter_dir(save, 2) / run_state.COMPLETE).is_file()      # sealed on the way in
    agent.calls.clear()
    calls["stop_after"] = None
    out = asyncio.run(jr.RolloutFn(args)._call_train(types.SimpleNamespace(rollout_id=3)))
    assert agent.calls == list(range(6, 16)) and len(out) == 16


def test_the_wrapper_passes_the_inner_generate_functions_flags_to_miles(monkeypatch):
    """Miles registers a generate function's flags via its add_arguments; without it --custom-agent-function-path and
    --max-seq-len are rejected (node 1, 2026-11-16)."""
    import argparse
    import importlib
    import sys
    import types

    def inner():
        pass
    inner.add_arguments = lambda p: (p.add_argument("--custom-agent-function-path"), p.add_argument("--max-seq-len"))
    fakes = {
        "generate": types.SimpleNamespace(RolloutFn=object),
        "miles": types.ModuleType("miles"), "miles.rollout": types.ModuleType("miles.rollout"),
        "miles.rollout.base_types": types.SimpleNamespace(GenerateFnOutput=Out),
        "miles.rollout.inference_rollout": types.ModuleType("miles.rollout.inference_rollout"),
        "miles.rollout.inference_rollout.compatibility": types.SimpleNamespace(load_generate_function=lambda path: inner),
        "miles.utils": types.ModuleType("miles.utils"),
        "miles.utils.types": types.SimpleNamespace(Sample=Sample),
        "fake_agentic": types.SimpleNamespace(generate=inner),
    }
    for name, mod in fakes.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setenv("JOURNAL_INNER_GENERATE", "fake_agentic.generate")
    monkeypatch.delitem(sys.modules, "grpo.journal_rollout", raising=False)
    jr = importlib.import_module("grpo.journal_rollout")
    parser = argparse.ArgumentParser()
    jr.generate.add_arguments(parser)
    a = parser.parse_args(["--custom-agent-function-path", "swe_agent_function.run", "--max-seq-len", "65536"])
    assert a.max_seq_len == "65536"


def test_infrastructure_failures_are_not_journaled_and_rerun_on_resume(tmp_path):
    """Gen 2, step 6: a preemption killed the agent server under 44 running trials. Their failures must rerun on
    resume, not be replayed into a step that infra_filter then rejects."""
    j = journal.Journal(tmp_path, 5, "ckpt:w")
    run(rollout(j, Agent(unreachable={2, 9, 10})))
    j.close()
    assert j.recorded == 13
    j2 = journal.Journal(tmp_path, 5, "ckpt:w")
    agent = Agent()
    done = run(rollout(j2, agent))
    assert sorted(agent.calls) == [2, 9, 10] and j2.reused == 13
    assert sorted(s.index for s in done) == list(range(16))     # every task still gets its full group
    assert all(s.metadata.get("exit_status") for s in done)


def test_a_journal_that_already_holds_infrastructure_failures_reruns_them(tmp_path):
    """A journal written before the fix: its infra-failed records are skipped on resume, the rest reused."""
    j = journal.Journal(tmp_path, 5, "ckpt:w")
    for s in prompts():
        bad = s.index in (1, 6)
        d = dataclasses.replace(s, metadata={} if bad else {"exit_status": "Submitted", "reward": 1.0}).to_dict()
        j.append(s.index, journal.prompt_key(s), [d], False)
    j.close()
    j2 = journal.Journal(tmp_path, 5, "ckpt:w")
    assert sorted(set(range(16)) - set(j2.restored)) == [1, 6]
    agent = Agent()
    run(rollout(j2, agent))
    assert sorted(agent.calls) == [1, 6]
    j2.close()
    j3 = journal.Journal(tmp_path, 5, "ckpt:w")                  # the reruns are journaled after the bad records
    assert sorted(j3.restored) == list(range(16)) and journal.infra_failure(j3.restored[1]["samples"]) is None

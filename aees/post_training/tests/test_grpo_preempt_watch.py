"""scripts/grpo_preempt_watch.py: the decision table, and whole sequences of polls against a fake node."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import grpo_preempt_watch as w  # noqa: E402

W = w.REBOOT_WINDOW_SEC


@pytest.mark.parametrize("state,final,alive,uptime,code,want", [
    ("RUNNING", ["BACKUP_OK", "deleting node"], None, None, None, "teardown"),
    ("RUNNING", ["BACKUP_INCOMPLETE", "missing x"], False, 99999, 0, "review"),
    ("STOPPED", None, None, None, None, "start"),
    ("STOPPING", None, None, None, None, "start"),
    ("GONE", None, None, None, None, "recreate"),
    ("RUNNING", None, None, None, None, "wait"),                # ssh not up yet
    ("RUNNING", None, True, 50, None, "ok"),
    ("RUNNING", None, False, W - 1, None, "relaunch"),          # back from a preemption
    ("RUNNING", None, False, W - 1, 1, "relaunch"),             # rebooted right after a crash: still a restart
    ("RUNNING", None, False, W + 1, 1, "crashed"),
    ("RUNNING", None, False, W + 1, None, "crashed"),           # train killed without an exit code
    ("RUNNING", None, False, W + 1, 0, "relaunch"),             # done but finish not running: start finish
    ("STARTING", None, None, None, None, "wait"),
    (None, None, None, None, None, "wait"),                     # API error
])
def test_decide(state, final, alive, uptime, code, want):
    assert w.decide(state, final, alive, uptime, code) == want


class FakeNode:
    """A scripted node: each poll pops (state, final, alive, uptime, exit); actions are recorded."""

    def __init__(self, polls, start_ok=True, launch_ok=True, recreate=(False, "no cmd")):
        self.polls, self.actions, self.events = list(polls), [], []
        self.start_ok, self.launch_ok, self.recreate_result = start_ok, launch_ok, recreate
        self.args = SimpleNamespace(run="r1", max_failures=3, max_crash_relaunches=2, keep_node=False)
        self.cur = None

    def state(self):
        self.cur = self.polls.pop(0)
        return self.cur[0]

    def final(self):
        return self.cur[1]

    def probe(self):
        return self.cur[2], self.cur[3], self.cur[4]

    def start(self):
        self.actions.append("start")
        return self.start_ok, "no capacity"

    def launch(self):
        self.actions.append("launch")
        return self.launch_ok, "ssh failed"

    def recreate(self):
        self.actions.append("recreate")
        return self.recreate_result

    def delete(self):
        self.actions.append("delete")
        return True

    def stop(self):
        self.actions.append("stop")
        return True, ""

    def record(self, kind, message, state):
        self.events.append(kind)


def drive(node, n=None):
    memo, results = {}, []
    for _ in range(n or len(node.polls)):
        results.append(w.tick(node, memo))
        if results[-1]:
            break
    return results


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setattr(w, "notify", lambda m: None)


def test_preemption_restart_relaunch_then_done():
    node = FakeNode([("RUNNING", None, True, 4000, None), ("STOPPED", None, None, None, None),
                     ("STOPPED", None, None, None, None), ("STARTING", None, None, None, None),
                     ("RUNNING", None, None, None, None), ("RUNNING", None, False, 90, None),
                     ("RUNNING", None, True, 150, None), ("RUNNING", ["BACKUP_OK"], True, 9000, 0)])
    assert drive(node)[-1] == "done"
    assert node.actions == ["start", "start", "launch", "delete"]
    assert node.events == ["preempted", "relaunched", "done"]              # one notice per preemption


def test_crash_relaunches_are_capped():
    crash = ("RUNNING", None, False, 9999, 1)
    node = FakeNode([crash, crash, crash])
    assert drive(node)[-1] == "review"
    assert node.actions == ["launch", "launch"]
    assert node.events == ["crash_relaunched", "crash_relaunched", "crashed"]


def test_a_failing_action_gives_up_after_max_failures():
    stopped = ("STOPPED", None, None, None, None)
    node = FakeNode([stopped] * 5, start_ok=False)
    assert drive(node)[-1] == "review"
    assert node.actions == ["start"] * 3 and node.events[-1] == "gave_up"


def test_success_resets_the_failure_count():
    stopped, ok = ("STOPPED", None, None, None, None), ("RUNNING", None, True, 100, None)
    node = FakeNode([stopped, stopped, ok, stopped, stopped, ok], start_ok=False)
    assert drive(node) == [None] * 6


def test_backup_incomplete_is_left_for_review():
    node = FakeNode([("RUNNING", ["BACKUP_INCOMPLETE", "missing iter_9"], False, 9999, 0)])
    assert drive(node) == ["review"] and node.actions == []


def test_gone_node_without_recreate_command_gives_up():
    gone = ("GONE", None, None, None, None)
    node = FakeNode([gone] * 4)
    assert drive(node)[-1] == "review"
    assert node.actions == ["recreate"] * 3


def test_keep_node_stops_instead_of_deleting_when_done():
    """Gen 2's GRPO on Node B: the disk stays for later stages (aees/reward GENERATIONS.md)."""
    node = FakeNode([("RUNNING", ["BACKUP_OK"], True, 9000, 0)])
    node.args.keep_node = True
    assert drive(node) == ["done"] and node.actions == ["stop"] and node.events == ["done"]

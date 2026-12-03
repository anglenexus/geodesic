"""monitor/grpo_runs.py's node status and archive on the laptop: Nebius' state and address of each run's node (a
stand-in CLI), the host following the node's address, no ssh while the node isn't RUNNING, archived tabs served from
their last read, and the strip's one-line summary."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "monitor"))
import grpo_runs  # noqa: E402


def fake_nebius(tmp_path, state="RUNNING", ip="1.2.3.4/32", rc=0) -> list[str]:
    body = {"status": {"state": state, "network_interfaces": [{"public_ip_address": {"address": ip}}]},
            "spec": {"preemptible": {"on_preemption": "STOP"}}}
    script = tmp_path / "nebius"
    script.write_text(f"#!/bin/sh\necho '{json.dumps(body)}'\nexit {rc}\n")
    script.chmod(0o755)
    return [str(script)]


def test_node_state_reads_state_address_and_preemptible(tmp_path):
    assert grpo_runs.node_state(fake_nebius(tmp_path), "i-1") == {"state": "RUNNING", "ip": "1.2.3.4",
                                                                  "preemptible": True}
    assert grpo_runs.node_state(fake_nebius(tmp_path, rc=1), "i-1")["state"] is None


def test_a_stopped_node_is_not_read_over_ssh(tmp_path, monkeypatch):
    calls = []
    real = grpo_runs.subprocess.run
    monkeypatch.setattr(grpo_runs.subprocess, "run",
                        lambda cmd, **kw: calls.append(cmd[0]) or real(cmd, **kw))
    r = grpo_runs.Run("Run 2", "r2", "u@auto", "http://x", tmp_path, 160, 50, "Node B", "i-2",
                      nebius=fake_nebius(tmp_path, state="STOPPED", ip=""))
    r.refresh()
    assert calls == [str(tmp_path / "nebius")] and r.error == "Node B is STOPPED" and r.host == "u@auto"
    b = r.brief()
    assert b["node"]["label"] == "Node B" and b["node"]["state"] == "STOPPED" and not b["started"]


def test_the_host_follows_the_nodes_address(tmp_path, monkeypatch):
    seen = []
    real = grpo_runs.subprocess.run

    def run(cmd, **kw):
        if cmd[0] == "ssh":
            seen.append(cmd[-2])
            raise RuntimeError("stop after the ssh target is known")
        return real(cmd, **kw)

    monkeypatch.setattr(grpo_runs.subprocess, "run", run)
    r = grpo_runs.Run("Run 1", "r1", "u@9.9.9.9", "http://x", tmp_path, 160, 50, "Node A", "i-1",
                      nebius=fake_nebius(tmp_path, ip="5.6.7.8/32"))
    try:
        r.refresh()
    except RuntimeError:
        pass
    assert seen == ["u@5.6.7.8"] and r.host == "u@5.6.7.8"


def test_archived_run_serves_its_last_read_and_hides_the_stale_host(tmp_path):
    mon = tmp_path / "monitor" / "old"
    mon.mkdir(parents=True)
    (mon / "grpo_block.json").write_text(json.dumps({"label": "x", "run": "old", "host": "u@stale", "steps": [
        {"step": 1, "trained": True, "rollout_logged": True, "done": 160, "passed": 80}], "updated": 1.0,
        "restarts": [1.0]}))
    r = grpo_runs.Run("Nov 16: Vanilla", "old", "u@stale", "http://x", tmp_path, 160, 50, archived=True)
    v = r.view()
    assert v["archived"] and v["label"] == "Nov 16: Vanilla" and v["steps"][0]["passed"] == 80
    assert v["host"] == "u@stale" and v["node"] is None                 # from the saved read, not re-resolved
    b = r.brief()
    assert b["steps_trained"] == 1 and b["started"]


def test_a_discarded_window_of_trials_is_left_out(tmp_path, monkeypatch):
    """Run 1, 11-17: step 9's trials from before the rerun (a serving overload) must not count with the rerun's."""
    trials = tmp_path / "trials" / "r1"
    trials.mkdir(parents=True)
    rows = [{"queued": t, "start": t, "end": t + 60, "reward": 1.0, "exit_status": "Submitted"} for t in (100, 200, 300)]
    (trials / "dispatch.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out = {"stdout": "##EXIT\n##STATUS\nnull\n"}

    class R:
        def __init__(self, stdout="", returncode=0):
            self.stdout, self.stderr, self.returncode = stdout, "", returncode

    monkeypatch.setattr(grpo_runs.subprocess, "run",
                        lambda cmd, **kw: R(out["stdout"]) if cmd[0] == "ssh" else R())
    r = grpo_runs.Run("Run 1", "r1", "u@h", "http://x", tmp_path, 160, 50, discard=[(150.0, 250.0)])
    r.refresh()
    assert r.block["steps"][0]["done"] == 2                           # the row queued at 200 is left out
    assert json.loads((tmp_path / "monitor" / "r1" / "steps.json").read_text())["discard"] == [[150.0, 250.0]]


def test_pass_rates_leave_infra_failures_out_of_the_denominator(tmp_path):
    mon = tmp_path / "monitor" / "r"
    mon.mkdir(parents=True)
    (mon / "grpo_block.json").write_text(json.dumps({"steps": [
        {"step": 1, "rollout_logged": True, "done": 160, "scored": 157, "passed": 108,
         "metrics": {"rollout/raw_reward": 0.675}},                     # Miles keeps the 3 infra failures as 0
        {"step": 2, "rollout_logged": False, "done": 40, "passed": 10, "metrics": {}},   # a read from before scored
        {"step": 3, "rollout_logged": False, "done": 0, "scored": 0, "passed": 0, "metrics": {}}]}))
    p = grpo_runs.Run("Run 1", "r", "u@h", "http://x", tmp_path, 160, 50).pass_rates()
    assert p["steps"] == [{"step": 1, "pass": 108 / 157, "open": False, "done": 160},
                          {"step": 2, "pass": 0.25, "open": True, "done": 40}] and p["planned_steps"] == 50


def write_trial(trials, name, task, start, reward=None, exc=None, msg=None, context_stop=False):
    import datetime
    f = trials / name
    (f / "agent").mkdir(parents=True)
    iso = lambda t: datetime.datetime.fromtimestamp(t, datetime.timezone.utc).isoformat().replace("+00:00", "Z")
    (f / "result.json").write_text(json.dumps({
        "task_name": f"terminal-bench/{task}", "started_at": iso(start), "finished_at": iso(start + 50),
        "verifier_result": None if reward is None else {"rewards": {"reward": reward}},
        "exception_info": exc and {"exception_type": exc, "exception_message": msg},
        "agent_execution": {"started_at": iso(start + 2), "finished_at": iso(start + 40)}}))
    (f / "trial.log").write_text("Context limit reached: agent stops\n" if context_stop else "")


def test_trial_folders_give_context_stops_and_tmux_deaths_which_leave_the_denominator(tmp_path, monkeypatch):
    """A context stop exits as Submitted and a dead tmux server as AgentError: only the trial folders tell them
    apart. The tmux death is the trainer's infra failure (grpo/infra_filter.py), so it isn't scored."""
    trials = tmp_path / "trials" / "r1"
    trials.mkdir(parents=True)
    rows = [{"task": "a", "queued": 90, "start": 100, "end": 160, "reward": 1.0, "exit_status": "Submitted"},
            {"task": "a", "queued": 90, "start": 101, "end": 170, "reward": 0.0, "exit_status": "Submitted"},
            {"task": "b", "queued": 90, "start": 102, "end": 170, "reward": 0.0, "exit_status": "AgentError"},
            {"task": "b", "queued": 90, "start": 103, "end": 170, "reward": 0.0, "exit_status": "AgentError"}]
    (trials / "dispatch.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    write_trial(trials, "a__1__x", "a", 100.5, reward=1.0)
    write_trial(trials, "a__2__y", "a", 101.5, reward=0.0, context_stop=True)
    write_trial(trials, "b__1__z", "b", 102.5, exc="RuntimeError",
                msg="b__env: failed to send non-blocking keys: ..., stdout='no server running on /tmp/tmux-0/default\\n'")
    write_trial(trials, "b__2__w", "b", 103.5, exc="RuntimeError", msg="something else")

    class R:
        def __init__(self, stdout="", returncode=0):
            self.stdout, self.stderr, self.returncode = stdout, "", returncode

    monkeypatch.setattr(grpo_runs.subprocess, "run",
                        lambda cmd, **kw: R("##EXIT\n##STATUS\nnull\n") if cmd[0] == "ssh" else R())
    r = grpo_runs.Run("Run 1", "r1", "u@h", "http://x", tmp_path, 160, 50)
    r.refresh()
    st = r.block["steps"][0]
    assert (st["done"], st["scored"], st["passed"], st["context"], st["errors"]) == (4, 3, 1, 1, 1)
    assert st["infra_causes"] == {"TmuxServerDied": 1}
    assert r.pass_rates()["steps"][0]["pass"] == 1 / 3


def test_a_collection_weights_every_task_equally_over_its_first_trials(tmp_path):
    """The collection tab's headline: each task's first N trials by start (a trial without a reward fails), then the
    mean of the per-task rates, so a task that ran longer doesn't count more."""
    trials = tmp_path / "trials" / "c"
    trials.mkdir(parents=True)
    rows = [{"task": "easy", "start": 1, "reward": 1.0}, {"task": "easy", "start": 2, "reward": None},
            {"task": "easy", "start": 3, "reward": 1.0}, {"task": "easy", "start": 4, "reward": 1.0},
            {"task": "hard", "start": 5, "reward": 0.0}, {"task": "hard", "start": 6, "reward": 1.0}]
    (trials / "dispatch.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n")
    r = grpo_runs.Run("Collection", "c", "u@h", "http://x", tmp_path, 160, 50)
    r.collection = 2500
    t = r.view()["task_rates"]
    assert t["n_each"] == 2 and t["mean"] == 0.5                  # easy 1/2 (no reward = failed), hard 1/2
    assert [x["task"] for x in t["tasks"]] == ["easy", "hard"] and t["tasks"][0]["passed"] == 1
    r.equal = 4
    assert r.task_rates()["tasks"][-1] == {"task": "easy", "n": 4, "passed": 3, "rate": 0.75}   # lowest rate first


def test_a_runs_planned_steps_override_the_saved_read(tmp_path):
    mon = tmp_path / "monitor" / "g2"
    mon.mkdir(parents=True)
    (mon / "grpo_block.json").write_text(json.dumps({"steps": [], "planned_steps": 50}))
    r = grpo_runs.Run("Gen 2", "g2", "u@h", "http://x", tmp_path, 160, 50)
    r.planned = 20
    v = r.view()
    assert v["planned_steps"] == 20 and "task_rates" not in v


def test_log_lines_of_a_discarded_step_are_left_out():
    """Gen 2, step 6 was trained, thrown away and rerun: its old 'rollout 5:' line must not close the rerun's step."""
    import calendar
    import time
    ts = lambda s: calendar.timegm(time.strptime(s, "%Y-%m-%d %H:%M:%S"))
    log = ("(A pid=1) [2026-11-20 02:12:14.985 x] log_utils.py:125 - rollout 4: {}\n"
           "(A pid=1) [2026-11-20 04:23:00.903 x] log_utils.py:125 - rollout 5: {}\n"
           "Running entrypoint for job raysubmit_x\n"
           "(A pid=1) [2026-11-20 05:01:00.000 x] log_utils.py:125 - rollout 5: {}\n")
    out = grpo_runs.drop_log_windows(log, [(ts("2026-11-20 02:15:30"), ts("2026-11-20 04:32:00"))])
    assert "04:23:00" not in out and "02:12:14" in out and "05:01:00" in out and "raysubmit_x" in out
    assert grpo_runs.rollout_ends(out) == [ts("2026-11-20 02:12:14"), ts("2026-11-20 05:01:00")]

"""Task containers on the GPU node (aux_reward_post_train_cost_roi.md, E2) and the 15-min agent-time cap for training
rollouts only (E3): dry runs of scripts/ec2_box.sh, links.sh and phase1.sh with the stubs of test_sandboxes.py.

The cap must never reach an evaluation: only the agent server's "train" mode sets HARBOR_AGENT_MAX_TIMEOUT_SEC, and
phase1.sh refuses the cap outside TRAIN_ROLLOUT=1 (FULL=1, the default Tmax-aligned evaluation)."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from test_sandboxes import HERE, box, calls, sh, stubs  # noqa: F401  (box is a fixture)

CAP_VAR = "HARBOR_AGENT_MAX_TIMEOUT_SEC"


def serve(root, env, *args):
    return subprocess.run(["bash", str(root / "scripts/ec2_box.sh"), "serve", *args], env=env, capture_output=True,
                          text=True)


def agent_cmd(tmp_path) -> str:
    return [c for c in calls(tmp_path, "tmux") if c.startswith("new")][0]


def reset(tmp_path):
    (tmp_path / "log").unlink()
    (tmp_path / "up").unlink()


def test_train_mode_caps_agent_time_and_keeps_the_tmax_settings(box, tmp_path):
    root, home, env = box
    r = serve(root, env, "tr", "train")
    assert r.returncode == 0, r.stdout + r.stderr
    new = agent_cmd(tmp_path)
    assert f"{CAP_VAR}=900" in new
    for kv in ["MAX_LEN=65536", "AGENT_MAX_OUTPUT_TOKENS=16384", "HARBOR_AGENT_MAX_ITERATIONS=64",
               "HARBOR_TERMINUS_2_COMMAND_TIMEOUT_SEC=120", "HARBOR_RESPONSE_LENGTH_POLICY=recover",
               "HARBOR_TERMINUS_2_STOP_AT_CONTEXT=1"]:
        assert kv in new
    reset(tmp_path)
    serve(root, {**env, "TRAIN_AGENT_CAP_SEC": "600"}, "tr", "train")
    assert f"{CAP_VAR}=600" in agent_cmd(tmp_path)


@pytest.mark.parametrize("mode", [[], ["phase1"], ["t3"]])
def test_evaluation_modes_never_get_the_cap_even_with_it_in_the_env(box, tmp_path, mode):
    root, home, env = box
    r = serve(root, {**env, "TRAIN_AGENT_CAP_SEC": "900", CAP_VAR: "900"}, "ev", *mode)
    assert r.returncode == 0, r.stdout + r.stderr
    assert CAP_VAR not in agent_cmd(tmp_path)


def test_serve_on_the_gpu_node_uses_its_data_root_and_port(box, tmp_path):
    root, home, env = box
    r = serve(root, {**env, "SANDBOX_DATA": "/data", "AGENT_PORT": "11001", "PHASE1_SLOTS": "45"}, "tr", "train")
    assert r.returncode == 0, r.stdout + r.stderr
    new = agent_cmd(tmp_path)
    assert "DATA=/data RUN=tr CONCURRENCY=45 AGENT_PORT=11001" in new
    assert "port 11001" in r.stdout


def test_agent_server_listens_on_the_given_port():
    text = (HERE / "scripts/agent_server.sh").read_text()
    assert '--port "${AGENT_PORT:-11000}"' in text


def test_links_with_local_sandboxes_has_no_boxes_tunnels_or_sync(tmp_path):
    env = stubs(tmp_path, {"curl": "exit 0"})
    env.update({"BOXES_FILE": str(tmp_path / "no_such_file"), "DATA": str(tmp_path / "data"), "RUN": "r1",
                "HOME": str(tmp_path), "LOCAL_SANDBOXES": "1", "SLOTS": "45",
                "MINUTES": str(HERE / "grpo/task_minutes_split1114.json")})
    r = sh("scripts/links.sh", "start", env=env)
    assert r.returncode == 0, r.stderr
    tm = calls(tmp_path, "tmux")
    assert not any("aees_tunnel" in c or "aees_sync" in c for c in tm)
    disp = next(c for c in tm if "-n dispatch" in c)
    assert "--backends 127.0.0.1:11001 --slots 45" in disp and "task_minutes_split1114.json" in disp
    assert "--fixed-order" not in disp                      # training: adapt to this run's means, as GRPO does


def phase1_env(tmp_path, **extra):
    sudo = 'case "$1" in sed) ;; *) "$@" ;; esac'
    env = stubs(tmp_path, {"curl": "exit 0", "docker": 'case "$1" in ps) echo id ;; esac', "sudo": sudo,
                           "tmux": 'case "$1" in has-session) exit 1 ;; esac',
                           "sg": "", "nvidia-smi": "for i in 0 1 2 3 4 5 6 7; do echo GPU $i; done"})
    data = tmp_path / "data"
    env.update({"DATA": str(data), "RUN": "tr1", "HOME": str(tmp_path), **extra})
    return env, data


def test_phase1_training_rollout_on_local_sandboxes(tmp_path):
    env, data = phase1_env(tmp_path, TRAIN_ROLLOUT="1", LOCAL_SANDBOXES="1")
    (data / "monitor/tr1").mkdir(parents=True)
    (data / "monitor/tr1/probe.json").write_text("{}")      # skip the live thinking probe
    r = sh("scripts/phase1.sh", env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    tm = calls(tmp_path, "tmux")
    agent = next(c for c in tm if "agent_server.sh" in c)
    assert f"{CAP_VAR}=900" in agent and "CONCURRENCY=45" in agent and "AGENT_PORT=11001" in agent
    rollout = next(c for c in tm if "-s rollout" in c)
    assert "tb21_split1114_train.txt" in rollout and "task_minutes_split1114.json" in rollout
    assert "--temperature 0.7 --top-p 0.95" in rollout                       # the eval's sampling (2026-11-19)
    assert not any("box_check" in c for c in calls(tmp_path, "bash"))
    settings = json.loads((data / "monitor/tr1/settings.json").read_text())
    assert settings["agent_cap_sec"] == 900 and settings["agents_at_once"] == 45 and settings["local_sandboxes"] == 1
    assert (settings["temperature"], settings["top_p"]) == (0.7, 0.95)


@pytest.mark.parametrize("extra", [{"FULL": "1", "TRAIN_ROLLOUT": "1"}, {"TRAIN_AGENT_CAP_SEC": "900"},
                                   {"FULL": "1", "TRAIN_AGENT_CAP_SEC": "900"}])
def test_phase1_refuses_the_cap_in_evaluations(tmp_path, extra):
    env, _ = phase1_env(tmp_path, **extra)
    r = sh("scripts/phase1.sh", env=env)
    assert r.returncode == 2
    assert not calls(tmp_path, "tmux")                       # refused before anything started


def test_the_cap_is_set_only_by_the_train_mode():
    """No other script sets the cap; only ec2_box.sh (mode "train"), phase1.sh (TRAIN_ROLLOUT=1) and grpo_run_env.sh
    (the GRPO runs' services line, which starts ec2_box.sh in mode "train") pass it on."""
    setters, passers = [], []
    for p in [q for q in sorted((HERE / "scripts").glob("*")) if q.is_file()] + [HERE / "setup.sh"]:
        text = p.read_text()
        if f"{CAP_VAR}=" in text:
            setters.append(p.name)
        if "TRAIN_AGENT_CAP_SEC" in text:
            passers.append(p.name)
    assert setters == ["ec2_box.sh"]
    assert sorted(passers) == ["ec2_box.sh", "grpo_run_env.sh", "phase1.sh"]
    box_text = (HERE / "scripts/ec2_box.sh").read_text()
    assert f'[ "${{3:-}}" = train ] && t3="$t3 {CAP_VAR}=' in box_text


def test_task_minutes_cover_the_training_split_under_the_cap():
    tasks = [t.strip() for t in (HERE.parent / "harbor/state/tb21_split1114_train.txt").read_text().splitlines() if t.strip()]
    minutes = json.loads((HERE / "grpo/task_minutes_split1114.json").read_text())
    assert sorted(minutes) == sorted(tasks) and len(tasks) == 20
    assert all(0 < m <= 15 + 3 for m in minutes.values())   # 15-min agent cap + setup and verifier


def test_kickoff_skips_boxes_with_local_sandboxes(tmp_path):
    ssh = 'for a in "$@"; do last="$a"; done; case "$last" in *driver_version*) echo 580.173.02 ;; *nproc*) echo 128 ;; esac'
    env = stubs(tmp_path, {"ssh": ssh, "tar": ""})
    env.update({"STATE": str(tmp_path / "state"), "LOCAL_SANDBOXES": "1", "RUN_NAME": "tr1", "NO_TRACKER": "1"})
    r = sh("scripts/kickoff.sh", "1.2.3.4", "u", env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "boxes: none" in r.stdout
    assert not calls(tmp_path, "aws")                        # no EC2 boxes launched
    assert any("LOCAL_SANDBOXES=1" in c and "h200_setup.sh" in c for c in calls(tmp_path, "ssh"))


@pytest.mark.skipif(not os.environ.get("HARBOR_GIT"), reason="set HARBOR_GIT to a harbor clone")
def test_cap_patch_applies_after_the_other_patches_and_sets_max_timeout(tmp_path):
    from test_command_timeout import pinned_harbor_commit
    work = tmp_path / "harbor"
    subprocess.run(["git", "clone", "-q", "--no-checkout", os.environ["HARBOR_GIT"], str(work)], check=True)
    subprocess.run(["git", "-C", str(work), "checkout", "-q", "--detach", pinned_harbor_commit()], check=True)
    for name in ["harbor_parser.patch", "command_timeout.patch", "agent_time_cap.patch"]:   # setup.sh's order
        subprocess.run(["git", "-C", str(work), "apply", str(HERE / "grpo" / name)], check=True)
    runner = (work / "agent_server/trial_runner.py").read_text()
    assert f'max_timeout_sec=(\n                    float(os.getenv("{CAP_VAR}"))' in runner
    trial = (work / "src/harbor/trial/trial.py").read_text()
    assert "min(base_sec, max_sec or float(\"inf\"))" in trial  # Harbor's rule: min(task limit, cap)

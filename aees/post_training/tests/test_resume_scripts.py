"""The resume wiring in the shell scripts: the journal functions in configs/grpo.sh, run.sh's automatic resume, and
scripts/grpo_launch.sh against a stub tmux."""
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def grpo_args(**env) -> list[str]:
    out = subprocess.run(["bash", "-c", 'source configs/common.sh 2>/dev/null; source configs/grpo.sh; '
                          'printf "%s\\n" "${GRPO_ARGS[@]}"'], env={**os.environ, "SAVE_DIR": "/tmp/s", **env},
                         cwd=HERE, capture_output=True, text=True)
    return out.stdout.splitlines()


def test_journal_functions_are_the_default_and_can_be_turned_off():
    g = grpo_args()
    assert g[g.index("--custom-generate-function-path") + 1] == "grpo.journal_rollout.generate"
    assert g[g.index("--rollout-function-path") + 1] == "grpo.journal_rollout.RolloutFn"
    g = grpo_args(JOURNAL="0")
    assert g[g.index("--custom-generate-function-path") + 1] == "miles.rollout.generate_hub.agentic_tool_call.generate"
    assert g[g.index("--rollout-function-path") + 1] == "generate.RolloutFn"


def test_scripts_parse_and_run_sh_resumes_by_itself():
    for s in ("scripts/run.sh", "scripts/grpo_launch.sh"):
        assert subprocess.run(["bash", "-n", s], cwd=HERE).returncode == 0, s
    run = (HERE / "scripts/run.sh").read_text()
    assert '"${RESUME_FROM:-auto}" = auto' in run and "load-view" in run and "fingerprint" in run
    assert "aees-resume start_rollout=" in run
    for v in ("ACTOR_WORLD_SIZE", "JOURNAL", "RESUME_FROM"):
        assert f"-e {v}" in run


def launch(tmp_path, sessions=(), train_exit=None):
    """grpo_launch.sh with tmux/docker/sudo stubs; returns the tmux sessions it created."""
    stub = tmp_path / "bin"
    stub.mkdir(exist_ok=True)
    log = tmp_path / "tmux.log"
    (stub / "tmux").write_text(f"""#!/usr/bin/env bash
if [ "$1" = has-session ]; then case " {' '.join(sessions)} " in *" $3 "*) exit 0;; esac; exit 1; fi
if [ "$1" = new ]; then echo "$4" >> {log}; fi
""")
    (stub / "sudo").write_text("#!/usr/bin/env bash\nexit 0\n")
    (stub / "sleep").write_text("#!/usr/bin/env bash\nexit 0\n")
    for f in ("tmux", "sudo", "sleep"):
        (stub / f).chmod(0o755)
    data = tmp_path / "data"
    (data / "ckpt" / "r1").mkdir(parents=True, exist_ok=True)
    (data / "ckpt" / "r1.env").write_text("NUM_ROLLOUT=50\nSERVICES='bash scripts/services.sh'\n")
    if train_exit is not None:
        (data / "ckpt" / "r1" / "train.exit").write_text(f"{train_exit}\n")
    r = subprocess.run(["bash", "scripts/grpo_launch.sh"], cwd=HERE, capture_output=True, text=True,
                       env={**os.environ, "PATH": f"{stub}:{os.environ['PATH']}", "DATA": str(data), "RUN": "r1"})
    assert r.returncode == 0, r.stderr
    return log.read_text().split() if log.exists() else [], r.stdout


def test_launch_starts_services_sync_train_and_a_gated_finish(tmp_path):
    made, out = launch(tmp_path)
    assert made == ["guard", "services", "ckptsync", "train", "finish"]   # guard: scripts/node_guard.py
    assert "resumes from the newest sealed checkpoint" in out


def test_launch_does_nothing_while_train_runs(tmp_path):
    made, out = launch(tmp_path, sessions=("train",))
    assert made == ["guard"] and "already running" in out              # the guard is kept up even then


def test_launch_after_a_finished_train_only_starts_finish(tmp_path):
    made, _ = launch(tmp_path, train_exit=0)
    assert made == ["guard", "finish"]


def test_launch_after_a_crash_restarts_train_but_keeps_running_helpers(tmp_path):
    made, _ = launch(tmp_path, sessions=("services", "ckptsync"), train_exit=1)
    assert made == ["guard", "train", "finish"]

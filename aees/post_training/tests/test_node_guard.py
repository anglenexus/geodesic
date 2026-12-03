"""scripts/node_guard.py on the laptop: which processes and Ray jobs it acts on (the 2026-11-18 intrusion's signatures)
and which it must leave alone (our engines, trainers, shells and the training job), and its start in grpo_launch.sh."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import node_guard as g  # noqa: E402


def test_intrusion_processes_are_recognized():
    assert "disguised" in g.suspicious("sglang::schedul", "sglang::scheduler", "/tmp/.a (deleted)", "", set())
    assert "deleted directory" in g.suspicious("python3", "python3 -", "/tmp/.a (deleted)", "/dev/null", set())
    assert "reverse shell" in g.suspicious("sh", "/bin/sh -i", "/root", "socket:[123]", set())
    assert "blocked address" in g.suspicious("python3", "python3 -c x", "/root", "pipe:[1]", {"121.160.102.68"})


def test_task_container_shells_with_deleted_dirs_are_left_alone_but_attacker_signs_are_not():
    # 2026-11-18 02:07 PT: a cobol-modernization agent deleted its own working directory under /tmp
    assert g.suspicious("bash", "/bin/bash", "/tmp/cobol_baseline (deleted)", "/dev/null", set(), task_container=True) is None
    assert g.suspicious("sh", "/bin/sh -i", "/tmp", "socket:[9]", set(), task_container=True) is None
    assert g.suspicious("sglang::schedul", "sglang::scheduler", "/", "", set(), task_container=True)
    assert g.suspicious("python3", "python3 -c x", "/", "", {"121.160.102.68"}, task_container=True)


def test_container_of_a_process_from_its_cgroup(tmp_path):
    cid = "a" * 64
    (tmp_path / "cgroup").write_text(f"0::/system.slice/docker-{cid}.scope\n")
    assert g.container_id(tmp_path) == cid
    (tmp_path / "cgroup").write_text("0::/user.slice/user-1000.slice/session-3.scope\n")
    assert g.container_id(tmp_path) is None


def test_our_processes_are_left_alone():
    ours = [("sglang::schedul", "sglang::scheduler_TP0", "/root", "/dev/null", set()),
            ("sglang::schedul", "sglang::scheduler_TP1", "/root", "/dev/null", set()),
            ("ray::MegatronTr", "ray::MegatronTrainRayActor.train", "/root/miles", "/dev/null", {"10.0.0.54"}),
            ("bash", "bash /root/post_training/scripts/run.sh grpo inside", "/root", "/dev/pts/0", set()),
            ("sh", "/bin/sh -i", "/home/u", "/dev/pts/1", set()),             # an interactive shell on a terminal
            ("python3", "python3 build.py", "/tmp/build", "/dev/null", set()),    # /tmp, but not deleted
            ("aws", "aws s3 sync /data/ckpt s3://bucket", "/home/u", "/dev/null", {"52.219.1.1"})]
    for args in ours:
        assert g.suspicious(*args) is None, args


LISTING = ("[JobDetails(type=<JobType.SUBMISSION: 'SUBMISSION'>, job_id='02000000', submission_id='raysubmit_OURS', "
           "driver_info=None, status=<JobStatus.RUNNING: 'RUNNING'>, entrypoint='python3 /root/miles/train.py --spec x "
           "--lr 1e-5', message='Job is currently running.', error_type=None), "
           "JobDetails(type=<JobType.SUBMISSION: 'SUBMISSION'>, job_id='03000000', submission_id='raysubmit_EVIL', "
           "driver_info=None, status=<JobStatus.RUNNING: 'RUNNING'>, entrypoint='python3 -c \\'print(1)\\'', "
           "message='Job is currently running.', error_type=None), "
           "JobDetails(type=<JobType.SUBMISSION: 'SUBMISSION'>, job_id='04000000', submission_id='raysubmit_DONE', "
           "driver_info=None, status=<JobStatus.SUCCEEDED: 'SUCCEEDED'>, entrypoint='python3 -c \\'print(2)\\'', "
           "message='Job finished successfully.', error_type=None)]")


def test_only_running_foreign_jobs_are_stopped_never_the_training():
    assert [sid for sid, _ in g.foreign_jobs(LISTING)] == ["raysubmit_EVIL"]
    assert g.foreign_jobs(LISTING.replace("EVIL", "X").replace("python3 -c \\'print(1)\\'", "python3 /root/miles/train.py")) == []


def test_launch_starts_the_guard_after_the_firewall_and_before_training():
    launch = (ROOT / "scripts" / "grpo_launch.sh").read_text()
    guard = launch.index("scripts/node_guard.py")
    assert launch.index('bash "$HERE/scripts/node_firewall.sh"') < guard < launch.index("tmux new -d -s train")
    assert "up guard ||" in launch and "sudo python3" in launch


def test_scripts_parse():
    for s in ("node_evidence.sh", "grpo_launch.sh"):
        assert subprocess.run(["bash", "-n", str(ROOT / "scripts" / s)]).returncode == 0

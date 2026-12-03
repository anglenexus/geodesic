#!/usr/bin/env python3
"""On a GPU node, as root, every --every seconds: keep scripts/node_firewall.sh's rules in place, stop Ray jobs that
aren't our training, and kill processes with the intrusion's signatures (2026-11-18: reverse shells submitted through
Ray's unauthenticated job API, then a GPU workload disguised as an SGLang scheduler). Evidence is saved before every
stop or kill (scripts/node_evidence.sh). One JSON line per action in /data/monitor/node_guard.log.

    sudo python3 scripts/node_guard.py            # started by scripts/grpo_launch.sh in tmux session 'guard'

What it kills, and nothing else:
  - a process named exactly 'sglang::scheduler' (our engines are 'sglang::scheduler_TP<k>')
  - a process with a TCP connection to a blocked address
  and, only on the host or in the Miles container (never in a task container, where agents make and delete their own
  directories and shells; 2026-11-18 02:07 PT this rule killed a cobol-modernization agent's shell):
  - a process whose working directory is a deleted directory under /tmp
  - an interactive shell ('sh -i', 'bash -i') whose stdin is a network socket: a reverse shell
What it stops: a Ray job whose entrypoint isn't our training (miles/train.py), while PENDING or RUNNING.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent                 # aees/post_training
BLOCKED = {"121.160.102.68"}
OUR_JOB = "miles/train.py"
LOG = Path("/data/monitor/node_guard.log")


def log(action: str, **kw) -> None:
    line = json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "action": action, **kw})
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def suspicious(name: str, cmdline: str, cwd: str, stdin: str, remotes: set[str], task_container: bool = False) -> str | None:
    """Why a process matches an intrusion signature, or None. task_container: the process runs in a trial's container."""
    if name == "sglang::scheduler" or cmdline.strip() == "sglang::scheduler":
        return "disguised as an SGLang scheduler without a TP suffix"
    hit = remotes & BLOCKED
    if hit:
        return f"connected to blocked address {sorted(hit)[0]}"
    if task_container:
        return None
    if cwd.startswith("/tmp/") and cwd.endswith("(deleted)"):
        return f"runs from a deleted directory {cwd}"
    if re.fullmatch(r"(/usr)?(/bin/)?(ba)?sh -i\s*", cmdline.strip()) and stdin.startswith("socket:"):
        return "interactive shell reading from a network socket (reverse shell)"
    return None


def container_id(pid_dir: Path) -> str | None:
    """The Docker container a process runs in (from its cgroup), or None on the host."""
    try:
        m = re.search(r"docker-([0-9a-f]{64})\.scope|/docker/([0-9a-f]{64})", (pid_dir / "cgroup").read_text())
    except OSError:
        return None
    return (m.group(1) or m.group(2)) if m else None


def foreign_jobs(listing: str) -> list[tuple[str, str]]:
    """(submission id, entrypoint) of PENDING/RUNNING Ray jobs that aren't our training, from `ray job list`."""
    out = []
    for m in re.finditer(r"submission_id='(raysubmit_\w+)'.*?status=<JobStatus\.(\w+).*?entrypoint='(.*?)', ",
                         listing, re.S):
        sid, status, entry = m.groups()
        if status in ("PENDING", "RUNNING") and OUR_JOB not in entry:
            out.append((sid, entry[:200]))
    return out


def sockets_by_pid() -> dict[int, set[str]]:
    r = subprocess.run(["ss", "-tnpH"], capture_output=True, text=True)
    out: dict[int, set[str]] = {}
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        remote = parts[4].rsplit(":", 1)[0].strip("[]")
        for pid in re.findall(r"pid=(\d+)", line):
            out.setdefault(int(pid), set()).add(remote)
    return out


def scan(miles_id: str | None = None) -> list[tuple[int, str, str]]:
    socks, hits = sockets_by_pid(), []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            name = (d / "comm").read_text().strip()
            cmdline = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="ignore")
            cwd = os.readlink(d / "cwd")
            stdin = os.readlink(d / "fd" / "0") if (d / "fd" / "0").exists() else ""
        except OSError:
            continue
        cid = container_id(d)
        why = suspicious(name, cmdline, cwd, stdin, socks.get(int(d.name), set()),
                         task_container=cid is not None and cid != miles_id)
        if why:
            hits.append((int(d.name), cmdline.strip()[:160], why))
    return hits


def miles_container() -> str | None:
    r = subprocess.run(["docker", "ps", "--format", "{{.Names}} {{.Image}}"], capture_output=True, text=True)
    return next((l.split()[0] for l in r.stdout.splitlines() if "miles" in l), None)


def evidence(reason: str) -> None:
    d = f"/data/incident_1118/guard_{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}"
    subprocess.run(["bash", str(HERE / "scripts" / "node_evidence.sh"), d], capture_output=True, timeout=300)
    log("evidence", dir=d, reason=reason)


def tick(firewall: bool) -> None:
    if firewall and subprocess.run(["iptables", "-C", "INPUT", "-j", "AEES_IN"], capture_output=True).returncode:
        r = subprocess.run(["bash", str(HERE / "scripts" / "node_firewall.sh")], capture_output=True, text=True)
        log("firewall_reapplied", ok=r.returncode == 0, err=r.stderr[-300:])
    c = miles_container()
    jobs = []
    if c:
        r = subprocess.run(["docker", "exec", c, "bash", "-c", "ray job list --address http://127.0.0.1:8265 2>/dev/null"],
                           capture_output=True, text=True, timeout=120)
        jobs = foreign_jobs(r.stdout)
    miles_id = None
    if c:
        r = subprocess.run(["docker", "inspect", "-f", "{{.Id}}", c], capture_output=True, text=True)
        miles_id = r.stdout.strip() or None
    procs = scan(miles_id)
    if not jobs and not procs:
        return
    evidence(f"{len(jobs)} foreign Ray job(s), {len(procs)} suspicious process(es)")
    for sid, entry in jobs:
        r = subprocess.run(["docker", "exec", c, "bash", "-c", f"ray job stop {sid} --address http://127.0.0.1:8265 --no-wait"],
                           capture_output=True, text=True, timeout=120)
        log("ray_job_stopped", job=sid, entrypoint=entry, ok=r.returncode == 0)
    for pid, cmd, why in procs:
        try:
            os.kill(pid, signal.SIGKILL)
            log("process_killed", pid=pid, cmd=cmd, why=why)
        except OSError as e:
            log("process_kill_failed", pid=pid, cmd=cmd, why=why, err=repr(e))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--every", type=float, default=60)
    p.add_argument("--no-firewall", action="store_true", help="don't check or reapply the firewall")
    a = p.parse_args()
    log("started", every=a.every)
    while True:
        try:
            tick(not a.no_firewall)
        except Exception as e:                                # keep guarding
            log("error", err=repr(e)[:300])
        time.sleep(a.every)


if __name__ == "__main__":
    main()

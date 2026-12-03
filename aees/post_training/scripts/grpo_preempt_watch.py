#!/usr/bin/env python3
"""From the laptop, for a GRPO run on a preemptible node: bring the run back after a preemption or a crash, tear the
node down once the run is done and backed up, and tell the user each time (aux_reward_post_train_cost_roi.md, E4).
Adapted from aees/reward/scripts/preempt_watch.py (the Q-function run's watcher).

Every POLL seconds, from the node's state (Nebius), the run's final status (S3 <run>/monitor/backup_status, written by
finish.sh), the node's tmux sessions and $SAVE_DIR/train.exit:
  final BACKUP_OK                                  delete the node, check it is gone, exit 0 (--keep-node: stop it
                                                   instead, keeping its disk for the next stage; aees/reward GENERATIONS.md)
  final anything else                              notify, delete nothing, exit 1 (for the user to review)
  STOPPED / STOPPING (preempted: Nebius stops)    start it again (each poll while there is no capacity)
  RUNNING, train or finish running                 fine
  RUNNING, neither running, booted < 20 min ago    relaunch: scripts/grpo_launch.sh resumes from the newest sealed
                                                   checkpoint and reuses the interrupted step's finished trials
  RUNNING, neither running, train exited non-0     a crash: relaunch, at most --max-crash-relaunches times in a row
  RUNNING, neither running, train exited 0         finish did not start or died: relaunch (it starts finish)
  gone (deleted)                                   --recreate-cmd (a new node, set up), restore the newest S3_COMPLETE
                                                   checkpoint (ckpt_sync.py --restore), launch
  CREATING / STARTING / API error                  wait
Any action that keeps failing (--max-failures polls in a row) gives up: notify, exit 1. Events go to
state/preempt_events.jsonl for the dashboard tab.

    nohup python3 scripts/grpo_preempt_watch.py --run <run> > state/grpo_preempt_watch_<run>.log 2>&1 &
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent                       # aees/post_training
NEBIUS = os.environ.get("NEBIUS", "nebius" if subprocess.run(["which", "nebius"], capture_output=True).returncode == 0
                        else str(Path.home() / ".nebius/bin/nebius"))
REBOOT_WINDOW_SEC = 20 * 60


def decide(state: str | None, final: list[str] | None, alive: bool | None, uptime: float | None,
           train_exit: int | None) -> str:
    """The action for one poll (see the module doc). state: Nebius instance state, "GONE" if deleted, None if the
    API failed; final: backup_status lines or None; alive: train or finish running (None: no ssh); train_exit: the
    last train's exit code, None if it has none (killed with the node, or never ran)."""
    if final:
        return "teardown" if final[0] == "BACKUP_OK" else "review"
    if state in ("STOPPED", "STOPPING"):
        return "start"
    if state == "GONE":
        return "recreate"
    if state == "RUNNING":
        if alive is None:
            return "wait"
        if alive:
            return "ok"
        if uptime is not None and uptime < REBOOT_WINDOW_SEC:
            return "relaunch"
        if train_exit == 0:
            return "relaunch"                                        # grpo_launch.sh only (re)starts finish
        return "crashed"
    return "wait"


class Node:
    """The real commands: Nebius CLI, ssh, S3. Tests replace this class."""

    def __init__(self, args, root: Path = HERE):
        self.args, self.root, self.state_dir = args, root, root / "state"

    def env(self) -> dict:
        return dict(l.split("=", 1) for l in (self.state_dir / self.args.node_env).read_text().split() if "=" in l)

    def run(self, cmd, timeout=600, **kw) -> subprocess.CompletedProcess:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)

    def nebius(self, *a, timeout=600):
        return self.run([NEBIUS, "--profile", self.args.profile, *a], timeout=timeout)

    def ssh(self, command: str, timeout=600) -> subprocess.CompletedProcess:
        e = self.env()
        return self.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "StrictHostKeyChecking=accept-new",
                         "-x", f"{e['NODE_USER']}@{e['NODE_IP']}", command], timeout=timeout)

    def state(self) -> str | None:
        if not (self.state_dir / self.args.node_env).exists():
            return "GONE"
        r = self.nebius("compute", "instance", "get", "--id", self.env()["NEBIUS_INSTANCE_ID"], "--format", "json",
                        timeout=120)
        if r.returncode != 0:
            return "GONE" if "notfound" in (r.stderr + r.stdout).lower().replace(" ", "") else None
        item = json.loads(r.stdout)
        ip = (item.get("status", {}).get("network_interfaces") or [{}])[0].get("public_ip_address", {}).get("address")
        if ip and ip.split("/")[0] != self.env().get("NODE_IP"):              # a restart can change the address
            e = {**self.env(), "NODE_IP": ip.split("/")[0]}
            (self.state_dir / self.args.node_env).write_text("".join(f"{k}={v}\n" for k, v in e.items()))
        return item.get("status", {}).get("state")

    def final(self) -> list[str] | None:
        r = self.run(["aws", "s3", "cp", f"{self.args.dest}/{self.args.run}/monitor/backup_status", "-"], timeout=120)
        lines = r.stdout.strip().splitlines() if r.returncode == 0 else []
        return lines if lines and not lines[0].startswith("running") else None

    def probe(self) -> tuple[bool | None, float | None, int | None]:
        save = f"{self.args.data}/ckpt/{self.args.run}"
        r = self.ssh(f"cat /proc/uptime; tmux has-session -t train 2>/dev/null && echo TRAIN; "
                     f"tmux has-session -t finish 2>/dev/null && echo FINISH; echo EXIT=$(cat {save}/train.exit 2>/dev/null)",
                     timeout=60)
        if r.returncode != 0 or not r.stdout.strip():
            return None, None, None
        words = r.stdout.split()
        code = next((w[5:] for w in words if w.startswith("EXIT=")), "")
        return ("TRAIN" in words or "FINISH" in words), float(words[0]), (int(code) if code.lstrip("-").isdigit() else None)

    def launch(self):
        r = self.ssh(f"cd {self.args.repo} && DATA={shlex.quote(self.args.data)} RUN={shlex.quote(self.args.run)} "
                     "bash scripts/grpo_launch.sh", timeout=600)
        return r.returncode == 0, (r.stdout + r.stderr).strip()[-300:]

    def start(self):
        r = self.nebius("compute", "instance", "start", "--id", self.env()["NEBIUS_INSTANCE_ID"], timeout=900)
        return r.returncode == 0, (r.stdout + r.stderr).strip()[-300:]

    def recreate(self):
        """A new node (--recreate-cmd: create, set up, write state/<node-env>), the run's settings and the newest
        S3_COMPLETE checkpoint onto it, then launch."""
        if not self.args.recreate_cmd:
            return False, "no --recreate-cmd: a replacement node needs the run's node setup"
        old = self.state_dir / self.args.node_env
        if old.exists():
            old.rename(self.state_dir / f"{self.args.node_env}.gone-{time.strftime('%m%d_%H%M%S')}")
        a, save = self.args, f"{self.args.data}/ckpt/{self.args.run}"
        steps = [
            ("create and set up", lambda: self.run(["bash", "-c", a.recreate_cmd], cwd=self.root, timeout=7200)),
            ("run settings", lambda: self.ssh(f"mkdir -p {save} && aws s3 cp {a.dest}/{a.run}/{a.run}.env "
                                              f"{a.data}/ckpt/{a.run}.env --only-show-errors", timeout=300)),
            ("restore from S3", lambda: self.ssh(f"cd {a.repo} && python3 scripts/ckpt_sync.py --restore --save-dir {save} "
                                                 f"--dest {a.dest} --run {a.run}", timeout=3600)),
        ]
        for name, step in steps:
            r = step()
            if r.returncode != 0:
                return False, f"{name} failed: {(r.stdout + r.stderr).strip()[-300:]}"
        return self.launch()

    def stop(self):
        r = self.nebius("compute", "instance", "stop", "--id", self.env()["NEBIUS_INSTANCE_ID"], timeout=900)
        return r.returncode == 0, (r.stdout + r.stderr).strip()[-300:]

    def delete(self):
        e = self.env()
        self.nebius("compute", "instance", "delete", "--id", e["NEBIUS_INSTANCE_ID"], timeout=900)
        left = self.nebius("compute", "instance", "list", "--parent-id", e["NEBIUS_PROJECT"], "--format", "json", timeout=120)
        gone = e["NEBIUS_INSTANCE_ID"] not in left.stdout
        if gone:
            (self.state_dir / self.args.node_env).rename(
                self.state_dir / f"{self.args.node_env}.deleted-{time.strftime('%m%d_%H%M')}")
        return gone

    def record(self, kind: str, message: str, state: str | None):
        """One event for the dashboard's preemption panel (state/preempt_events.jsonl)."""
        with open(self.state_dir / "preempt_events.jsonl", "a") as f:
            f.write(json.dumps({"time": time.time(), "run": self.args.run, "kind": kind, "state": state,
                                "message": message}) + "\n")


def notify(message: str):
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)
    subprocess.run(["osascript", "-e", f'display notification {json.dumps(message)} with title "AEES GRPO watch"'],
                   capture_output=True)


def tick(node, memo: dict) -> str | None:
    """One poll: decide, act, report. Returns "done" / "review" to stop the loop, else None."""
    a = node.args
    state = node.state()
    final = node.final()
    alive, uptime, train_exit = node.probe() if state == "RUNNING" else (None, None, None)
    action = decide(state, final, alive, uptime, train_exit)
    if action != memo.get("last"):
        print(f"{time.strftime('%H:%M:%S')} state={state} alive={alive} uptime={uptime} exit={train_exit} -> {action}",
              flush=True)
    memo["last"] = action

    def say(kind, message):
        notify(message)
        node.record(kind, message, state)

    def failed(kind, out) -> str | None:
        memo["failures"] = memo.get("failures", 0) + 1
        node.record(kind, f"{kind} ({memo['failures']}/{a.max_failures}): {out[-150:]}", state)
        if memo["failures"] >= a.max_failures:
            say("gave_up", f"{a.run}: {kind} {memo['failures']} times in a row; giving up, node kept for review")
            return "review"
        return None

    if action == "teardown" and a.keep_node:
        ok, out = node.stop()
        if ok:
            say("done", f"run {a.run} done and backed up; node stopped (kept)")
            return "done"
        return failed("stop_failed", out)
    if action == "teardown":
        if node.delete():
            say("done", f"run {a.run} done and backed up; node deleted")
            return "done"
        return failed("delete_failed", "node delete did not go through")
    if action == "review":
        say("review", f"run {a.run} finished without a complete backup: {' | '.join(final)[:150]}; node kept")
        return "review"
    if action == "start":
        if memo.get("notified") != "preempted":
            say("preempted", f"{a.run}: node preempted ({state}); starting it again")
            memo["notified"] = "preempted"
        ok, out = node.start()
        return None if ok else failed("start_failed", out)
    if action == "relaunch":
        ok, out = node.launch()
        if ok:
            say("relaunched", f"{a.run} relaunched: resumes from its newest sealed checkpoint")
            memo["failures"], memo["notified"] = 0, None
            return None
        return failed("relaunch_failed", out)
    if action == "crashed":
        memo["crashes"] = memo.get("crashes", 0) + 1
        if memo["crashes"] > a.max_crash_relaunches:
            say("crashed", f"{a.run}: train exited {train_exit} again ({memo['crashes']} crashes); not relaunched, "
                           "node kept for review")
            return "review"
        ok, out = node.launch()
        say("crash_relaunched" if ok else "relaunch_failed",
            f"{a.run}: train exited {train_exit}; relaunched ({memo['crashes']}/{a.max_crash_relaunches})"
            if ok else f"{a.run}: relaunch after a crash failed: {out}")
        return None if ok else failed("relaunch_failed", out)
    if action == "recreate":
        say("recreating", f"{a.run}: node gone; creating a new one and resuming from S3")
        ok, out = node.recreate()
        say("recreated" if ok else "recreate_failed", f"{a.run} relaunched on a new node" if ok else f"recreate failed: {out}")
        return None if ok else failed("recreate_failed", out)
    if action == "ok":
        memo["notified"], memo["failures"] = None, 0
        if uptime is not None and uptime > 3600:
            memo["crashes"] = 0                                     # an hour of running clears the crash count
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--node-env", default="nebius.env", help="file in state/ with NEBIUS_INSTANCE_ID, NODE_IP, ...")
    ap.add_argument("--profile", default="aees")
    ap.add_argument("--dest", default="s3://aees-grpo-backups-611728564241")
    ap.add_argument("--data", default="/data")
    ap.add_argument("--repo", default="geodesic/aees/post_training", help="post_training on the node (from $HOME)")
    ap.add_argument("--recreate-cmd", default="", help="laptop command that creates and sets up a replacement node")
    ap.add_argument("--max-failures", type=int, default=30, help="polls in a row an action may fail before giving up")
    ap.add_argument("--max-crash-relaunches", type=int, default=2)
    ap.add_argument("--poll", type=float, default=60)
    ap.add_argument("--max-polls", type=int, default=0)
    ap.add_argument("--keep-node", action="store_true", help="when done and backed up: stop the node, never delete it")
    args = ap.parse_args(argv)
    node, memo, polls = Node(args), {}, 0
    while True:
        try:
            result = tick(node, memo)
        except Exception as e:                                     # one bad poll must not end the watch
            print(f"{time.strftime('%H:%M:%S')} poll failed: {e!r}", flush=True)
            result = None
        if result:
            return 0 if result == "done" else 1
        polls += 1
        if args.max_polls and polls >= args.max_polls:
            return 0
        time.sleep(args.poll)


if __name__ == "__main__":
    sys.exit(main())

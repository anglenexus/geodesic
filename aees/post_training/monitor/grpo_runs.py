"""Live tracker for one-node GRPO runs, one tab per run (vanilla, Q-function start, later the auxiliary reward),
each step linked to its rollout's page on monitor/phase1.py. Runs on the laptop; the nodes are only read.
Standard library only.

    python3 monitor/grpo_runs.py --data ~/data/grpo_view --port 8791 \\
        --tab 'Vanilla GRPO|grpo_vanilla_1116|user@nodeA|http://127.0.0.1:8792' \\
        --tab 'Q-function (SFT) + GRPO|grpo_qinit_1116|user@node3|http://127.0.0.1:8793'
    # one rollout tracker per run, reading what this script syncs (see monitor/phase1.py):
    python3 monitor/phase1.py --run grpo_vanilla_1116 --data ~/data/grpo_view --ssh user@nodeA --sample-sec 60 --port 8792

A tab is 'label|run|user@host|rollout tracker URL'; add one more --tab for another run (earlier tabs stay). Every
--poll seconds, per tab, read-only:
    ssh: Miles' per-step lines of /data/ckpt/<run>/train.log (the same lines monitor/compare.py parses), train.exit
         and the last error lines once it exists, and the dispatcher's 127.0.0.1:11000/status
    rsync (nice'd): /data/trials/<run>/dispatch.jsonl and each trial folder's result.json, config.json, trial.log and
         agent/trajectory.json -> <data>/trials/<run>/ (what phase1.py reads)
and writes <data>/monitor/<run>/steps.json (the unix times of the 'rollout K:' lines: step boundaries for phase1.py's
?step=K) and <data>/monitor/<run>/grpo_block.json (the tab's last good read, served when the node is gone).
A step's trials are the dispatcher rows queued after rollout K-1's line and up to rollout K's.
Serves monitor/grpo_runs.html, /tabs.json and /data.json?tab=<run> on 127.0.0.1.
"""
from __future__ import annotations

import argparse
import calendar
import json
import re
import statistics
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from compare import parse, restarts, rollout_ends

HERE = Path(__file__).resolve().parent
STEP_END = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[^\]\n]*\] log_utils\.py:\d+ - step (\d+): \{'train/")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-x"]
RSYNC_FILTER = ["--prune-empty-dirs", "--exclude=verifier/", "--exclude=artifacts/", "--include=*/",
                "--include=dispatch.jsonl", "--include=*/result.json", "--include=*/config.json",
                "--include=*/trial.log", "--include=*/agent/trajectory.json", "--exclude=*"]


def step_times(text: str) -> dict[int, float]:
    """step (1-based) -> unix time of Miles' 'step K:' train line (the update finished)."""
    return {int(k) + 1: calendar.timegm(time.strptime(t, "%Y-%m-%d %H:%M:%S")) for t, k in STEP_END.findall(text)}


def clean(text: str) -> str | None:
    """Error lines without terminal colours, Ray's actor prefixes and repeats."""
    out = []
    for line in re.sub(r"\x1b\[[0-9;]*m", "", text).splitlines():
        line = re.sub(r"^\([^)]*\)\s*", "", line).split(" [repeated ")[0].strip()
        if line and line not in out:
            out.append(line)
    return "\n".join(out) or None


def quant(xs: list[float], q: float) -> float | None:
    xs = sorted(xs)
    if not xs:
        return None
    i = q * (len(xs) - 1)
    lo = int(i)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (i - lo)


def trial_stats(rows: list[dict]) -> dict:
    """Counts and agent minutes over one step's dispatcher rows (each row is a finished trial)."""
    ex = lambda r: str(r.get("exit_status") or "")
    mins = [(r["end"] - r["start"]) / 60 for r in rows if r.get("end") and r.get("start")]
    q = [r["queued"] for r in rows if r.get("queued")]
    e = [r["end"] for r in rows if r.get("end")]
    return {"done": len(rows), "passed": sum((r.get("reward") or 0) > 0 for r in rows),
            "timeouts": sum(ex(r) == "TimeLimitExceeded" for r in rows),
            "context": sum(ex(r) == "SequenceLengthLimitExceeded" for r in rows),
            "errors": sum(ex(r).startswith("Error") or ex(r) == "Flushed" for r in rows),
            "agent_min_median": quant(mins, 0.5), "agent_min_p90": quant(mins, 0.9),
            "agent_min_max": max(mins) if mins else None,
            "first_queued": min(q) if q else None, "last_end": max(e) if e else None}


def summarize(miles: dict[int, dict], ends: list[float], trained: dict[int, float], rows: list[dict],
              status: dict | None, per_step: int, now: float) -> dict:
    """Per-step table (Miles' metrics + the dispatcher's trial rows) and the open step's live progress."""
    edges = [float("-inf"), *ends, float("inf")]
    steps = []
    for k in range(1, len(edges)):
        rs = [r for r in rows if edges[k - 1] < (r.get("queued") or 0) <= edges[k]]
        if k > len(ends) and not rs and k > max(miles, default=0) + 1:
            continue
        m = miles.get(k, {})
        st = {"step": k, "rollout_logged": k <= len(ends), "trained": k in trained,
              "rollout_end": ends[k - 1] if k <= len(ends) else None, "train_end": trained.get(k),
              **trial_stats(rs), "metrics": m}
        st["rollout_wall"] = (st["rollout_end"] or st["last_end"] or now) - st["first_queued"] \
            if st["first_queued"] else None
        steps.append(st)
    live = None
    if status:
        boxes = status.get("boxes") or {}
        live = {"running": sum(b.get("running", 0) for b in boxes.values()),
                "free": sum(b.get("free", 0) for b in boxes.values()),
                "waiting": status.get("waiting", 0), "done_total": status.get("done")}
    open_step = steps[-1] if steps and not steps[-1]["rollout_logged"] else None
    return {"per_step": per_step, "live": live, "steps": steps,
            "open": None if open_step is None else {"step": open_step["step"], "done": open_step["done"],
                                                   "passed": open_step["passed"],
                                                   "timeouts": open_step["timeouts"]}}


class Run:
    def __init__(self, label: str, run: str, host: str, rollout_url: str, data: Path, per_step: int, planned: int):
        self.label, self.run, self.host, self.rollout_url = label, run, host, rollout_url.rstrip("/")
        self.per_step, self.planned = per_step, planned
        self.trials, self.mon = data / "trials" / run, data / "monitor" / run
        self.saved = self.mon / "grpo_block.json"
        self.block = json.loads(self.saved.read_text()) if self.saved.exists() else None
        self.error, self.checked = None, None

    def refresh(self) -> None:
        ck, mon = f"/data/ckpt/{self.run}", f"/data/monitor/{self.run}"
        cmd = (f"grep -E '(log_utils|perf).py:[0-9]+ - (rollout|step|perf) [0-9]+: \\{{|main\\] arguments.py:[0-9]+ - "
               f"--tokenizer-model not set' {ck}/train.log 2>/dev/null; echo '##EXIT'; "
               f"if [ -e {ck}/train.exit ]; then cat {ck}/train.exit; echo '##ERR'; "
               f"grep -aE '^[A-Za-z]*(Error|Exception)\\b|[A-Za-z]+Error: ' {ck}/train.log | tail -n 3 | cut -c1-400; "
               f"echo '##FINISH'; tail -n 3 {mon}/finish.log 2>/dev/null; fi; echo '##STATUS'; "
               f"curl -s -m 10 127.0.0.1:11000/status || true")
        self.checked = time.time()
        r = subprocess.run([*SSH, self.host, cmd], capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            self.error = (r.stderr.strip().splitlines() or ["ssh failed"])[-1][-300:]
            return
        log, _, rest = r.stdout.partition("##EXIT\n")
        exit_part, _, status_part = rest.partition("##STATUS\n")
        code, err, finish = exit_part, "", ""
        if "##ERR\n" in exit_part:
            code, _, tail = exit_part.partition("##ERR\n")
            err, _, finish = tail.partition("##FINISH\n")
        try:
            status = json.loads(status_part.strip() or "null")
        except ValueError:
            status = None
        self.trials.mkdir(parents=True, exist_ok=True)
        self.mon.mkdir(parents=True, exist_ok=True)
        sync = subprocess.run(["rsync", "-a", "--timeout=120", "--rsync-path=nice -n 19 rsync", "-e",
                               " ".join(SSH), *RSYNC_FILTER, f"{self.host}:/data/trials/{self.run}/",
                               f"{self.trials}/"], capture_output=True, text=True, timeout=900)
        rows = []
        for line in (self.trials / "dispatch.jsonl").read_text().splitlines() \
                if (self.trials / "dispatch.jsonl").exists() else []:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
        ends, now = rollout_ends(log), time.time()
        (self.mon / "steps.json").write_text(json.dumps({"ends": ends, "restarts": restarts(log)}))
        self.block = {"label": self.label, "run": self.run, "host": self.host, "rollout_url": self.rollout_url,
                      "planned_steps": self.planned, "updated": now,
                      "train_exit": code.strip() or None, "train_error": clean(err),
                      "finish": finish.strip() or None, "restarts": restarts(log),
                      "sync_error": sync.stderr.strip()[-300:] if sync.returncode not in (0, 24) else None,
                      **summarize(parse(log), ends, step_times(log), rows, status, self.per_step, now)}
        self.error = None
        self.saved.write_text(json.dumps(self.block, indent=1))

    def view(self) -> dict:
        b = dict(self.block or {"label": self.label, "run": self.run, "steps": [], "planned_steps": self.planned,
                                "rollout_url": self.rollout_url, "per_step": self.per_step})
        b.update(error=self.error, checked=self.checked)
        return b

    def loop(self, poll: float) -> None:
        while True:
            try:
                self.refresh()
            except Exception as e:                       # keep serving the last good read
                self.error = repr(e)
            time.sleep(poll)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tab", action="append", default=[], metavar="'LABEL|RUN|USER@HOST|ROLLOUT_URL'")
    p.add_argument("--data", type=Path, default=Path.home() / "data" / "grpo_view")
    p.add_argument("--port", type=int, default=8791)
    p.add_argument("--poll", type=float, default=90)
    p.add_argument("--per-step", type=int, default=160, help="trials per step (20 tasks x 8)")
    p.add_argument("--steps", type=int, default=50, help="planned steps per run")
    p.add_argument("--earlier", default="http://127.0.0.1:8790", help="link to the earlier runs' comparison page")
    args = p.parse_args()
    runs = []
    for spec in args.tab:
        parts = spec.split("|")
        if len(parts) != 4:
            p.error(f"--tab wants 'LABEL|RUN|USER@HOST|ROLLOUT_URL', got {spec!r}")
        runs.append(Run(*parts, args.data, args.per_step, args.steps))
    for i, r in enumerate(runs):
        threading.Timer(5 * i, r.loop, args=(args.poll,)).start()      # stagger the nodes' reads

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path, _, query = self.path.partition("?")
            tab = dict(q.split("=", 1) for q in query.split("&") if "=" in q).get("tab", "")
            if path == "/tabs.json":
                body = json.dumps({"tabs": [{"run": r.run, "label": r.label} for r in runs],
                                   "earlier": args.earlier}).encode()
                kind = "application/json"
            elif path == "/data.json":
                run = next((r for r in runs if r.run == tab), runs[0] if runs else None)
                if run is None:
                    return self.send_error(404)
                body, kind = json.dumps({**run.view(), "now": time.time()}).encode(), "application/json"
            elif path == "/":
                body, kind = (HERE / "grpo_runs.html").read_bytes(), "text/html; charset=utf-8"
            else:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    print(f"GRPO tracker: http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()

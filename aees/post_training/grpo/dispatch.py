"""Agent-server dispatcher for GRPO with sandboxes on several EC2 boxes (dist_setup.md).

Miles posts every trial to one URL. This server holds them, starts the longest expected task first, and forwards
each to a box with a free slot (through the H200's ssh tunnels). One JSONL row per trial for the tracker.

  python3 grpo/dispatch.py --backends 127.0.0.1:11001,127.0.0.1:11002,127.0.0.1:11003 --slots 32 \
      --minutes grpo/task_minutes.json --log $DATA/trials/$RUN/dispatch.jsonl
Standard library only (host python3), like monitor/server.py.
"""
import argparse
import heapq
import itertools
import json
import os
import statistics
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 11000                                           # what Miles' AGENT_SERVER_URL points at (scripts/run.sh)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 1024                          # Miles opens all 160 trial connections at once (default 5)


class Pool:
    """Free slots per box and the waiting trials, longest expected first.

    A task's expected minutes are the mean of its trials in the PREVIOUS step's rollout (the last rollout that
    finished), never a mix of older steps or of the step still running. A new step is recognized when a trial is
    queued after the pool has sat empty (nothing running or waiting) for `step_gap` seconds: GRPO trains between
    rollouts for minutes, while trials within one rollout follow each other at once. With --history the previous
    and the running step's minutes are kept on disk, so a restart after a preemption uses the same priorities; a new
    run's history file starts as the latest rollout's (links.sh HISTORY_SEED). Without one: the seed minutes."""

    def __init__(self, backends: list[str], slots: int, minutes: dict[str, float], adapt: bool = True,
                 history: str | None = None, step_gap: float = 120.0):
        self.free = {b: slots for b in backends}
        self.slots, self.seed, self.adapt = slots, dict(minutes), adapt
        self.previous, self.current = {}, {}               # task -> minutes of each trial in that step's rollout
        self.history, self.step_gap = history, step_gap
        if history and os.path.exists(history):
            h = json.load(open(history))
            self.previous, self.current = h.get("previous", {}), h.get("current", {})
        self.idle_since = time.time()
        self.released = False                              # a step can end only after a trial finished here, so a
        self.waiting, self.seq = [], itertools.count()
        self.granted = {}                                  # thread id -> the last acquire's decision
        self.cv = threading.Condition()                    # restart's slow start never rolls a half step over

    def expected(self, task: str) -> float:
        """Mean minutes of the task's trials in the previous step's rollout (unless adapt is off), else the seed,
        else the seeds' mean."""
        if self.adapt and self.previous.get(task):
            return statistics.mean(self.previous[task])
        return self.seed.get(task, statistics.mean(self.seed.values()) if self.seed else 0.0)

    def source(self, task: str) -> str:
        """Where expected() gets the task's minutes: the previous step, the seed file, or the seeds' mean."""
        if self.adapt and self.previous.get(task):
            return "previous_step"
        return "seed" if task in self.seed else "seed_mean"

    def _busy(self) -> bool:
        return bool(self.waiting) or any(n < self.slots for n in self.free.values())

    def _maybe_new_step(self) -> None:
        """Caller holds the lock. The running step's minutes become the previous step's once the pool has been
        empty for step_gap seconds; a task the finished step didn't run keeps its earlier minutes."""
        if self.released and self.current and not self._busy() and time.time() - self.idle_since >= self.step_gap:
            self.previous = {**self.previous, **self.current}
            self.current = {}
            self._save_history()

    def acquire(self, task: str, avoid: set[str] = frozenset()) -> str:
        """Block until this trial is the longest waiting one and a box has a slot; returns the box."""
        with self.cv:
            self._maybe_new_step()
            entry = (-self.expected(task), next(self.seq))
            heapq.heappush(self.waiting, entry)
            while self.waiting[0] != entry or not self._open(avoid):
                self.cv.wait()
            heapq.heappop(self.waiting)
            box = max(self._open(avoid), key=self.free.get)   # least-loaded box
            self.free[box] -= 1
            self.granted[threading.get_ident()] = {         # the decision, for the trial's log row
                "expected_min": round(-entry[0], 3), "expected_src": self.source(task),
                "queue_seq": entry[1], "waiting_after": len(self.waiting),
                "running_after": sum(self.slots - n for n in self.free.values())}
            self.cv.notify_all()
            return box

    def _open(self, avoid: set[str]) -> list[str]:
        return [b for b, n in self.free.items() if n > 0 and b not in avoid]

    def release(self, box: str, task: str | None = None, minutes: float | None = None) -> None:
        with self.cv:
            self.free[box] += 1
            if task is not None and minutes is not None:
                self.current.setdefault(task, []).append(minutes)
                self.released = True
                self._save_history()
            if not self._busy():
                self.idle_since = time.time()
            self.cv.notify_all()

    def _save_history(self) -> None:
        """Atomic write, so a preemption mid-write leaves the previous file (caller holds the lock)."""
        if not self.history:
            return
        tmp = f"{self.history}.tmp"
        with open(tmp, "w") as f:
            json.dump({"previous": self.previous, "current": self.current}, f)
        os.replace(tmp, self.history)

    def status(self) -> dict:
        with self.cv:
            return {"boxes": {b: {"running": self.slots - n, "free": n} for b, n in self.free.items()},
                    "waiting": len(self.waiting)}


def error_reply(msg: str) -> dict:
    """An agent-server style reply that grpo/infra_filter.py excludes from training ("Error: ...")."""
    return {"reward": 0.0, "exit_status": f"Error: Dispatch: {msg}", "eval_report": {}, "agent_metrics": {}}


def post(url: str, body: bytes, timeout: float | None = None) -> bytes:
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def get(url: str, timeout: float = 5) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


class Dispatcher:
    """Runs one trial per /run call: queue, forward, log. A box that refuses the connection is skipped and
    the trial retried on another; a box that fails mid-trial returns an infra error (excluded, not 0)."""

    def __init__(self, pool: Pool, log_path: str | None):
        self.pool, self.log_path, self.lock = pool, log_path, threading.Lock()
        self.done = 0

    def run(self, body: bytes) -> dict:
        task = json.loads(body).get("instance_id", "?")
        queued, tried = time.time(), set()
        while True:
            box = self.pool.acquire(task, tried)
            start = time.time()
            try:
                reply = json.loads(post(f"http://{box}/run", body))
            except (ConnectionRefusedError, urllib.error.URLError) as e:
                refused = isinstance(getattr(e, "reason", e), ConnectionRefusedError)
                self.pool.release(box)
                if refused and len(tried) + 1 < len(self.pool.free):
                    tried.add(box)
                    continue                           # never started: try another box
                reply = error_reply(f"{box}: {e}")
            except Exception as e:                     # dropped mid-trial, bad JSON, ...
                self.pool.release(box)
                reply = error_reply(f"{box}: {e!r}")
            else:
                self.pool.release(box, task, (time.time() - start) / 60)
            self.record(task, box, queued, start, reply, self.pool.granted.pop(threading.get_ident(), {}))
            return reply

    def record(self, task: str, box: str, queued: float, start: float, reply: dict, decision: dict | None = None) -> None:
        """One row per trial, with the priority it was started on (expected minutes and where they came from,
        queue order, queue and slot occupancy at the start), so ordering policies can be compared afterwards."""
        row = {"task": task, "box": box, "queued": round(queued, 3), "start": round(start, 3),
               "end": round(time.time(), 3), "reward": reply.get("reward"), "exit_status": reply.get("exit_status"),
               **(decision or {})}
        with self.lock:
            self.done += 1
            if self.log_path:
                with open(self.log_path, "a") as f:
                    f.write(json.dumps(row) + "\n")

    def broadcast(self, path: str, body: bytes, headers: dict) -> dict:
        """/flush and /flush_all go to every box (Miles' abort hook sends them once)."""
        out = {}
        for box in self.pool.free:
            req = urllib.request.Request(f"http://{box}{path}", data=body, method="POST",
                                         headers={"Content-Type": "application/json", **headers})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    out[box] = json.loads(r.read())
            except Exception as e:
                out[box] = {"error": repr(e)}
        return out

    def health(self) -> dict:
        boxes = {}
        for box in self.pool.free:
            try:
                boxes[box] = get(f"http://{box}/health").get("status") == "ok"
            except Exception:
                boxes[box] = False
        st = self.pool.status()
        return {"status": "ok" if any(boxes.values()) else "down", "boxes_up": boxes, "done": self.done, **st}


def make_handler(d: Dispatcher):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"                  # keep-alive: Miles holds one connection per trial

        def _send(self, obj: dict, code: int = 200):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self._send(d.health())
            elif self.path == "/status":
                self._send({**d.pool.status(), "done": d.done})
            else:
                self._send({"error": "not found"}, 404)

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.path == "/run":
                self._send(d.run(body))
            elif self.path in ("/flush", "/flush_all"):
                auth = {"Authorization": self.headers["Authorization"]} if self.headers.get("Authorization") else {}
                self._send(d.broadcast(self.path, body, auth))
            else:
                self._send({"error": "not found"}, 404)

        def log_message(self, *args):
            pass

    return Handler


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backends", required=True, help="host:port of each box's agent server, comma-separated")
    p.add_argument("--slots", type=int, default=32, help="trials at once per box (= its --max-concurrent)")
    p.add_argument("--minutes", help="JSON {task: expected minutes}; longest first")
    p.add_argument("--fixed-order", action="store_true",
                   help="keep the --minutes order (e.g. time limits) instead of the previous step's mean minutes")
    p.add_argument("--history", help="JSON {previous: {task: [minutes]}, current: {...}}: loaded at start, rewritten "
                   "after every trial, so priorities come from the previous step across restarts and runs")
    p.add_argument("--step-gap", type=float, default=120.0,
                   help="seconds with nothing running or waiting that mark the end of a step's rollout")
    p.add_argument("--log", help="JSONL, one row per finished trial")
    p.add_argument("--port", type=int, default=PORT)
    a = p.parse_args(argv)
    minutes = json.load(open(a.minutes)) if a.minutes else {}
    pool = Pool(a.backends.split(","), a.slots, minutes, adapt=not a.fixed_order, history=a.history, step_gap=a.step_gap)
    server = Server(("127.0.0.1", a.port), make_handler(Dispatcher(pool, a.log)))
    print(f"dispatching to {a.backends} ({a.slots} each) on 127.0.0.1:{a.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

# Tech debt: run reliability

What keeps a one-node GRPO run healthy today, where it fell short, and what to build next. Incidents and fixes
during setup go in `integration_issues.md`; this file is for the gaps that remain.

## What exists

| Piece | Where it runs | What it does |
|---|---|---|
| `scripts/grpo_preempt_watch.py` | laptop, polls Nebius + ssh | starts a stopped node, relaunches after a preemption or crash (`scripts/grpo_launch.sh`), stops the node when the backup is done |
| `scripts/node_guard.py` | node, tmux `guard` | firewall, foreign Ray jobs, intrusion processes |
| `scripts/ckpt_sync.py` | node, tmux `ckptsync` | seals checkpoints, uploads checkpoints and rollout journals to S3, prunes the disk |
| `grpo/infra_filter.py` | inside training | leaves infrastructure failures out of GRPO groups; stops the run above 10% of a step |
| `grpo/journal.py` | inside training | finished trials survive a restart; infrastructure failures are rerun, not reused |
| `monitor/grpo_runs.py`, `monitor/phase1.py` | laptop | dashboards; read-only |

Each piece checks its own job. Nothing checks the run as a whole: that the backups keep up, that failures stay rare,
that a step is still moving. Problems surface when someone reads a log or a dashboard.

## Gaps seen in gen 2 GRPO (`grpo_gen2_1119`, 2026-11-19/20)

1. **S3 backups stopped for about 8 hours without an alert.** Two causes, both in `ckpt_sync.py` (fixed 11-20):
   a checkpoint rerun under the same number found the discarded one's `S3_COMPLETE` in S3 (this IAM user can't
   delete), so its size check never passed and every later checkpoint queued behind it; and deleting a journal the
   trainer's container had written as root raised `PermissionError`, which ended every pass before the other journals
   went up. Each pass logged one line. The disk copy was intact, but a lost node would have lost steps 6-12.
2. **The task container's tmux server died under the agent** (8 of ~2,000 trials). Harbor raises `RuntimeError`, the
   trial scores 0, and it trained as a policy failure until `infra_filter.py` learned `TmuxServerDied` (11-20). The
   cause is still unknown: the commands before it were ordinary, and the containers' memory-limit kills hit python
   processes, not tmux.
3. **Dashboards showed 0 context stops and 0 errors** while 13-27 trials per step stopped at the context limit. Fixed
   (11-20: counted from the trial folders).
4. **A restart replayed killed trials as failures** (step 6, 11-19). Fixed in `journal.py`.
5. **Root-owned files** under `/data/ckpt/<run>` (journals, Ray logs, `.trash_*`): the Miles container runs as root,
   everything else on the node as the login user.

## Do we need a coordinator daemon?

Not a new coordinator. The laptop watcher already polls the node every minute, can act through `grpo_launch.sh`,
and notifies. What's missing is a set of **invariant checks** run on each poll, reported as alerts. They report;
they don't block or restart anything beyond what the watcher already does.

| Check | Signal | Alert when |
|---|---|---|
| Backup lag | newest sealed `iter_k` vs newest `S3_COMPLETE`; journals vs `journals_uploaded.json` | more than 1 checkpoint or journal behind for over 15 min |
| Sync health | `ckpt_sync.log` | the same `pass failed` line 3 passes in a row |
| Infrastructure failures | dispatcher rows + trial folders (`infra()` in `monitor/phase1.py`) | any `TmuxServerDied` or agent-server error; over 2% of a step |
| Container memory | `dmesg` memory-cgroup kills | a step's kills exceed its previous high |
| Step progress | dispatcher `/status`, newest finished trial | no trial finished for 20 min while trials are running |
| Disk | `df /data` | under 100 GB free |
| Processes | tmux sessions `train`, `services`, `ckptsync`, `guard` | any of them missing while the run is live |

**Effort: about a day.** Each check is a short ssh probe or a read of files the dashboards already sync, plus
tests with fakes, as in `tests/test_grpo_preempt_watch.py`. Alerts go through the watcher's existing `notify()` and
its event log.

## Fixes at the source (beyond alerting)

- **Retry harness deaths inside the step.** `grpo/dispatch.py` sees every trial's reply. On a `TmuxServerDied` it can
  resubmit the same task once before answering Miles, so the group keeps 8 attempts instead of losing one. Small
  (a retry in `Dispatcher.run`, a test with a fake backend), but it changes what Miles receives, so check that the
  journal and the infra filter still agree.
- **Run the Miles container as the login user** (`docker run --user $(id -u):$(id -g)` in `scripts/run.sh`, with the
  model and cache mounts readable), so nothing under `/data/ckpt` is root's. Needs a test run: Ray and Megatron
  write to paths under `/root` today.
- **Find why tmux dies.** Keep the container of a trial that hits it (`docker commit`) and check its process table
  and `/tmp`; compare with the memory-limit kills by container id, not by time.
- **Let the S3 user overwrite or delete its own run prefix** (`s3:DeleteObject` on `grpo_*`), or name rerun
  checkpoints differently, so a discarded step leaves nothing behind.

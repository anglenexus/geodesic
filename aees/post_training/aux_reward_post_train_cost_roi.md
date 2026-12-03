# Aux-reward post-training: cost and ROI

Living record of the cost decisions for the three GRPO runs, each 50 steps on Qwen3.6-27B:

1. **Baseline:** vanilla GRPO.
2. **Q-function as policy:** GRPO starting from the Q-function, with softmax put back on its logits.
3. **Ours:** GRPO with the Q-function's aux reward.

Target: **all three runs for at most $2,000, ideally $1,800**, final evaluations included. Update the tables as the
experiments below report. Started 2026-11-16.

Fixed so far:
- preemptible 8×H100 at $11/h per node, **1 node per run**, the three runs in parallel;
- thinking on (`enable_thinking` and `preserve_thinking`);
- 65k context;
- 20 tasks × 8 = 160 trials per step;
- **training rollouts capped at 15 min of agent time.** Evaluations on any split never use the cap.

## Plan: launching the three runs (decided 2026-11-17)

Every run: one preemptible 8×H100 node, Megatron **TP4 + sequence parallel + DP2**, full activation recompute
(1 layer per checkpoint), **logits chunking /4** (16,384 rows per chunk of the 65,536-token pass), **no context
parallel** (user: a hard no, for gradient reliability). 65k context, thinking on, 20 tasks × 8 trials, 45 agents with
containers on the node, 15-min agent cap, previous-step ordering, checkpoint + journal every step, **50 steps**. Hard
spend cap raised to **$2,350** (guard restarted 14:48 PT).

| Run | Node | Start | Setting |
|---|---|---|---|
| 1. Vanilla GRPO | A | first, from scratch (the earlier CP2 step is discarded) | base Qwen3.6-27B + fresh LoRA |
| 2. Q-function + softmax | B | with Run 1 | policy starts from the SFT'd Q-function adapter `qfunc_h1115` |
| 3. Aux reward (ours) | C | ~3–4 h later, after its code and test | GRPO + β·A^Q on **every generated token (thinking and reply)**, β = **0.91** |

Run 3's per-token advantage: A_{i,t} = G_i + β·A^Q_{i,t}, with
- G_i = (R_i − group mean) / (group std + 1e-6) over the task's 8 trials, on every generated token;
- A^Q_{i,t} = Q(s_t, x_t) − Σ_a π(a|s_t)·Q(s_t, a), one value per generated token: Q = the Q-function's raw logits,
  π = the current policy at temperature 1.0, no discount;
- zero on prompt and terminal output (loss mask 0); no advantage normalization afterwards.

β = 0.91 is the equal-spread rule (RMS of G ÷ RMS of A^Q) on thinking + reply tokens of the H1115 training rollout
(1.95M tokens; reply only gave 1.31).

**Steps**
1. **Runs 1 and 2 (laptop, ~30–45 min):** `grpo_run_env.sh` writes CP=1 and chunk /4 for every run; apply the
   chunking patch on Nodes A and B; full laptop test suites. Then start both nodes and launch. Their first step is the
   end-to-end check.
2. **Run 3 code (laptop, ~1.5 h):** A^Q from chunked logits (the policy's logits rebuilt from hidden states inside
   A^Q's 1,024-row loop); allow chunking with the aux reward; A^Q × loss mask (terminal output exactly 0); Run 3
   without `AUX_REPLY_ONLY`; fix the `configs/grpo.sh` comment. Unit tests, then the post-training and reward suites.
3. **Run 3 integration test (Node C, ~20 min, ~$5):** small batch with one 65,536-token trajectory, aux on, no
   chunking vs chunk /4: A^Q, the gradient and memory must agree.
4. **Launch Run 3** on Node C.

**Status (2026-11-17, PT)**
- Run 1 (`grpo_vanilla_1117`, Node A): launched 15:37 after two false starts (15:30: `setup.sh` step 6 left the old
  patches' files, so the patches didn't apply and Miles rejected the new flags, fixed and tested; 15:36: a healthy
  attempt stopped by mistake). No step trained in either; their folders are archived with suffixes.
- Run 2 (`grpo_qinit_1117`, Node B): launched 15:54 after four start attempts failed on GPU capacity (Nebius code 8);
  the existing VM and its boot disk were restarted, nothing new created. Q-function adapter loaded (512 tensors).
- Run 3 code: A^Q × loss mask (terminal output exactly 0), A^Q from hidden states under chunking, chunking allowed
  with `--opd-baseline exact`, `AUX_REPLY_ONLY` dropped, β = 0.91. Laptop: post-training suite 1,504 passed (4
  failures that predate these changes), reward suite 1,316 passed.
- Run 3 GPU check (`runs/auxchunk_1117`, Node C, 15:41-16:00): aux on, unchunked (a0), chunk /4 (a4) and an
  unchunked repeat (a0b). Terminal-output rows got no aux term in every case; generated rows got exactly 0.91·A^Q.
  a4 vs a0: A^Q bit-identical on the 65k trajectory's ranks, 0.93% on the packed short ones; gradient cosine
  0.99996. a0b vs a0 (the same case twice): 0.96% and cosine 0.99964, so the differences are run-to-run noise.
  No near-OOM refusals.
- Run 3 (`grpo_aux_1117`, Node C): launched 16:01.
- Tracker: http://127.0.0.1:8791 (Node A/B/C status, Runs 1-3; Nov 16 runs under Archive); rollout pages :8794-8796.
- **Intrusion, 2026-11-17/18 (PT):** Ray's job API (dashboard agent, port 52365, no authentication) was reachable from
  outside. From 23:45 PT, reverse shells to 121.160.102.68 were submitted as Ray jobs on Node B (3) and Node A (2);
  on Node B a GPU workload disguised as `sglang::scheduler` ran from 23:50 to 00:33. Node C was not touched. Contained
  00:30-00:40: inbound firewall (ssh only) on all nodes, attacker jobs and processes stopped; no credentials were in
  the container; the Miles and post-training code on Nodes A and B matched what was deployed. Runs not rolled back.
  Since 00:44 `scripts/node_guard.py` on every node (restarted by `grpo_launch.sh` after preemptions) reapplies the
  firewall and stops/kills anything with the intrusion's signatures, saving evidence first. Ticket filed with Nebius.
  Evidence: `~/data/incident_1118`, S3 `incident_1118/`. Run 1's step 9 was rerun (23:30) after a serving overload;
  whether the intrusion also reached Node A before 23:30 can't be determined (the restart cleared Ray's job history).
- **Guard false positive, 2026-11-18 02:07 PT:** the deleted-directory rule killed an agent's shell in a task container
  (`cobol-modernization__20261118-100603__w3NdfA5`, Run 2 step 16), which ended with a RuntimeError and counts as a
  0-reward failure (1 of 160 trajectories). Fixed 02:10: that rule and the reverse-shell rule no longer apply inside
  task containers (tests added). The step was not rerun. No guard ran on any node 02:07-02:10 (my redeploy).

**Estimate per run** (measured rollout and training times, $14/h + 5%, 15% preemption overhead)

| | Step | Hours (50 steps) | Cost |
|---|---|---|---|
| Run 1 | ~44 min | ~42 h | ~$620 |
| Run 2 | ~44 min | ~42 h | ~$620 |
| Run 3 | ~45.5 min | ~44 h | ~$640 |
| 3 runs | | | ~$1,880 |
| + evaluations (~$150), integration (~$20), spent before launch ($262) | | | **~$2,310** |

## Cost levers (one experiment each)

| # | Lever | Expected effect | Saving, 3 runs (estimate) | Experiment | Status |
|---|---|---|---|---|---|
| 1 | **1 node per run**, runs in parallel on 3 nodes | about 1.8 days per run instead of 1.2 | ~$450 against 2 nodes | E1: GRPO on one 8×H100 node | decided; **training phase untested on 8×H100** (earlier GRPO ran on 1×H200) |
| 2 | **Task containers on the GPU node** instead of EC2 boxes | removes $1.85/h per node, plus the reverse tunnels and the box lifecycle | ~$250 | E2: containers on the node | decided; to implement and test |
| 3 | **Longest expected first, refill a slot the moment it frees, ~45 agents per node** | rollout 45 → 41 min at 40 agents (by task mean), 34 min at 45 | ~$120 (ordering) + ~$250 (45 agents) | E3: scheduling and concurrency | ordering and refill **already in `grpo/dispatch.py`**; needs expected minutes for the new split, the cap and a speed check at 45 |
| 4 | **Checkpoint every step + rollout journal + automatic resume** | lost work per preemption (estimates): ~4.2 h with checkpoints every 10 steps (the old default); ~25 min with every step; **~7 min** with the journal. Plus ~15 min to restart the node and stack in every case. At ~1 preemption per 5.5 node-hours, ~7–8 per 42-h run | every step vs every 10: ~$300+ per run; journal on top: ~$25 per run (~$75 for 3). Cost: a ~5 GB save per step (~0.5 min) and S3 storage (~$6 per run-month) | E4: preemption and resume | **code ready, laptop-tested** (branch `cost-e4-step-resume`, f724c7f; 55 new tests, post_training suite 1,398 passed). Needs the node for `scripts/node_preempt_test.sh`, which kills during a rollout, during training and during a save |

Totals (50 steps per run; rollout simulated from the full TB 2.1 run's trials on these tasks with the cap; training
estimated):

| Plan | Rollout | Training | Step | Hours per run | Per run | 3 runs | + shakedown and evaluations (~$150) |
|---|---|---|---|---|---|---|---|
| 1 node, EC2 boxes, 40 agents (levers 1, 3-ordering, 4) | 41 min | ~9 min | 50 min | 42 | ~$590 | ~$1,770 | ~$1,920 |
| + containers on the node (2) | 41 | ~9 | 50 | 42 | ~$505 | ~$1,515 | **~$1,670** |
| + 45 agents (3) | 34 | ~9 | 43 | 36 | ~$435 | ~$1,305 | **~$1,455** |

Per-run cost = hours × $11 (+ $1.85 per EC2 box) × 1.10 for preemption with per-step resume. Every number in this
table is an estimate until E1–E4 replace it with a measurement.

## OKR scoreboard (only proven numbers count)

OKRs (user, 2026-11-16): (1) **proven cost reduction** and (2) **proven run-time reduction**, each attributed to one
engineering change and measured against a **measured** baseline. Estimates stay labeled "estimated" until replaced.

| Change | Metric | Baseline (measured) | After (measured) | Δ min/step | Δ$/step | Δ$ for 3 × 50 steps | Evidence | Status |
|---|---|---|---|---|---|---|---|---|
| E1: 1 node per run | training-phase min per step | 1×H200: ~20 (vanilla) / ~26 (aux) min, thinking off, ~16k tokens/trajectory | — | — | — | — | node step logs (Miles perf/*) | pending node |
| E2: containers on the node | $/h of sandboxes; per-task duration, timeouts and pass rate unchanged | EC2: $1.85/h per 40 agents; full-run per-task durations | — | — | — | — | node rollout vs full-run trials | pending node |
| E3: 45 agents + ordering | rollout wall-clock per 160 trials; per-agent tok/s during calls | 40-agent rollout on the same node and conditions (A/B) | — | — | — | — | the two node rollouts | pending node |
| E4: per-step checkpoint + journal | minutes lost per forced preemption | checkpoint every 10 steps: ~4.2 h lost (computed from step time) | — | — | — | — | `node_preempt_test.sh` kill tests | code ready; pending node |

## Why refilling slots beats synchronized batches

160 trials through 40 slots. The total work with the cap is ~1,412 trial-minutes per step, so no schedule can finish
before 1,412 / 40 = **35.3 min**. Median of 2,000 simulated steps drawn from the full-run trials:

| Schedule | 40 slots | 45 slots |
|---|---|---|
| Lower bound (work ÷ slots) | 35.3 | 31.4 |
| 4 synchronized batches, random order | 68.1 | 68.0 |
| 4 synchronized batches, longest band first | 54.8 | 49.6 |
| Refill, random order | 44.9 | 40.9 |
| **Refill, longest expected first (by task mean)**: what `dispatch.py` does | **41.4** | **34.2** |
| Refill, knowing every trial's duration in advance (not possible) | 36.4 | 32.2 |

- **Synchronized batches waste time.** Every batch waits for its slowest trial, and almost every band holds one trial
  that runs to the 15-min cap. That's why "15 + 10 + 7 + 5" doesn't happen.
- **Refill already does better.** A free slot starts the next trial immediately, so short trials fill in around long
  ones.
- **The remaining ~5 min** between 41.4 and 36.4 is the cost of not knowing a trial's length before it runs (one task
  can take 1–15 min). Better per-task estimates close only part of it.
- **45 slots is worth more than its 12.5%:** −7 min (17%), because the long trials fit in the first wave.

**E3-laptop update (2026-11-16):** larger pool of 180 trials (the full run, plus Phase 1 on the 10 shared tasks).
Medians at 40 / 45 slots:

| Schedule | 40 slots | 45 slots |
|---|---|---|
| Lower bound | 34.9 | 31.0 |
| Synchronized waves, longest band first | 55.5 | 54.0 |
| Refill, 4 bands | 41.7 | 37.6 |
| **Refill, by task mean** | **40.3** | **36.4** |
| Refill, by task p90 | 39.9 | 36.1 |
| Oracle | 35.9 | 31.8 |

- Mean ordering is enough. 5 vs 20 samples per task changes it by ≤0.2 min, so no separate data rollout is needed.
  The node rollout refreshes the means at temperature 1.0.
- Quantile ordering is unproven. Revisit it after ~20 samples per task.
- The four never-pass tasks are runaway thinking, not slow serving: 18–37 calls cut at the 16,384-token cap per 5
  trials.
- Gantt demo: https://claude.ai/artifact/WcNyN9BUCA17UiBsG7NzW2

## Experiments: plan

Shared rules:
- one agent per experiment, each in its own git worktree from `origin/main`;
- branch names and commit messages masked: no private model names;
- stage explicit paths only; commit, but don't push or open PRs until reviewed;
- **one** preemptible 8×H100 test node (E2 + E3 measurement, then E1/E4 node tests), budget cap **$60**;
- the node's rollout gets a new tab on the dashboard already running, never replacing an earlier tab;
- times in PT.

For each experiment, "done" means:
- (1) the code is ready, so we know exactly how to run it once the three runs start;
- (2) a measured number replaces the estimate in the tables above.

### E3: scheduling and concurrency (laptop first, then the node)
- Laptop:
  - Write `grpo/task_minutes_split1114.json`: expected minutes per task for the new 20 training tasks under the cap,
    from the full TB 2.1 run.
  - Add the 15-min cap as a training-rollout setting (`min(task limit, 15 min)`), never applied in evaluation scripts.
  - Tests for both.
  - Re-run the scheduling simulation and build a one-step Gantt demo (waves vs refill vs oracle) as an artifact.
- Node (together with E2):
  - one 160-trial rollout at **45 agents** with GRPO's sampling (temperature 1.0);
  - measure per-task duration, timeouts and pass rate;
  - measure tok/s per agent during calls and overall, per task, plus TTFT and ITL per engine, as in the serving post
    (full run at 40 agents: 77.9 / 42.6 tok/s, ITL p50 12.7 ms);
  - if per-agent speed drops more than ~10% or timeouts rise, rerun at 40.
- Done when the rollout time at 45 (or 40) and the per-task tok/s are measured, and `task_minutes` is refreshed from
  that rollout.
- Estimate: laptop part ~1 h; node part ~1.5 h after the node is up.

### E2: task containers on the GPU node
- Run Docker and the Harbor agent servers on the 8×H100 node itself (128 vCPUs, 1.6 TB RAM). The dispatcher's
  backends become local, with no EC2 boxes and no reverse tunnels.
- Check:
  - Docker and the task images on the Nebius image; image pull and cache time;
  - CPU contention with SGLang (reserve cores for SGLang if needed);
  - disk;
  - per-task pass rate and duration against the EC2 numbers (from the E3 rollout).
- Done when the code (setup and launch scripts for one node) is merged into the scripts the runs will use, and a
  45-agent rollout runs entirely on the node.
- Estimate: ~2 h, including node bring-up.

### E4: checkpoint every step, rollout journal, automatic resume
- `SAVE_INTERVAL=1`, with the adapter, Adam state and step written to S3 behind a completion marker and checked on
  resume.
- **Rollout journal** in our rollout function (`generate.RolloutFn`): every finished sample (tokens, log-probs,
  reward, metadata) is saved per step. On resume, the step reuses them and reruns only the missing trials. They are
  still on-policy, because the weights don't change until the step's update.
- Laptop watcher: restart the stopped node and relaunch with `RESUME_FROM`, reusing the Q-function run's
  `preempt_watch.py` design.
- Tests on the laptop:
  - a resume gives the same samples and the same next step;
  - a corrupt or partial journal is detected.
- Node test: kill the node during a rollout, during training and during a save.
- Done when the laptop tests pass and one forced preemption on the node resumes correctly.
- Estimate: laptop ~3 h; node test ~1 h (after E1 runs a training step).

### E1: one GRPO step on one 8×H100 node (critical path)

**Scope narrowed (user, 2026-11-16):** 1 node per run is a given: less compute costs less but takes longer. Measure
only the training-phase time on the GPU node with one GRPO step, using minimal config and no extra investigation or
spend. Run-2/run-3 profiles move to launch prep unless the step needs them.
- Miles in colocated mode on 8 GPUs: 4 SGLang engines × TP2 for rollouts, and the Megatron trainer (TP2 × DP4) for
  the update.
- Settings:
  - thinking on with preserve_thinking;
  - 65k context;
  - 16,384 tokens per call with Tmax's recover policy;
  - trials pinned to engines for the prefix cache;
  - aux pass for run 3;
  - start from the Q-function adapter for run 2 (PEFT → Megatron).
- Measure the training phase per step (estimated ~9 min) and peak memory. Run 1 step with aux, and 1 starting from
  the Q-function.
- Done when the configs for all three runs are ready and the training time is measured.
- Estimate: ~4–6 h, including node tests. **This is the longest pole.**

### Order and timing
- Now: E3-laptop, E4-laptop and E1-config in parallel on the laptop. The node comes up as soon as E2's setup script
  is ready (~30–45 min).
- Then: E2 + E3 measurement on the node (~1.5–2 h). E1 and E4 node tests follow on the same node.
- First measured numbers (E2, E3) in about 2–2.5 h. Everything ready to launch the three runs in about half a day.

# Brief: the impact of serving speed on Terminal-Bench 2.1 evaluation

Context for the agent writing a blog post on how serving speed changes a Terminal-Bench 2.1 (TB 2.1) score. The
headline is our full TB 2.1 run of base Qwen3.6-27B against Tmax's published 43.6%. Every number below was recomputed
from the run artifacts on 2026-11-13. Use these exact values, not rounded figures from conversation (the full run is
**46.4%**, not 48%). Do **not** write about Tmax's post-training results; only their base-model evaluation is in scope.

## 1. Headline numbers

| Setting | Tasks | Trials | Pass rate | Source |
|---|---|---|---|---|
| **Ours, fast serving, Tmax eval settings (full TB 2.1)** | 88 | 440 (5 per task) | **46.36%** (204/440) | run `tb21full_1112_1454b` |
| Tmax paper, base Qwen3.6-27B, TB 2.1 | 89 | 3 runs | **43.6 ± 1.9%** | Tmax paper, Table 3 |
| Tmax's released eval records, same 88 tasks (TB 2.0, Daytona) | 88 | 440 | 39.77% (175/440) | github.com/hamishivi/tmax `evaluation_assets/v1.0` |
| Tmax's released records, all 89 tasks | 89 | 445 | 39.55% (176/445) | same |
| Ours, thinking off, slow serving (20 training tasks) | 20 | 480 (24 per task) | **24.38%** (117/480) | run `auxr_1103_0033`, steps 1–3 |
| Ours, fast serving (8×H100), Tmax eval settings (20 training tasks) | 20 | 160 (8 per task) | **46.25%** (74/160; 22 context-limit stops scored 0, ungraded) | run `phase1_1112_0027b` (Phase 1, section 4b) |

Same 19 tasks in both of our settings (the 20 training tasks minus `configure-git-webserver`, which the full run
excludes):

| Setting | Passed | Pass rate | Time-limit stops |
|---|---|---|---|
| Thinking off, slow serving (`auxr_1103_0033`) | 102/456 | 22.4% | 274/456 = 60.1% |
| Fast serving, Tmax settings (`tb21full_1112_1454b`) | 44/95 | 46.3% | 17/95 = 17.9% |

**Uncertainty of the 46.36%.**
- Standard error across tasks: **4.5 points** (the per-task pass rates over 88 tasks have SD/√88 = 0.0451).
- Attempt-to-attempt noise only (binomial within tasks): **1.4 points**.
- The gap to Tmax's 43.6 is **+2.8 points**: comparable to their ±1.9 spread across runs and smaller than the
  across-task SE. Present it as "matches or slightly exceeds Tmax's published baseline", not as a significant win.

**Pass-rate distribution:** 32 of the 88 tasks were never solved (0/5), and 25 were always solved (5/5).

## 2. The story: why serving speed moves the score

TB tasks have a **wall-clock agent time limit** per task (15–200 min in TB 2.1; most are 15 or 30 min). That clock
runs while the agent waits for the model. The limits were set with fast hosted APIs in mind. When an agent waits on a
slow, overloaded server, the limit becomes a cap on model calls, and a task that needs more calls cannot be solved,
however good the model is.

### Slow serving: our earlier setup (one H200, RL rollouts)
The same 27B model, served by SGLang on one H200 that is shared with training (Miles colocated), 64 agents at once.
Measured in the GRPO rollouts of `grpoc_1027_2058` (steps 7–10, 640 trials, 20 tasks, thinking off):

- **Per-request decode ~13 tok/s.** The ~690 tok/s aggregate is spread over 40+ running requests. A model call cost a
  fitted ~10 s plus 78 ms per output token, and the median call took 25.6 s.
- **Requests queued:** SGLang capped running requests at 42 (set by DeltaNet state slots, not the KV cache). 64
  agents meant ~8.9 requests waiting on average (mean over 16,877 log lines; running mean 32.5).
- **Prefix cache hit was only 55%:** 43.3M prompt tokens were re-prefilled against 3.7M generated, so prefill was
  ~12× the decode work. Late turns with 30k-token prompts took 100–170 s per call.
- **Effect:** 53.0% of trials hit the agent time limit (339/640). A timed-out trial spent 77% of its time waiting on
  the model and 8% running commands. Pass rate given a time-out was 3.2%, against 53.7% for trials that finished in
  time.
- **Dashboard reference values for `auxr_1103_0033`** (the "thinking off" row above): time-limit stops 57.3%,
  7.1 tok/s per agent overall and 9.3 tok/s during model calls, 77% of agent time in model calls and 13% in
  commands. Model calls per trial: median 12, mean 13.2, p90 22, max 44.

### Earlier Mac baseline (also slow, different reason)
Ledger job `tb21_qwen27b_think_ctx32k_k5` (2026-10-19): Qwen3.5-27B on the same 20 tasks, 5 attempts, thinking on,
32k context, 8 agents, Docker on a Mac. Result: 22.0% pass, 63% time-limit stops. Agents decoded at 38 tok/s, but
thinking used ~22k tokens per trial (median), so only ~8 visible turns fit in the time limit. Use this only as a side
note: the model, harness and settings differ.

### Fast serving: the full TB 2.1 run
Run `tb21full_1112_1454b`, 2026-11-12, 3:25–6:06 PM PT (first start to last trial end: 2 h 41 min).
- **Hardware:** Nebius 8×H100 SXM, on demand, serving only (no training). 4 SGLang engines × TP2 (ports
  30001–30004), at most 16 running requests per engine. Each trial is pinned to one engine, so its history stays in
  that engine's prefix cache.
- **Sandboxes:** 2 × AWS m7a.8xlarge, 20 trials each, so 40 trials at once (not 64). Tasks start longest time limit
  first.
- **Prefix-cache hit:** 93.5–94.6% per engine (30001: 94.6%, 30002: 94.0%, 30003: 93.5%, 30004: 94.5%), against
  55% on the H200.
- **Latency over the run (7,085 requests):** TTFT p50 130 ms, p90 226 ms. Inter-token latency p50 12.65 ms, p90
  14.77 ms. End-to-end per call p50 5.47 s, p90 64.5 s. 13.01M tokens generated in total.
- **Pre-run load probe:** 1 request per engine: 84.0 tok/s per request, TTFT 0.34 s, ITL 11.3 ms. 10 per engine (40
  total): 38.5 tok/s per request, 1,523 tok/s total, TTFT p50 5.86 s for the burst, ITL 12.9 ms.
- **Per agent (425 timed trials):** **42.7 tok/s during model calls**, 23.4 tok/s overall. Of agent time, 54.8% was
  model calls, 39.1% commands and 6.1% other.
- **Outcome:** time-limit stops fell to **12.27%** (54/440), 1 of which passed. Passing trials took a median 10 calls,
  18 commands, 4.1 agent minutes and 7,189 output tokens. Failing trials took 13 calls, 27 commands, 14.2 minutes
  and 20,862 tokens.
- **Cost:** $167.16 for the run (budget-guard ledger, reset at the start of this run; cap $250). Phase 1 (160 trials
  on 20 tasks) cost $57.38.

### Side by side

| | Thinking off, slow serving (1×H200, 64 agents) | Full TB 2.1, fast serving (8×H100, 40 agents) | Tmax released eval records |
|---|---|---|---|
| Tok/s per agent during calls / overall | 9.3 / 7.1 | 42.7 / 23.4 | 41.0 / 24.2 |
| Share of agent time: model calls / commands | 77% / 13% | 54.8% / 39.1% | 59% / 27.5% |
| Prefix-cache hit | ~55% | 93.5–94.6% | n/a |
| Time-limit stops | 57.3% (`auxr`) / 53.0% (`grpoc`) | 12.27% | 12.8% |
| Model calls per trial: median / mean / p90 / max | 12 / 13.2 / 22 / 44 | 11 / 15.6 / 32 / 64 | 23 / 25.8 / 49 / 64 |
| Trials reaching 64 calls | n/a (no limit) | 1.41% | 5.7% |
| Agent minutes per trial: median / mean / p90 | n/a | 8.19 / 11.42 / 28.38 | 9.9 / 11.6 / 22.0 |
| Output tokens per trial: median / mean / p90 | n/a | 14,999 / 16,031 / 32,765 | 10,665 / 16,853 / 42,508 |
| Output tokens per call: median / mean | n/a | 364 / 1,031 | 376.5 / 999.3 |
| Commands hitting the 120 s limit, per command | none (no limit) | 0.62% (84 of 13,607); 11.1% of trials had one | 3.11% |

Our per-agent speed during calls (42.7 tok/s) is close to what Tmax's released records imply (41.0 tok/s), and our
time-limit stop rate (12.27%) is close to theirs (12.8%). So once serving is fast, our numbers line up with Tmax's.
The jump from ~24% to ~46% coincides with a 4.6× faster per-agent decode and timeouts dropping from ~57% to ~12%.

## 3. Confounds the post must state honestly

The slow → fast comparison is **not** a pure serving-speed ablation. Between `auxr_1103_0033` (24.4%) and the fast
runs (46.2–46.4%), these also changed:

| | Slow (`auxr_1103_0033`) | Fast (Phase 1 and full run) |
|---|---|---|
| Thinking | off | **on**, kept across turns (`preserve_thinking`) |
| Context | 48k | 65,536 (served and evaluated) |
| Max tokens per call | 8,192 (trial aborted beyond it) | 16,384 (a truncated turn is kept and the agent retries) |
| Sampling | temperature 1.0, top_p 1.0 | temperature 0.7, top_p 0.95 (Tmax's eval agent) |
| Step limit | none | 64 model calls |
| Per-command limit | none | 120 s, then Ctrl-C/kill (`grpo/command_timeout.patch`) |
| Verifier time limit | flat 600 s cap (cut off 16 verifiers: 8 mailman, 8 large-scale-text-editing) | each task's own limit |
| Context-limit stop | n/a | the agent stops and the verifier grades the container (`HARBOR_TERMINUS_2_STOP_AT_CONTEXT=1`) |
| Agents at once | 64 | 40 |
| Model | Qwen3.6-27B | Qwen3.6-27B, base (no adapter) |
| Harness | Harbor + Terminus-2 | Harbor + Terminus-2 |
| Tasks | 20 training tasks | Phase 1: same 20; full run: 88 |

Supporting evidence that speed is a major factor: in the slow setup, 53–57% of trials hit the wall clock, 77% of
their time was spent waiting on the model, and trials that timed out almost never passed (3.2%). The fast run cut
time-limit stops to 12.27%, close to Tmax's 12.8%.

Differences from Tmax that remain:
- **Harness:** Terminus-2 with Tmax's limits patched in, not Tmax's own agent. One known difference: commands typed
  in the same turn while an earlier one is still running share its 120 s timer.
- **Benchmark version:** Tmax's released per-task records are TB 2.0 on Daytona (39.6% overall). Their paper's 43.6
  is TB 2.1. 22 of the 88 tasks changed between 2.0 and 2.1 (last column below), so per-task comparisons with the
  released records are approximate.
- **Attempts:** we ran 5 attempts per task. Tmax's paper reports 3 runs.
- **Task set:** 88 tasks, i.e. all 89 TB 2.1 tasks except `configure-git-webserver`, which Tmax also excludes
  (paper §H). Every task's agent limit matched its `task.toml`, and all 445 Tmax trials ran at multiplier 1.0 with no
  overrides.

## 4. Run details

**Settings** (`monitor/settings.json`): 88 tasks, 5 attempts, temperature 0.7, top_p 0.95, context 65,536, max_tokens
16,384, max 64 calls, 120 s per command, thinking on. Each task's own agent and verifier limits, multiplier 1.0.
Thinking was verified on all 4 engines before the run (`probe.json`: `reasoning_content` present,
`preserve_thinking_works: true`).

**Outcomes by exit status:**
- Submitted: 376 (203 passed);
- TimeLimitExceeded: 54 (1 passed);
- AgentError: 10 (0 passed).

All 440 trials were scored, and none were excluded as infrastructure errors. Context-limit stops: 0.

**False start:** an earlier attempt, `tb21full_1112_1454` (no `b`), failed because the engines never started. Its
40 trials are excluded from everything.

**Phase 1 (`phase1_1112_0027b`):** see section 4b for the full report.

## 4b. Phase 1: the 20 training tasks on 8×H100 (fast serving)

This is the controlled serving-speed comparison: **the same 20 tasks** as the slow-serving runs, with base
Qwen3.6-27B on the same hardware as the full run. It ran on 2026-11-12, 1:00–1:48 AM PT; first start to last trial
end took 47.0 min.

**Result: 46.25% (74/160). It is 46%, not 48%.**

**Setup** (`settings.json`):
- thinking on, kept across turns; temperature 0.7, top_p 0.95;
- 16,384 max tokens per call; response-length policy `recover` (a truncated turn is kept and the agent retries);
- context 65,536; at most 64 model calls; each task's own agent and verifier time limits, multiplier 1.0;
- 40 trials at once (2 EC2 boxes × 20); 20 tasks × 8 attempts;
- the same 8×H100 layout as the full run: 4 SGLang engines × TP2, each trial pinned to one engine.

**How it differs from the full run's settings.** Read Phase 1's 46.25% as a lower bound for its settings:
- **Context-limit stops were scored 0 without grading.** 22 trials (13.75%) reached the 65k context. They count as
  AgentError and score 0 because the verifier never ran; their containers are gone, so they cannot be re-graded.
  Excluding them gives 74/138 = 53.6%. That figure is not comparable to the others; mention it only as an upper bound.
  The full run grades these trials (`HARBOR_TERMINUS_2_STOP_AT_CONTEXT=1`) and had 0 context-limit stops.
- **The 120 s per-command limit never fired** (0 interrupts in 4,192 commands). The check looked at the outer
  terminal instead of Terminus-2's `asciinema rec` terminal. It was fixed before the full run, where it fired on 84
  of 13,607 commands.

**Outcomes by exit status:**
- Submitted: 108 (73 passed);
- TimeLimitExceeded: 30 (18.75%; 1 passed);
- AgentError (context limit): 22 (0 passed).

No trials were excluded as infrastructure errors.

**Agent behaviour** (152 timed trials):
- model calls per trial: median 11, mean 11.6, p90 19, max 37; no trial reached 64;
- commands per trial: median 20, mean 27.6;
- agent minutes: median 5.70, mean 7.35, p90 15.0;
- output tokens per trial: median 11,773, mean 15,229; per call: median 436, mean 1,308;
- passing trials: median 11 calls, 4.3 min and 10,263 tokens; failing trials: median 10.5 calls, 9.7 min and 18,546
  tokens;
- share of agent time: model calls 64.1%, commands 30.8%, other 5.1%;
- **tok/s per agent: 53.9 during model calls, 34.5 overall.**

**Serving** (1,952 requests):
- prefix-cache hit per engine: 96.6%, 96.1%, 92.4% and 91.6%;
- TTFT p50 116 ms, p90 237 ms; ITL p50 12.6 ms, p90 14.6 ms;
- end-to-end per call: p50 6.6 s, p90 79 s;
- 3.96M tokens generated.

**Cost:** .38. This covers both Phase 1 attempts, setup and teardown.

**A first attempt, `phase1_1112_0027`, was stopped after 12 min.** It used RL sampling settings: temperature 1.0,
top_p 1.0, and response-length policy `abort`. A call reaching 16,384 tokens ended the trial with reward 0 (6 of
the first 21 trials). 29 trials completed, 16 of them passing. That run is not used for any result; mention it only
as the reason the eval-style truncation handling matters.

**Same 20 tasks, slow vs fast serving:**

| | Slow serving, thinking off (`auxr_1103_0033`, 1×H200, 64 agents) | Phase 1 (8×H100, 40 agents) | Full run, same 19 tasks | Tmax records (TB 2.0), same 20 tasks |
|---|---|---|---|---|
| Pass rate | 24.38% (117/480) | **46.25% (74/160)** | 46.3% (44/95) | 24.0% (24/100) |
| Time-limit stops | 57.3% (275/480) | 18.75% (30/160) | 17.9% (17/95) | 16.0% |
| Context-limit stops | n/a | 13.75% (22, scored 0) | 0 | graded by the verifier |
| Model calls per trial, median | 12 | 11 | – | 23.5 |
| Agent minutes per trial, median | – | 5.7 | – | 9.9 |
| tok/s per agent, during calls / overall | 9.3 / 7.1 | 53.9 / 34.5 | – | 47.8 / 26.6 |
| Share of agent time: model calls / commands | 77% / 13% | 64% / 31% | – | 56% / 20% |

The two fast runs agree on these tasks: 46.25% in Phase 1 (20 tasks × 8) and 46.3% in the full run (19 tasks × 5).
Both are about **1.9×** the slow-serving rate (24.38%). The same confounds as in section 3 apply: thinking, sampling,
context and limits all changed along with serving speed.

**Phase 1 per task** (20 tasks; "excluded" = not among the full run's 88 tasks):

| Task | Agent limit (min) | Slow serving, thinking off (`auxr_1103_0033`): passed / n | Phase 1, 8×H100: passed / 8 | Phase 1: context-limit stops (scored 0) | Phase 1: time-limit stops | Full run (same task): passed / 5 | Tmax records (TB 2.0): passed / 5 |
|---|---|---|---|---|---|---|---|
| crack-7z-hash | 30 | 23 / 24 | 8 | 0 | 0 | 4 | 0 |
| overfull-hbox | 12 | 8 / 24 | 8 | 0 | 0 | 5 | 4 |
| polyglot-c-py | 15 | 4 / 24 | 8 | 0 | 0 | 5 | 0 |
| sparql-university | 15 | 11 / 24 | 8 | 0 | 0 | 5 | 1 |
| sqlite-with-gcov | 15 | 17 / 24 | 8 | 0 | 0 | 4 | 2 |
| large-scale-text-editing | 20 | 1 / 24 | 7 | 0 | 0 | 3 | 4 |
| configure-git-webserver | 15 | 15 / 24 | 5 | 0 | 0 | excluded | 1 |
| count-dataset-tokens | 15 | 4 / 24 | 5 | 0 | 0 | 2 | 3 |
| password-recovery | 15 | 2 / 24 | 5 | 3 | 0 | 2 | 1 |
| financial-document-processor | 20 | 15 / 24 | 4 | 3 | 1 | 4 | 5 |
| cancel-async-tasks | 15 | 8 / 24 | 3 | 0 | 0 | 1 | 1 |
| adaptive-rejection-sampler | 15 | 0 / 24 | 2 | 0 | 7 | 3 | 0 |
| sanitize-git-repo | 15 | 5 / 24 | 2 | 0 | 0 | 1 | 1 |
| mailman | 30 | 0 / 24 | 1 | 6 | 0 | 3 | 0 |
| db-wal-recovery | 15 | 0 / 24 | 0 | 6 | 2 | 0 | 0 |
| dna-insert | 30 | 0 / 24 | 0 | 0 | 0 | 1 | 0 |
| largest-eigenval | 15 | 1 / 24 | 0 | 4 | 4 | 1 | 1 |
| mteb-retrieve | 30 | 1 / 24 | 0 | 0 | 0 | 0 | 0 |
| polyglot-rust-c | 15 | 2 / 24 | 0 | 0 | 8 | 0 | 0 |
| write-compressor | 15 | 0 / 24 | 0 | 0 | 8 | 0 | 0 |

## 5. Artifacts

- **Full run backup:** `s3://aees-grpo-backups-611728564241/tb21full_1112_1454b/`. It holds:
  - `monitor/dashboard/tb21full_1112_1454b_status.json`, the source of most numbers here;
  - `rollout.log`, `serving.jsonl`, `probe.json`, `settings.json`, and the SGLang logs;
  - `trials/tb21full_1112_1454b.tar.gz` with all 440 trajectories.
- **Local copy:** `/private/tmp/claude-501/-Users-willzou-code-geodesic-aees/8430722e-5980-451e-a34e-6e03604acebf/scratchpad/tb21full/`
  (session scratchpad; it may be cleaned up).
- **Dashboard:** `DATA=<extracted> RUN=tb21full_1112_1454b python3 monitor/phase1.py --port 8771 --reference monitor/tb21_reference.json`.
- **Phase 1 backup:** `s3://aees-grpo-backups-611728564241/phase1_1112_0027b/`.
- **Slow-serving references:**
  - `monitor/phase1_reference.json` (`ours_nothink` = `auxr_1103_0033` steps 1–3);
  - `s3://aees-grpo-backups-611728564241/grpoc_1027_2058/`.
- **Design and decision log:** `aees/post_training/align_tmax_plan.md`. Run handover:
  `aees/post_training/HANDOVER_tb21_eval.md`. Code: PR #32 (branch `aees-tmax-phase1`, worktree
  `~/code/geodesic-phase1`).
- **Serving background:** `aees/serving/README.md` and `aees/serving/bench_results/blog_source.md` (earlier A100/H200
  serving benchmarks and blog source).
- **Tmax:** Ivison et al., *Tmax: A simple recipe for terminal agents*, arXiv 2606.23321 (base Qwen3.6-27B: Table 3,
  43.6 ± 1.9 on TB 2.1; §H excludes `configure-git-webserver`). Code and eval records: github.com/hamishivi/tmax.

## 6. Per-task results (full run, 88 tasks)

"Thinking off + slow serving" is `auxr_1103_0033` and exists only for the training tasks. Tmax's records are TB 2.0,
so treat tasks that changed in TB 2.1 as approximate.

| Task | Agent limit (min) | Ours, fast serving: passed / 5 | Ours: time-limit stops / 5 | Tmax released records (TB 2.0): passed / 5 | Ours, thinking off + slow serving: passed / n | What changed in TB 2.1 |
|---|---|---|---|---|---|---|
| build-pmars | 15 | 5 | 0 | 4 | – | instruction.md |
| cobol-modernization | 15 | 5 | 0 | 5 | – |  |
| code-from-image | 20 | 5 | 0 | 5 | – |  |
| constraints-scheduling | 20 | 5 | 0 | 5 | – |  |
| fix-code-vulnerability | 15 | 5 | 0 | 5 | – |  |
| fix-git | 15 | 5 | 0 | 5 | – | test_outputs.py, Dockerfile |
| git-leak-recovery | 15 | 5 | 0 | 5 | – |  |
| headless-terminal | 15 | 5 | 0 | 5 | – |  |
| hf-model-inference | 15 | 5 | 0 | 4 | – | test_outputs.py, Dockerfile |
| kv-store-grpc | 15 | 5 | 0 | 4 | – |  |
| log-summary-date-ranges | 15 | 5 | 0 | 3 | – |  |
| merge-diff-arc-agi-task | 15 | 5 | 0 | 4 | – |  |
| modernize-scientific-stack | 10 | 5 | 0 | 5 | – |  |
| multi-source-data-merger | 15 | 5 | 0 | 5 | – |  |
| openssl-selfsigned-cert | 15 | 5 | 0 | 5 | – |  |
| overfull-hbox | 12 | 5 | 0 | 4 | 8 / 24 | Dockerfile |
| polyglot-c-py | 15 | 5 | 0 | 0 | 4 / 24 | test_outputs.py |
| portfolio-optimization | 60 | 5 | 0 | 4 | – |  |
| prove-plus-comm | 15 | 5 | 0 | 5 | – |  |
| pypi-server | 15 | 5 | 0 | 3 | – |  |
| pytorch-model-cli | 15 | 5 | 0 | 5 | – |  |
| pytorch-model-recovery | 15 | 5 | 1 | 5 | – | Dockerfile |
| regex-log | 15 | 5 | 0 | 0 | – |  |
| reshard-c4-data | 60 | 5 | 0 | 4 | – |  |
| sparql-university | 15 | 5 | 0 | 1 | 11 / 24 |  |
| crack-7z-hash | 30 | 4 | 1 | 0 | 23 / 24 | memory:2048->4096, agent_timeout:900.0->1800.0 |
| distribution-search | 60 | 4 | 0 | 5 | – |  |
| financial-document-processor | 20 | 4 | 0 | 5 | 15 / 24 |  |
| mcmc-sampling-stan | 30 | 4 | 1 | 5 | – |  |
| nginx-request-logging | 15 | 4 | 0 | 5 | – |  |
| sqlite-with-gcov | 15 | 4 | 0 | 2 | 17 / 24 |  |
| vulnerable-secret | 15 | 4 | 0 | 5 | – |  |
| adaptive-rejection-sampler | 15 | 3 | 2 | 0 | 0 / 24 | instruction.md |
| bn-fit-modify | 60 | 3 | 0 | 5 | – |  |
| build-cython-ext | 15 | 3 | 0 | 5 | – |  |
| custom-memory-heap-crash | 30 | 3 | 0 | 2 | – |  |
| fix-ocaml-gc | 60 | 3 | 0 | 0 | – |  |
| git-multibranch | 15 | 3 | 0 | 5 | – |  |
| large-scale-text-editing | 20 | 3 | 0 | 4 | 1 / 24 |  |
| mailman | 30 | 3 | 0 | 0 | 0 / 24 |  |
| sam-cell-seg | 120 | 3 | 0 | 0 | – | instruction.md, test_outputs.py |
| sqlite-db-truncate | 15 | 3 | 2 | 3 | – |  |
| break-filter-js-from-html | 20 | 2 | 2 | 2 | – |  |
| caffe-cifar-10 | 60 | 2 | 0 | 0 | – | instruction.md, test_outputs.py, Dockerfile, cpus:1.0->4.0, memory:2048->8192, agent_timeout:1200.0->3600.0 |
| count-dataset-tokens | 15 | 2 | 0 | 3 | 4 / 24 |  |
| extract-elf | 15 | 2 | 0 | 4 | – |  |
| llm-inference-batching-scheduler | 30 | 2 | 0 | 0 | – |  |
| password-recovery | 15 | 2 | 0 | 1 | 2 / 24 |  |
| tune-mjcf | 15 | 2 | 1 | 4 | – |  |
| cancel-async-tasks | 15 | 1 | 0 | 1 | 8 / 24 |  |
| compile-compcert | 40 | 1 | 1 | 0 | – | Dockerfile |
| dna-insert | 30 | 1 | 0 | 0 | 0 / 24 |  |
| install-windows-3.11 | 60 | 1 | 0 | 0 | – | instruction.md, test_outputs.py |
| largest-eigenval | 15 | 1 | 2 | 1 | 1 / 24 |  |
| query-optimize | 15 | 1 | 0 | 0 | – | instruction.md, verifier_timeout:900.0->1800.0 |
| sanitize-git-repo | 15 | 1 | 0 | 1 | 5 / 24 |  |
| build-pov-ray | 200 | 0 | 0 | 0 | – |  |
| chess-best-move | 15 | 0 | 0 | 0 | – |  |
| circuit-fibsqrt | 60 | 0 | 1 | 0 | – |  |
| db-wal-recovery | 15 | 0 | 2 | 0 | 0 / 24 |  |
| dna-assembly | 30 | 0 | 2 | 0 | – |  |
| extract-moves-from-video | 30 | 0 | 3 | 0 | – | instruction.md, Dockerfile |
| feal-differential-cryptanalysis | 30 | 0 | 5 | 0 | – |  |
| feal-linear-cryptanalysis | 30 | 0 | 5 | 0 | – |  |
| filter-js-from-html | 30 | 0 | 0 | 0 | – | instruction.md, memory:2048->8192, verifier_timeout:900.0->1800.0 |
| gcode-to-text | 15 | 0 | 0 | 0 | – |  |
| gpt2-codegolf | 15 | 0 | 2 | 0 | – | memory:4096->8192 |
| make-doom-for-mips | 15 | 0 | 0 | 0 | – |  |
| make-mips-interpreter | 30 | 0 | 0 | 0 | – |  |
| model-extraction-relu-logits | 15 | 0 | 3 | 0 | – |  |
| mteb-leaderboard | 60 | 0 | 0 | 0 | – | instruction.md, Dockerfile, memory:4096->8192 |
| mteb-retrieve | 30 | 0 | 0 | 0 | 1 / 24 | instruction.md, Dockerfile |
| path-tracing | 30 | 0 | 0 | 0 | – |  |
| path-tracing-reverse | 30 | 0 | 0 | 0 | – |  |
| polyglot-rust-c | 15 | 0 | 5 | 0 | 2 / 24 | test_outputs.py |
| protein-assembly | 30 | 0 | 0 | 0 | – |  |
| qemu-alpine-ssh | 15 | 0 | 0 | 1 | – |  |
| qemu-startup | 15 | 0 | 0 | 3 | – |  |
| raman-fitting | 15 | 0 | 1 | 1 | – |  |
| regex-chess | 60 | 0 | 0 | 0 | – |  |
| rstan-to-pystan | 30 | 0 | 0 | 1 | – |  |
| schemelike-metacircular-eval | 40 | 0 | 0 | 0 | – |  |
| torch-pipeline-parallelism | 15 | 0 | 5 | 0 | – | memory:4096->8192 |
| torch-tensor-parallelism | 15 | 0 | 0 | 0 | – | instruction.md, memory:4096->8192 |
| train-fasttext | 60 | 0 | 2 | 1 | – | test.sh, test_outputs.py |
| video-processing | 60 | 0 | 0 | 0 | – |  |
| winning-avg-corewars | 60 | 0 | 0 | 0 | – |  |
| write-compressor | 15 | 0 | 5 | 0 | 0 / 24 |  |

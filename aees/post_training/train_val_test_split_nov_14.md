# Train / test / validation split, 2026-11-14 (final)

Decided 2026-11-14 by the user and **frozen**: no task moves between sets without the user's approval, recorded in the change log below. Replaces `state/tb21_selected_tasks.txt` (old train), `tb21_test20_tasks.txt` (old test), `tb21_val8_tasks.txt` (old validation) and `tb21_train20_l1114.txt`. The old sets were not matched: Qwen3.6-27B (Tmax settings) passed 46% of the old train set and 91% of the old test set.

**Task lists** (`aees/harbor/state/`): `tb21_split1114_train.txt` (**20**), `tb21_split1114_test.txt` (**20**), `tb21_split1114_val.txt` (**8**).

## Success rates per set

Mean of per-task success rates (each task weighted equally), SD across tasks in brackets. Qwen is known for every task.

| Set | Tasks | Qwen3.6-27B (Tmax settings) | Tasks at Qwen 0/5 or 5/5 | Mean agent limit (min) | Types: software / systems / security / science-math / data / ML |
|---|---|---|---|---|---|
| **Train** | 20 | **55.0%** (42) | 12 | 19 | 6 / 3 / 3 / 4 / 3 / 1 |
| **Test** | 20 | **53.0%** (34) | 8 | 21 | 6 / 4 / 2 / 2 / 4 / 2 |
| **Validation** | 8 | **55.0%** (36) | 3 | 22 | 3 / 1 / 0 / 1 / 2 / 1 |

**Balance:** Qwen means differ by at most 2.0 points (55.0 / 53.0 / 55.0).

**Source.** Qwen3.6-27B: full Tmax-aligned TB 2.1 run `tb21full_1112_1454b` (thinking on, temperature 0.7 / top_p 0.95, 65,536 context, 64 turns, 120 s per command, each task's own limits), 5 attempts per task (`../post_training/serving_speed_on_TB2.md` §6).

## Train set (20 tasks)

| Task | Type (TB category) | Qwen: passed / 5 | Qwen | Agent limit (min) |
|---|---|---|---|---|
| cobol-modernization | software (software-engineering) | 5 / 5 | 100% | 15 |
| multi-source-data-merger | data (data-processing) | 5 / 5 | 100% | 15 |
| regex-log | data (data-processing) | 5 / 5 | 100% | 15 |
| polyglot-c-py | software (software-engineering) | 5 / 5 | 100% | 15 |
| constraints-scheduling | systems (personal-assistant) | 5 / 5 | 100% | 20 |
| code-from-image | software (software-engineering) | 5 / 5 | 100% | 20 |
| log-summary-date-ranges | data (data-processing) | 5 / 5 | 100% | 15 |
| vulnerable-secret | security (security) | 4 / 5 | 80% | 15 |
| crack-7z-hash | security (security) | 4 / 5 | 80% | 30 |
| sqlite-with-gcov | systems (system-administration) | 4 / 5 | 80% | 15 |
| custom-memory-heap-crash | software (debugging) | 3 / 5 | 60% | 30 |
| count-dataset-tokens | ML (model-training) | 2 / 5 | 40% | 15 |
| dna-insert | science/math (scientific-computing) | 1 / 5 | 20% | 30 |
| largest-eigenval | science/math (mathematics) | 1 / 5 | 20% | 15 |
| sanitize-git-repo | security (security) | 1 / 5 | 20% | 15 |
| feal-differential-cryptanalysis | science/math (mathematics) | 0 / 5 | 0% | 30 |
| feal-linear-cryptanalysis | science/math (mathematics) | 0 / 5 | 0% | 30 |
| polyglot-rust-c | software (software-engineering) | 0 / 5 | 0% | 15 |
| db-wal-recovery | systems (file-operations) | 0 / 5 | 0% | 15 |
| write-compressor | software (software-engineering) | 0 / 5 | 0% | 15 |

## Test set (20 tasks)

| Task | Type (TB category) | Qwen: passed / 5 | Qwen | Agent limit (min) |
|---|---|---|---|---|
| hf-model-inference | data (data-science) | 5 / 5 | 100% | 15 |
| modernize-scientific-stack | science/math (scientific-computing) | 5 / 5 | 100% | 10 |
| pytorch-model-recovery | ML (model-training) | 5 / 5 | 100% | 15 |
| headless-terminal | software (software-engineering) | 5 / 5 | 100% | 15 |
| financial-document-processor | data (data-processing) | 4 / 5 | 80% | 20 |
| mcmc-sampling-stan | data (data-science) | 4 / 5 | 80% | 30 |
| sqlite-db-truncate | software (debugging) | 3 / 5 | 60% | 15 |
| git-multibranch | systems (system-administration) | 3 / 5 | 60% | 15 |
| large-scale-text-editing | systems (file-operations) | 3 / 5 | 60% | 20 |
| mailman | systems (system-administration) | 3 / 5 | 60% | 30 |
| build-cython-ext | software (debugging) | 3 / 5 | 60% | 15 |
| password-recovery | security (security) | 2 / 5 | 40% | 15 |
| llm-inference-batching-scheduler | ML (machine-learning) | 2 / 5 | 40% | 30 |
| extract-elf | systems (file-operations) | 2 / 5 | 40% | 15 |
| break-filter-js-from-html | security (security) | 2 / 5 | 40% | 20 |
| tune-mjcf | science/math (scientific-computing) | 2 / 5 | 40% | 15 |
| rstan-to-pystan | data (data-science) | 0 / 5 | 0% | 30 |
| schemelike-metacircular-eval | software (software-engineering) | 0 / 5 | 0% | 40 |
| path-tracing | software (software-engineering) | 0 / 5 | 0% | 30 |
| path-tracing-reverse | software (software-engineering) | 0 / 5 | 0% | 30 |

## Validation set (8 tasks)

| Task | Type (TB category) | Qwen: passed / 5 | Qwen | Agent limit (min) |
|---|---|---|---|---|
| pytorch-model-cli | ML (model-training) | 5 / 5 | 100% | 15 |
| build-pmars | software (software-engineering) | 5 / 5 | 100% | 15 |
| nginx-request-logging | systems (system-administration) | 4 / 5 | 80% | 15 |
| fix-ocaml-gc | software (software-engineering) | 3 / 5 | 60% | 60 |
| adaptive-rejection-sampler | science/math (scientific-computing) | 3 / 5 | 60% | 15 |
| cancel-async-tasks | software (software-engineering) | 1 / 5 | 20% | 15 |
| query-optimize | data (data-science) | 1 / 5 | 20% | 15 |
| mteb-retrieve | data (data-science) | 0 / 5 | 0% | 30 |

## How the split was made

- **Pool and draw:** the 66 TB 2.1 tasks with success rates for both models; 200,000 random 20 / 8 / 20 assignments (seed 20261114); kept the one with the closest mean per-task success rates for both models and the most even mix of 6 task types (TB `category` merged: software, systems, security, science/math, data, ML).
- **Near-duplicate tasks stay in one split** (no train/test leakage): feal-differential + feal-linear (train), polyglot-c-py + polyglot-rust-c (train), path-tracing + path-tracing-reverse (test). References: Kapoor & Narayanan 2023 (*Patterns*), Allamanis 2019 (Onward!), Lee et al. 2022 (ACL), scikit-learn GroupShuffleSplit.

## Change log (all approved by the user, 2026-11-14)

- **train:** out train-fasttext, chess-best-move, build-pov-ray; in dna-insert, sanitize-git-repo, write-compressor. No training successes in pilot runs (train-fasttext 0%, chess-best-move 5%) or 30% harness no-reward (build-pov-ray); replacements chosen from the left-out pool to keep the sets matched.
- **test:** out git-leak-recovery, kv-store-grpc, pypi-server, make-mips-interpreter, model-extraction-relu-logits; in financial-document-processor, break-filter-js-from-html, mcmc-sampling-stan, build-cython-ext, tune-mjcf. user-chosen swap-ins (Qwen 1-4/5); removed three Qwen 5/5 and two Qwen 0/5 tasks; balanced on Qwen.

**Left out (21):** build-pov-ray, chess-best-move, circuit-fibsqrt, distribution-search, fix-code-vulnerability, fix-git, git-leak-recovery, kv-store-grpc, make-mips-interpreter, merge-diff-arc-agi-task, model-extraction-relu-logits, openssl-selfsigned-cert, overfull-hbox, portfolio-optimization, prove-plus-comm, pypi-server, regex-chess, reshard-c4-data, sparql-university, train-fasttext, winning-avg-corewars

## Uses

- **Train:** data collection for the Q-function reward model; SFT/RL rollouts. Only train tasks.
- **Validation:** checkpoint selection during training.
- **Test:** base model and final checkpoint only.

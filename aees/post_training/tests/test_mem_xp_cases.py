"""tests/gpu/mem_xp.sh's cases on the laptop: each case's Megatron flags, as configs/h100x8.sh + configs/common.sh build
them from the environment mem_xp.sh sets (TP4 + SP + DP2, a 65,536-token pass), and whether Megatron's uniform
recompute and the chunked logits accept them for Qwen3.6-27B (64 layers, no MTP)."""
import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
XP = (ROOT / "tests" / "gpu" / "mem_xp.sh").read_text()
LAYERS, MAX_LEN = 64, 65536


def cases() -> dict[str, tuple[int, int]]:
    line = re.search(r'^ALL="([^"]+)"', XP, re.M).group(1)
    return {n: (int(rl), int(ch)) for n, rl, ch in (c.split(":") for c in line.split())}


def flags(rl: int, chunk: int) -> list[str]:
    """PERF_ARGS and CLUSTER_ARGS for one case, from the real config scripts (mem_xp.sh's environment for run.sh)."""
    env = {k: v for k, v in os.environ.items() if k not in ("TP", "CP", "MAX_LEN", "GPUS", "MAX_TOKENS_PER_GPU")}
    env.update(TP="4", CP="1", RECOMPUTE_NUM_LAYERS=str(rl), LOGITS_CHUNK=str(chunk))
    out = subprocess.run(["bash", "-c", 'source configs/h100x8.sh; source configs/common.sh 2>/dev/null; '
                          'printf "%s\\n" "${PERF_ARGS[@]}" "${CLUSTER_ARGS[@]}"'],
                         cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout
    return out.splitlines()


def value(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


def test_the_requested_cases_are_there_and_the_earlier_ones_unchanged():
    assert cases() == {"c0": (1, 0), "c1": (2, 0), "c2": (1, 8192), "c3": (2, 8192),
                       "c4": (1, 16384), "c5": (1, 32768), "c6": (4, 0), "c7": (8, 0)}
    assert "for n in c1 c2 c3 c4 c5 c6 c7; do" in XP


@pytest.mark.parametrize("name", ["c0", "c1", "c2", "c4", "c5", "c6", "c7"])
def test_every_case_is_tp4_sp_dp2_at_a_65k_pass(name):
    rl, chunk = cases()[name]
    args = flags(rl, chunk)
    tp, gpus = int(value(args, "--tensor-model-parallel-size")), int(value(args, "--actor-num-gpus-per-node"))
    assert (tp, value(args, "--context-parallel-size"), value(args, "--pipeline-model-parallel-size")) == (4, "1", "1")
    assert gpus // tp == 2                                     # DP2
    assert "--sequence-parallel" in args
    assert value(args, "--max-tokens-per-gpu") == str(MAX_LEN)
    assert value(args, "--log-probs-backend") == "fused"       # what --logits-chunk-size requires
    assert (value(args, "--recompute-granularity"), value(args, "--recompute-method")) == ("full", "uniform")
    assert value(args, "--recompute-num-layers") == str(rl)
    if chunk:
        assert value(args, "--logits-chunk-size") == str(chunk)
    else:
        assert "--logits-chunk-size" not in args


@pytest.mark.parametrize("name", ["c4", "c5", "c6", "c7"])
def test_the_new_cases_fit_the_model(name):
    rl, chunk = cases()[name]
    assert LAYERS % rl == 0                                    # uniform: 64 / rl checkpoints of rl layers each
    assert chunk == 0 or MAX_LEN % chunk == 0                  # the 65,536-token pass in 4 or 2 chunks
    assert {"c4": MAX_LEN // 4, "c5": MAX_LEN // 2}.get(name, 0) == chunk


def test_the_runner_passes_the_case_to_run_sh_and_run_sh_into_the_container():
    assert "RECOMPUTE_NUM_LAYERS=$rl LOGITS_CHUNK=$chunk" in XP and "NODE_PROFILE=h100x8 TP=4 CP=1" in XP
    assert "-e RECOMPUTE_NUM_LAYERS -e LOGITS_CHUNK" in (ROOT / "scripts" / "run.sh").read_text()

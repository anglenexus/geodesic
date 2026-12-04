"""scripts/grpo_run_env.sh on the laptop: the settings file each of the three runs launches from, and the Megatron and
GRPO flags it turns into through configs/h100x8.sh, common.sh and grpo.sh (TP4 + SP + DP2, logits chunk /4, no
context parallel; Run 3's aux reward on thinking and reply)."""
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CLEAR = ("TP", "CP", "LOGITS_CHUNK", "MAX_LEN", "GPUS", "AUX", "AUX_BETA", "AUX_REPLY_ONLY", "INIT_ADAPTER", "INIT_NAME", "Q_TEACHER",
         "RECOMPUTE_NUM_LAYERS", "MAX_TOKENS_PER_GPU", "NUM_ROLLOUT")


def settings(tmp_path, profile: str, **env) -> dict[str, str]:
    base = {k: v for k, v in os.environ.items() if k not in CLEAR}
    r = subprocess.run(["bash", "scripts/grpo_run_env.sh"], cwd=ROOT, capture_output=True, text=True,
                       env={**base, "DATA": str(tmp_path), "RUN": "r", "PROFILE": profile, **env})
    assert r.returncode == 0, r.stderr + r.stdout
    out = {}
    for line in (tmp_path / "ckpt" / "r.env").read_text().splitlines():
        k, v = line.split("=", 1)
        out[k] = v
    return out


def flags(tmp_path, profile: str, **env) -> list[str]:
    """Megatron + GRPO flags from the run's settings file, sourced as grpo_launch.sh and run.sh do."""
    settings(tmp_path, profile, **env)
    base = {k: v for k, v in os.environ.items() if k not in CLEAR}
    script = (f'set -a; source {tmp_path}/ckpt/r.env; set +a; source configs/$NODE_PROFILE.sh; '
              'source configs/common.sh 2>/dev/null; source configs/grpo.sh; '
              'printf "%s\\n" "${PERF_ARGS[@]}" "${CLUSTER_ARGS[@]}" "${GRPO_ARGS[@]}"')
    r = subprocess.run(["bash", "-c", script], cwd=ROOT, capture_output=True, text=True,
                       env={**base, "SAVE_DIR": "/tmp/x"})
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


def value(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


@pytest.mark.parametrize("profile", ["vanilla", "qinit", "aux"])
def test_every_run_is_tp4_sp_dp2_with_logits_chunk_quarter_and_no_context_parallel(tmp_path, profile):
    env = {"AUX_BETA": "0.91"} if profile == "aux" else {}
    s = settings(tmp_path, profile, **env)
    assert (s["NODE_PROFILE"], s["TP"], s["CP"], s["LOGITS_CHUNK"], s["NUM_ROLLOUT"]) == ("h100x8", "4", "1", "16384", "50")
    args = flags(tmp_path, profile, **env)
    assert value(args, "--tensor-model-parallel-size") == "4" and value(args, "--context-parallel-size") == "1"
    assert int(value(args, "--actor-num-gpus-per-node")) // 4 == 2 and "--sequence-parallel" in args
    assert value(args, "--max-tokens-per-gpu") == "65536" and value(args, "--logits-chunk-size") == "16384"
    assert 65536 // 16384 == 4
    assert value(args, "--recompute-num-layers") == "1"


def test_vanilla_starts_from_a_fresh_adapter_and_qinit_from_the_q_function(tmp_path):
    assert "INIT_ADAPTER" not in settings(tmp_path, "vanilla")
    assert settings(tmp_path, "qinit")["INIT_ADAPTER"] == "/root/models/qfunc_h1115"


def test_gen2_grpo_starts_from_the_gen2_sft_adapter_for_20_steps(tmp_path):
    s = settings(tmp_path, "qinit", INIT_NAME="gen2_sft", NUM_ROLLOUT="20")
    assert (s["INIT_ADAPTER"], s["NUM_ROLLOUT"]) == ("/root/models/gen2_sft", "20") and "AUX" not in s


def test_run3_aux_reward_on_thinking_and_reply_with_beta(tmp_path):
    s = settings(tmp_path, "aux", AUX_BETA="0.91")
    assert (s["AUX"], s["AUX_BETA"], s["Q_TEACHER"]) == ("1", "0.91", "qfunc_h1115") and "AUX_REPLY_ONLY" not in s
    args = flags(tmp_path, "aux", AUX_BETA="0.91")
    assert value(args, "--opd-kl-coef") == "0.91" and value(args, "--opd-baseline") == "exact"
    assert value(args, "--opd-teacher-lora-path") == "/root/models/qfunc_h1115"
    assert "--opd-aux-reply-only" not in args and "--opd-think-end-token-id" not in args
    assert "--normalize-advantages" not in args                         # A = G + β·A^Q goes into the loss as is
    assert value(args, "--advantage-estimator") == "grpo"


def test_aux_needs_beta(tmp_path):
    base = {k: v for k, v in os.environ.items() if k not in CLEAR}
    r = subprocess.run(["bash", "scripts/grpo_run_env.sh"], cwd=ROOT, capture_output=True, text=True,
                       env={**base, "DATA": str(tmp_path), "RUN": "r", "PROFILE": "aux"})
    assert r.returncode != 0


@pytest.mark.parametrize("profile", ["vanilla", "qinit", "aux"])
def test_sglang_returns_thinking_apart_from_the_reply(tmp_path, profile):
    """Miles' reasoning parser for --tito-model qwen36 (tito_tokenizer.py: Qwen3 family) so terminus-2 records the
    thinking and parses only the reply; thinking on with preserve_thinking (h100x8 profile)."""
    args = flags(tmp_path, profile, **({"AUX_BETA": "0.91"} if profile == "aux" else {}))
    assert value(args, "--sglang-reasoning-parser") == "qwen3" and value(args, "--tito-model") == "qwen36"
    assert (value(args, "--rollout-temperature"), value(args, "--rollout-top-p")) == ("1.0", "0.95")   # T 1 as in SFT; top_p in SGLang only (configs/grpo.sh)
    assert json.loads(value(args, "--apply-chat-template-kwargs")) == {"enable_thinking": True, "preserve_thinking": True}

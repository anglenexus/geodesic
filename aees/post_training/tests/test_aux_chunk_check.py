"""Run 3's GPU check on the laptop: tests/gpu/aux_chunk_check.sh's cases and flags, grpo/aux_dump_hook.py's dump
(with stand-ins for Miles), and tests/gpu/aux_compare.py's masking rule and case comparison on synthetic dumps."""
import os
import re
import subprocess
import sys
import types
from argparse import Namespace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parent.parent
XP = (ROOT / "tests" / "gpu" / "aux_chunk_check.sh").read_text()
sys.path.insert(0, str(ROOT / "tests" / "gpu"))
import aux_compare  # noqa: E402


def test_cases_are_unchunked_and_quarter_chunks_on_one_group_with_a_65k_trajectory():
    assert re.search(r'^ALL=\$\{CASE_SPECS:-"a0:0 a4:16384"\}', XP, re.M) and "CMP=${CMP:-a4}" in XP
    lengths = [int(x) for x in re.search(r"^LENGTHS=(\S+)", XP, re.M).group(1).split(",")]
    rewards = [float(x) for x in re.search(r"^REWARDS=(\S+)", XP, re.M).group(1).split(",")]
    assert len(lengths) == len(rewards) == 8 and max(lengths) == 65536 and sum(rewards) == 4
    assert "NODE_PROFILE=h100x8 TP=4 CP=1 LOGITS_CHUNK=$chunk AUX=1 AUX_BETA=0.91 Q_TEACHER=qfunc_h1115" in XP
    assert "ROLLOUT_BATCH=1 N_SAMPLES=8 GLOBAL_BATCH=8" in XP
    r = subprocess.run(["bash", "-n", str(ROOT / "tests" / "gpu" / "aux_chunk_check.sh")], capture_output=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("chunk", ["0", "16384"])
def test_case_flags_are_run3s_aux_reward_on_tp4_sp_dp2(chunk):
    keep = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME")}
    env = dict(keep, NODE_PROFILE="h100x8", TP="4", CP="1", LOGITS_CHUNK=chunk, AUX="1", AUX_BETA="0.91",
               Q_TEACHER="qfunc_h1115", SAVE_DIR="/tmp/x", N_SAMPLES="8", ROLLOUT_BATCH="1", GLOBAL_BATCH="8")
    r = subprocess.run(["bash", "-c", 'source configs/h100x8.sh; source configs/common.sh 2>/dev/null; '
                        'source configs/grpo.sh; printf "%s\\n" "${PERF_ARGS[@]}" "${GRPO_ARGS[@]}"'],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    args = r.stdout.splitlines()
    v = lambda f: args[args.index(f) + 1]
    assert (v("--tensor-model-parallel-size"), v("--context-parallel-size"), v("--max-tokens-per-gpu")) == ("4", "1", "65536")
    assert "--sequence-parallel" in args
    assert (v("--opd-kl-coef"), v("--opd-baseline"), v("--opd-teacher-lora-path")) == ("0.91", "exact", "/root/models/qfunc_h1115")
    assert "--opd-aux-reply-only" not in args
    assert ("--logits-chunk-size" in args) == (chunk != "0") and (chunk == "0" or v("--logits-chunk-size") == chunk)


def test_dump_hook_saves_the_first_call_and_restores_the_function(tmp_path, monkeypatch):
    calls = []

    def exact(args, data, adv, student):
        calls.append(1)
        for i, (a, m) in enumerate(zip(adv, data["loss_masks"])):
            adv[i] = a + args.opd_kl_coef * data["aux_q"][i] * torch.as_tensor(m).float()

    opd = types.ModuleType("miles.backends.training_utils.loss.hub.opd")
    opd.apply_opd_exact_to_advantages = exact
    cp = types.ModuleType("miles.backends.training_utils.data.context_parallel")
    cp.get_local_response_loss_masks = lambda tl, rl, masks, fmt, msl: masks
    hub = types.ModuleType("miles.backends.training_utils.loss.hub")
    hub.opd = opd
    for n in ["miles", "miles.backends", "miles.backends.training_utils", "miles.backends.training_utils.loss",
              "miles.backends.training_utils.data"]:
        monkeypatch.setitem(sys.modules, n, types.ModuleType(n))
    monkeypatch.setitem(sys.modules, hub.__name__, hub)
    monkeypatch.setitem(sys.modules, opd.__name__, opd)
    monkeypatch.setitem(sys.modules, cp.__name__, cp)
    grpo = types.ModuleType("grpo")
    grpo.mem_probe = types.SimpleNamespace(before_log_prob=lambda *a: calls.append("probe"))
    monkeypatch.setitem(sys.modules, "grpo", grpo)
    import importlib.util

    spec = importlib.util.spec_from_file_location("aux_dump_hook", ROOT / "grpo" / "aux_dump_hook.py")
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    monkeypatch.setattr(hook.dist, "get_rank", lambda: 3)

    args = Namespace(save=str(tmp_path))
    hook.before_log_prob(args, None, "teacher_")
    hook.before_log_prob(args, None, "")
    assert calls == ["probe", "probe"] and opd.apply_opd_exact_to_advantages is not exact
    data = {"aux_q": [torch.tensor([1.0, 2.0, 3.0])], "loss_masks": [torch.tensor([1, 0, 1])],
            "total_lengths": [5], "response_lengths": [3]}
    adv = [torch.full((3,), 0.5)]
    opd.apply_opd_exact_to_advantages(Namespace(opd_kl_coef=0.91, qkv_format="thd", logits_chunk_size=16384),
                                      data, adv, [torch.zeros(3)])
    assert opd.apply_opd_exact_to_advantages is exact                    # unwrapped after the first step
    d = torch.load(tmp_path / "aux_dump" / "rank3.pt")
    assert d["beta"] == 0.91 and d["logits_chunk_size"] == 16384
    torch.testing.assert_close(d["adv_after"][0], torch.tensor([0.5 + 0.91, 0.5, 0.5 + 2.73]))
    assert aux_compare.masking(d)["max_err_generated"] < 1e-6 and aux_compare.masking(d)["max_delta_other"] == 0


def dump(aq, before, after, mask, beta=0.91):
    return dict(beta=beta, logits_chunk_size=0, aux_q=[aq], adv_before=[before], adv_after=[after], loss_mask=[mask])


def test_masking_flags_an_aux_term_on_terminal_output_and_a_wrong_term_on_generated_tokens():
    aq, before, mask = torch.tensor([1.0, 2.0, 3.0]), torch.zeros(3), torch.tensor([1.0, 0.0, 1.0])
    ok = aux_compare.masking(dump(aq, before, before + 0.91 * aq * mask, mask))
    assert ok == dict(generated_rows=2, other_rows=1, max_err_generated=0.0, max_delta_other=0.0)
    leak = aux_compare.masking(dump(aq, before, before + 0.91 * aq, mask))
    assert leak["max_delta_other"] == pytest.approx(1.82)
    wrong = aux_compare.masking(dump(aq, before, before + 1.31 * aq * mask, mask))
    assert wrong["max_err_generated"] == pytest.approx(0.4 * 3.0)


def test_diff_between_cases():
    d = aux_compare.diff([torch.tensor([1.0, 2.0])], [torch.tensor([1.0, 2.0])])
    assert d["max_abs"] == 0 and d["rel"] == 0 and d["rows"] == 2
    d = aux_compare.diff([torch.tensor([1.0, 2.5])], [torch.tensor([1.0, 2.0])])
    assert d["max_abs"] == pytest.approx(0.5)
    with pytest.raises(AssertionError):
        aux_compare.diff([torch.zeros(2)], [torch.zeros(3)])

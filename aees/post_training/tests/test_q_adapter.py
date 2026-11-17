"""grpo/q_adapter.py: the Q adapter's keys renamed to Miles' layout, nothing else changed."""
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "grpo"))
import q_adapter  # noqa: E402


def test_renames_text_model_keys_and_keeps_tensors(tmp_path):
    t = {"base_model.model.model.layers.3.mlp.gate_proj.lora_A.weight": torch.randn(4, 8),
         "base_model.model.model.layers.3.mlp.gate_proj.lora_B.weight": torch.randn(16, 4),
         "base_model.model.model.layers.15.self_attn.q_proj.lora_A.weight": torch.randn(4, 8)}
    (tmp_path / "src").mkdir()
    save_file(t, tmp_path / "src" / "adapter_model.safetensors")
    (tmp_path / "src" / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 4}))
    assert q_adapter.convert(tmp_path / "src", tmp_path / "out") == 3
    got = load_file(tmp_path / "out" / "adapter_model.safetensors")
    assert set(got) == {k.replace("model.model.layers.", "model.model.language_model.layers.") for k in t}
    for k, v in t.items():
        assert torch.equal(got[k.replace("model.model.layers.", "model.model.language_model.layers.")], v)
    assert json.loads((tmp_path / "out" / "adapter_config.json").read_text()) == {"r": 4, "lora_alpha": 4}
    assert q_adapter.convert(tmp_path / "out", tmp_path / "again") == 3          # already in Miles' layout: unchanged


POLICY = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
# The thinking-on Q-function's adapter_config.json (qfunc_h1115, PEFT 0.21.2), the fields that matter
QFUNC_H1115 = {"r": 64, "lora_alpha": 64, "lora_dropout": 0.0, "peft_type": "LORA", "use_dora": False,
               "use_rslora": False, "rank_pattern": {}, "alpha_pattern": {}, "modules_to_save": None,
               "target_modules": ["up_proj", "down_proj", "o_proj", "q_proj", "gate_proj", "v_proj", "k_proj"]}


def test_policy_scope_is_the_one_in_common_sh():
    common = (Path(__file__).resolve().parent.parent / "configs" / "common.sh").read_text()
    assert "--lora-rank 64 --lora-alpha 64" in common
    assert f"--target-modules {','.join(['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'])}" in common


def test_the_q_function_adapter_has_the_policys_scope():
    q_adapter.check_scope(QFUNC_H1115, 64, 64, POLICY)


def test_scope_mismatches_are_rejected():
    for change in ({"r": 32}, {"lora_alpha": 128}, {"target_modules": ["q_proj", "v_proj"]}, {"use_dora": True},
                   {"rank_pattern": {"q_proj": 8}}, {"modules_to_save": ["lm_head"]}):
        with pytest.raises(ValueError):
            q_adapter.check_scope({**QFUNC_H1115, **change}, 64, 64, POLICY)


def test_rejects_unexpected_keys(tmp_path):
    (tmp_path / "src").mkdir()
    save_file({"base_model.model.lm_head.lora_A.weight": torch.zeros(1)}, tmp_path / "src" / "adapter_model.safetensors")
    (tmp_path / "src" / "adapter_config.json").write_text("{}")
    with pytest.raises(AssertionError):
        q_adapter.convert(tmp_path / "src", tmp_path / "out")

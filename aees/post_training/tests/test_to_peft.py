"""grpo/to_peft.py: Miles' native TP shards back to the PEFT adapter they were sliced from (the slicing below is
Miles' load_lora_adapter_hf: column-parallel B by rows, row-parallel A by columns, the other matrix repeated)."""
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "grpo"))
import q_adapter  # noqa: E402
import to_peft  # noqa: E402

TP, R = 4, 4
# HF module -> (Miles adapter, parameter prefix, out features, in features)
MODULES = {"self_attn.q_proj": ("self_attention.lora_qkv_adapter", "q", 48, 16),
           "self_attn.k_proj": ("self_attention.lora_qkv_adapter", "k", 8, 16),
           "self_attn.v_proj": ("self_attention.lora_qkv_adapter", "v", 8, 16),
           "self_attn.o_proj": ("self_attention.lora_o_adapter", "o", 16, 24),
           "mlp.gate_proj": ("mlp.lora_fc1_adapter", "gate", 32, 16),
           "mlp.up_proj": ("mlp.lora_fc1_adapter", "up", 32, 16),
           "mlp.down_proj": ("mlp.lora_fc2_adapter", "down", 16, 32)}
CONFIG = {"r": 64, "lora_alpha": 64, "target_modules": sorted(to_peft.POLICY), "peft_type": "LORA"}


def hf_adapter():
    """A full-attention layer 3 and a linear-attention layer 0 (MLP adapters only), as in Qwen3.6."""
    t = {}
    for layer in (0, 3):
        for module, (_, _, out, inp) in MODULES.items():
            if layer == 0 and module.startswith("self_attn"):
                continue
            t[f"base_model.model.model.layers.{layer}.{module}.lora_A.weight"] = torch.randn(R, inp).bfloat16()
            t[f"base_model.model.model.layers.{layer}.{module}.lora_B.weight"] = torch.randn(out, R).bfloat16()
    return t


def miles_shards(t):
    shards = [{} for _ in range(TP)]
    for name, a in t.items():
        if not name.endswith("lora_A.weight"):
            continue
        b = t[name.replace("lora_A", "lora_B")]
        layer = name.split(".")[4]
        module = name.split(f"layers.{layer}.")[1].rsplit(".lora_A", 1)[0]
        adapter, prefix, _, _ = MODULES[module]
        key = f"module.module.decoder.layers.{layer}.{adapter}.{prefix}"
        for r in range(TP):
            if module in ("self_attn.o_proj", "mlp.down_proj"):         # row-parallel
                w = a.shape[1] // TP
                shards[r][f"{key}_A"], shards[r][f"{key}_B"] = a[:, r * w:(r + 1) * w].clone(), b.clone()
            else:                                                         # column-parallel
                w = b.shape[0] // TP
                shards[r][f"{key}_A"], shards[r][f"{key}_B"] = a.clone(), b[r * w:(r + 1) * w].clone()
    return shards


def write(tmp_path, shards, replicas=True):
    src = tmp_path / "adapter"
    src.mkdir()
    for r, s in enumerate(shards):
        torch.save(s, src / f"adapter_megatron_rank{r}.pt")
        if replicas:
            torch.save(s, src / f"adapter_megatron_rank{TP + r}.pt")
    (src / "adapter_config.json").write_text(json.dumps({**CONFIG, "format": "megatron_rank_sharded"}))
    (tmp_path / "peft_config.json").write_text(json.dumps(CONFIG))
    return src


def test_shards_convert_back_to_the_adapter_they_were_sliced_from(tmp_path):
    t = hf_adapter()
    src = write(tmp_path, miles_shards(t))
    assert to_peft.convert(src, tmp_path / "peft_config.json", tmp_path / "out", TP) == len(t)
    got = load_file(tmp_path / "out" / "adapter_model.safetensors")
    assert set(got) == set(t)
    for k, v in t.items():
        assert got[k].dtype == torch.bfloat16 and torch.equal(got[k], v), k
    assert json.loads((tmp_path / "out" / "adapter_config.json").read_text()) == CONFIG
    q_adapter.convert(tmp_path / "out", tmp_path / "miles")                # and on into Miles' INIT_ADAPTER layout


def test_repeated_tensors_must_match_across_tp_ranks(tmp_path):
    shards = miles_shards(hf_adapter())
    shards[2]["module.module.decoder.layers.3.self_attention.lora_qkv_adapter.q_A"] += 1
    with pytest.raises(AssertionError, match="differs across TP ranks"):
        to_peft.to_peft(shards)


def test_dp_replica_must_match(tmp_path):
    shards = miles_shards(hf_adapter())
    src = write(tmp_path, shards)
    bad = dict(shards[1])
    bad["module.module.decoder.layers.0.mlp.lora_fc2_adapter.down_B"] = bad["module.module.decoder.layers.0.mlp.lora_fc2_adapter.down_B"] + 1
    torch.save(bad, src / f"adapter_megatron_rank{TP + 1}.pt")
    with pytest.raises(AssertionError, match="DP replica"):
        to_peft.load_shards(src, TP)


def test_unknown_parameters_and_scope_mismatches_are_rejected(tmp_path):
    shards = miles_shards(hf_adapter())
    for s in shards:
        s["module.module.output_layer.lora_A"] = torch.zeros(1)
    with pytest.raises(AssertionError, match="unexpected"):
        to_peft.to_peft(shards)
    src = write(tmp_path, miles_shards(hf_adapter()), replicas=False)
    (tmp_path / "peft_config.json").write_text(json.dumps({**CONFIG, "r": 32}))
    with pytest.raises(ValueError):
        to_peft.convert(src, tmp_path / "peft_config.json", tmp_path / "out", TP)

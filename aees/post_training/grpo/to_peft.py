"""A Miles LoRA checkpoint (iter_<k>/adapter/adapter_megatron_rank<r>.pt, native shards) as a PEFT adapter for the
text model: the format aees/reward's train.py loads, and that grpo/q_adapter.py turns back into Miles' layout.

    python3 grpo/to_peft.py <iter_k/adapter dir> <PEFT adapter_config.json to copy> <out dir> [--tp 4]

The inverse of Miles' load_lora_adapter_hf (lora/native/hf_adapter.py) for the projections the policy trains. A
column-parallel projection (q, k, v, gate, up) splits B by rows across TP ranks and repeats A; a row-parallel one
(o, down) splits A by columns and repeats B (lora/native/spec/attention.py, mlp.py). There is no pipeline parallelism,
so TP rank r is global rank r, and ranks tp..2tp-1 hold the second DP replica. The repeated tensors must be identical
on every TP rank, and a DP replica present on disk must equal its first copy. Tensors keep their saved dtype (bf16:
the weights the policy served).
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from q_adapter import check_scope  # noqa: E402

SHARD = re.compile(r"module\.module\.decoder\.layers\.(\d+)\.(self_attention|mlp)\.lora_\w+_adapter\.(\w+)_([AB])")
# Miles' parameter prefix -> (HF block, HF module, which of A/B is split across TP ranks, along which dim)
PROJ = {"q": ("self_attn", "q_proj", "B", 0), "k": ("self_attn", "k_proj", "B", 0), "v": ("self_attn", "v_proj", "B", 0),
        "o": ("self_attn", "o_proj", "A", 1),
        "gate": ("mlp", "gate_proj", "B", 0), "up": ("mlp", "up_proj", "B", 0), "down": ("mlp", "down_proj", "A", 1)}
BLOCK = {"self_attention": "self_attn", "mlp": "mlp"}
POLICY = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def load_shards(src: Path, tp: int) -> list[dict]:
    shards = [torch.load(src / f"adapter_megatron_rank{r}.pt", map_location="cpu", weights_only=True) for r in range(tp)]
    for r in range(tp):                                   # the second DP replica, where it was copied too
        replica = src / f"adapter_megatron_rank{tp + r}.pt"
        if replica.exists():
            other = torch.load(replica, map_location="cpu", weights_only=True)
            assert other.keys() == shards[r].keys() and all(torch.equal(other[k], shards[r][k]) for k in other), \
                f"DP replica rank {tp + r} differs from rank {r}"
    assert all(s.keys() == shards[0].keys() for s in shards), "TP ranks hold different parameters"
    return shards


def to_peft(shards: list[dict]) -> dict[str, torch.Tensor]:
    out = {}
    for key in shards[0]:
        m = SHARD.fullmatch(key)
        assert m and m.group(3) in PROJ, f"unexpected adapter parameter {key}"
        layer, block, prefix, ab = m.groups()
        hf_block, module, split, dim = PROJ[prefix]
        assert BLOCK[block] == hf_block, key
        parts = [s[key] for s in shards]
        if ab == split:
            full = torch.cat(parts, dim=dim)
        else:
            assert all(torch.equal(p, parts[0]) for p in parts[1:]), f"{key} differs across TP ranks"
            full = parts[0]
        out[f"base_model.model.model.layers.{layer}.{hf_block}.{module}.lora_{ab}.weight"] = full.contiguous()
    return out


def convert(src: Path, config: Path, out: Path, tp: int) -> int:
    miles = json.loads((src / "adapter_config.json").read_text())
    check_scope(miles, 64, 64, POLICY)
    peft = json.loads(config.read_text())
    check_scope(peft, miles["r"], miles["lora_alpha"], set(miles["target_modules"]))
    tensors = to_peft(load_shards(src, tp))
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, out / "adapter_model.safetensors", metadata={"format": "pt"})
    shutil.copy(config, out / "adapter_config.json")
    return len(tensors)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("config", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--tp", type=int, default=4)
    a = p.parse_args()
    print(f"TO_PEFT_OK tensors={convert(a.src, a.config, a.out, a.tp)}")

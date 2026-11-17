"""The Q-function's PEFT adapter in the key layout Miles' native LoRA loads (--opd-teacher-lora-path).

    python3 grpo/q_adapter.py <PEFT adapter dir> <out dir>

PEFT on the text model (aees/reward: Qwen3_5ForCausalLM) names modules base_model.model.model.layers.N...; Miles
(lora/native/hf_adapter.py) expects the image-text checkpoint's names, model.language_model.layers.N... after it
strips base_model.model. Only that prefix changes; tensors and adapter_config.json are copied as they are.
"""
import json
import shutil
import sys
from pathlib import Path

from safetensors.torch import load_file, save_file

TEXT, MILES = "base_model.model.model.layers.", "base_model.model.model.language_model.layers."


def convert(src: Path, out: Path) -> int:
    tensors = load_file(src / "adapter_model.safetensors")
    assert all(k.startswith((TEXT, MILES)) for k in tensors), [k for k in tensors if not k.startswith((TEXT, MILES))][:3]
    renamed = {(MILES + k[len(TEXT):] if k.startswith(TEXT) else k): v for k, v in tensors.items()}
    assert len(renamed) == len(tensors)
    out.mkdir(parents=True, exist_ok=True)
    save_file(renamed, out / "adapter_model.safetensors", metadata={"format": "pt"})
    shutil.copy(src / "adapter_config.json", out / "adapter_config.json")
    return len(renamed)


def check_scope(config: dict, rank: int, alpha: int, targets: set[str]) -> None:
    """The adapter has the policy's shape (configs/common.sh LORA_ARGS), so it can be swapped into the policy's
    adapters as the teacher (--opd-teacher-lora-path) or start the policy (INIT_ADAPTER): same rank, alpha and target
    modules, plain LoRA (no DoRA, rsLoRA, per-module ranks or extra trained modules)."""
    got = (config.get("r"), config.get("lora_alpha"), set(config.get("target_modules") or ()))
    if got != (rank, alpha, targets):
        raise ValueError(f"adapter (r, alpha, targets) = {got}, policy = {(rank, alpha, targets)}")
    extras = {k: config.get(k) for k in ("use_dora", "use_rslora", "rank_pattern", "alpha_pattern", "modules_to_save")
              if config.get(k)}
    if extras:
        raise ValueError(f"adapter is not plain LoRA: {extras}")


if __name__ == "__main__":
    # Rank, alpha and targets of the policy (configs/common.sh): r 64, alpha 64, q,k,v,o,gate,up,down.
    check_scope(json.loads((Path(sys.argv[1]) / "adapter_config.json").read_text()), 64, 64,
                {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"})
    print(f"Q_ADAPTER_OK tensors={convert(Path(sys.argv[1]), Path(sys.argv[2]))}")

"""grpo/run_state.py: sealing checkpoints, choosing the one to resume from, naming the weights a rollout runs with,
refusing a changed run, and the --load view."""
import json
import zipfile
from pathlib import Path

import pytest

from grpo import run_state


def shard(path: Path, payload: bytes = b"x" * 1000):
    with zipfile.ZipFile(path, "w") as z:                 # a torch.save file is a zip archive
        z.writestr("archive/data.pkl", payload)


def make_ckpt(save: Path, k: int, world: int = 2, payload: bytes = b"w" * 1000, rollout: bool = True) -> Path:
    d = run_state.iter_dir(save, k)
    d.mkdir(parents=True, exist_ok=True)
    (d / "adapter_config.json").write_text(json.dumps({"r": 64}))
    for r in range(world):
        shard(d / f"adapter_megatron_rank{r}.pt", payload + bytes([r]))
        shard(d / f"training_state_rank{r}.pt", payload[::-1] + bytes([r]))
    if rollout:
        (run_state.rollout_dir(save, k) / "data_source").mkdir(parents=True, exist_ok=True)
        (run_state.rollout_dir(save, k) / "data_source" / "state.pt").write_bytes(b"cursor%d" % k)
    return d


def truncate(path: Path):
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])


def test_seal_whole_checkpoint_writes_complete_once(tmp_path):
    d = make_ckpt(tmp_path, 3)
    rec = run_state.seal(tmp_path, 3, world_size=2)
    assert rec["iteration"] == 3
    assert set(rec["files"]) == {"adapter_config.json", "adapter_megatron_rank0.pt", "adapter_megatron_rank1.pt",
                                 "training_state_rank0.pt", "training_state_rank1.pt"}
    assert json.loads((d / run_state.COMPLETE).read_text()) == rec
    assert run_state.seal(tmp_path, 3, world_size=2) == rec          # idempotent, not recomputed


@pytest.mark.parametrize("damage", ["truncated adapter", "truncated state", "missing rank", "no rollout state",
                                    "wrong world size"])
def test_seal_refuses_a_torn_checkpoint(tmp_path, damage):
    d = make_ckpt(tmp_path, 5, rollout=damage != "no rollout state")
    world = 2
    if damage == "truncated adapter":
        truncate(d / "adapter_megatron_rank1.pt")
    elif damage == "truncated state":
        truncate(d / "training_state_rank0.pt")
    elif damage == "missing rank":
        (d / "adapter_megatron_rank1.pt").unlink()
    elif damage == "wrong world size":
        world = 4
    assert run_state.check(tmp_path, 5, world) is not None
    assert run_state.seal(tmp_path, 5, world) is None
    assert not (d / run_state.COMPLETE).exists()


def test_latest_sealed_skips_a_checkpoint_torn_by_preemption(tmp_path):
    for k in (1, 2, 3):
        make_ckpt(tmp_path, k)
    truncate(run_state.iter_dir(tmp_path, 3) / "training_state_rank1.pt")   # killed during save 3
    assert run_state.latest_sealed(tmp_path, 2) == 2
    assert run_state.latest_sealed(tmp_path / "nothing", 2) is None


def test_weights_id_names_the_checkpoint_before_the_rollout(tmp_path):
    make_ckpt(tmp_path, 4)
    a = run_state.weights_id(tmp_path, 5, 2)
    assert a.startswith("ckpt:") and a == run_state.weights_id(tmp_path, 5, 2)
    assert run_state.weights_id(tmp_path, 6, 2) is None                      # checkpoint 5 does not exist
    # checkpoint 4 written again with other weights (a retrained step): another id
    import shutil
    shutil.rmtree(run_state.iter_dir(tmp_path, 4).parent)
    make_ckpt(tmp_path, 4, payload=b"v" * 1000)
    assert run_state.weights_id(tmp_path, 5, 2) not in (None, a)
    assert run_state.weights_id(tmp_path, 0, 2, init="fp1") == run_state.weights_id(tmp_path, 0, 2, init="fp1")
    assert run_state.weights_id(tmp_path, 0, 2, init="fp1") != run_state.weights_id(tmp_path, 0, 2, init="fp2")


ARGS = ["--lr", "1e-5", "--num-rollout", "50", "--lora-adapter-path", "/c/iter_3/adapter", "--save-interval", "1",
        "--load", "/m/base", "--no-load-optim", "--rollout-batch-size", "20"]


def test_fingerprint_ignores_resume_flags_and_catches_real_changes(tmp_path):
    data = tmp_path / "prompts.jsonl"
    data.write_text('{"prompt": "a"}\n')
    save = tmp_path / "run"
    fp = run_state.fingerprint(ARGS, [data])
    assert run_state.check_fingerprint(save, fp, resume=False) is None
    resumed = ["--lr", "1e-5", "--num-rollout", "100", "--lora-adapter-path", "/c/iter_9/adapter", "--save-interval",
               "5", "--load", "/c/run/load_view", "--rollout-batch-size", "20"]
    assert run_state.check_fingerprint(save, run_state.fingerprint(resumed, [data]), resume=True) is None
    changed = [a if a != "1e-5" else "2e-5" for a in resumed]
    assert "args" in run_state.check_fingerprint(save, run_state.fingerprint(changed, [data]), resume=True)
    data.write_text('{"prompt": "b"}\n')
    assert "data" in run_state.check_fingerprint(save, run_state.fingerprint(resumed, [data]), resume=True)
    assert "missing" in run_state.check_fingerprint(tmp_path / "other", fp, resume=True)


def test_fingerprint_cli_refuses_with_exit_3(tmp_path, capsys):
    data, args = tmp_path / "p.jsonl", tmp_path / "a.txt"
    data.write_text("x\n")
    args.write_text("\n".join(ARGS))
    save = tmp_path / "run"
    assert run_state.main(["fingerprint", "--save-dir", str(save), "--args-file", str(args), "--data", str(data)]) == 0
    args.write_text("\n".join(ARGS + ["--eps-clip", "0.3"]))
    assert run_state.main(["fingerprint", "--save-dir", str(save), "--args-file", str(args), "--data", str(data),
                           "--resume"]) == 3
    assert "refusing to resume" in capsys.readouterr().err


def test_latest_cli(tmp_path, capsys):
    run_state.main(["latest", "--save-dir", str(tmp_path)])
    make_ckpt(tmp_path, 7)
    run_state.main(["latest", "--save-dir", str(tmp_path)])
    assert capsys.readouterr().out.split() == ["-1", "7"]


def test_load_view_reads_base_weights_and_the_runs_rollout_state(tmp_path):
    base = tmp_path / "Qwen_torch_dist"
    (base / "release").mkdir(parents=True)
    (base / "latest_checkpointed_iteration.txt").write_text("release")
    save = tmp_path / "ckpt" / "run"
    make_ckpt(save, 2)
    view = run_state.load_view(base, save)
    assert (view / "latest_checkpointed_iteration.txt").read_text() == "release"
    assert (view / "release").resolve() == (base / "release").resolve()
    assert (view / "rollout" / "2" / "data_source" / "state.pt").read_bytes() == b"cursor2"
    assert run_state.load_view(base, save) == view                       # again: links replaced, no error

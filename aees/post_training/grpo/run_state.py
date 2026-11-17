"""Checkpoint state of a GRPO run on a preemptible node: seal finished checkpoints, pick the one to resume from, and
refuse to resume a run whose config or data changed (aux_reward_post_train_cost_roi.md, E4).

Miles saves the LoRA adapter, Adam and the step under SAVE_DIR/iter_<k>/adapter/ (one adapter_megatron_rank<r>.pt and
one training_state_rank<r>.pt per trainer rank) and the rollout side (data cursor) under SAVE_DIR/rollout/<k>/, rollout
side first. Neither writes a completion marker, and torch.save is not atomic, so a preemption during a save leaves a
directory that looks complete. seal() checks every shard (a torch.save file is a zip; a truncated one has no central
directory), then writes COMPLETE.json with the shards' sha256 atomically. Only sealed checkpoints are resumed from, and
the sealed contents identify the weights a rollout ran with (weights_id), which the rollout journal keys on.

Standard library only: runs on the host, in the Miles container and on the laptop.

  python3 grpo/run_state.py latest --save-dir /data/ckpt/<run> [--world-size 8]      # prints k, or -1
  python3 grpo/run_state.py seal --save-dir /data/ckpt/<run> --iteration k
  python3 grpo/run_state.py fingerprint --save-dir /data/ckpt/<run> --args-file a.txt --data p.jsonl [--resume]
  python3 grpo/run_state.py load-view --base /root/models/X_torch_dist --save-dir /root/ckpt/<run>
"""
import argparse
import hashlib
import json
import os
import re
import sys
import zipfile
from pathlib import Path

COMPLETE = "COMPLETE.json"
FINGERPRINT = "fingerprint.json"
ITER = re.compile(r"iter_(\d{7})$")
# Flags that may change between a run and its resume without changing what it trains: where it resumes from, how
# many steps in total, how often it saves, and whether Adam is loaded (common.sh drops --no-load-optim on resume).
VOLATILE = {"--lora-adapter-path": 1, "--num-rollout": 1, "--save-interval": 1, "--load": 1, "--no-load-optim": 0}


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    dfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def iter_dir(save_dir: Path, k: int) -> Path:
    return Path(save_dir) / f"iter_{k:07d}" / "adapter"


def rollout_dir(save_dir: Path, k: int) -> Path:
    return Path(save_dir) / "rollout" / str(k)


def iterations(save_dir: Path) -> list[int]:
    return sorted(int(m.group(1)) for p in Path(save_dir).glob("iter_*") if (m := ITER.search(p.name)))


def _shard_ok(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as z:                 # reads the central directory at the end of the file
            return len(z.namelist()) > 0
    except (zipfile.BadZipFile, OSError):
        return False


def check(save_dir: Path, k: int, world_size: int | None = None) -> str | None:
    """None if checkpoint k is whole, else what is wrong with it."""
    d = iter_dir(save_dir, k)
    if not d.is_dir():
        return f"{d} missing"
    if not rollout_dir(save_dir, k).is_dir():
        return f"rollout state {rollout_dir(save_dir, k)} missing"
    if not (d / "adapter_config.json").is_file():
        return "adapter_config.json missing"
    ranks = sorted(int(p.stem.rsplit("rank", 1)[1]) for p in d.glob("adapter_megatron_rank*.pt"))
    n = world_size if world_size else len(ranks)
    if n == 0 or ranks != list(range(n)):
        return f"adapter shards for ranks {ranks}, expected 0..{n - 1}"
    for r in range(n):
        for name in (f"adapter_megatron_rank{r}.pt", f"training_state_rank{r}.pt"):
            if not _shard_ok(d / name):
                return f"{name} missing or truncated"
    return None


def seal(save_dir: Path, k: int, world_size: int | None = None) -> dict | None:
    """COMPLETE.json for checkpoint k (written now if the checkpoint is whole); None if it isn't whole."""
    d = iter_dir(save_dir, k)
    if (d / COMPLETE).is_file():
        return json.loads((d / COMPLETE).read_text())
    if check(save_dir, k, world_size) is not None:
        return None
    files = sorted(p.name for p in d.iterdir() if p.is_file() and not p.name.startswith("."))
    record = {"iteration": k, "files": {name: sha256_file(d / name) for name in files}}
    atomic_write(d / COMPLETE, json.dumps(record, indent=1, sort_keys=True))
    return record


def latest_sealed(save_dir: Path, world_size: int | None = None) -> int | None:
    """The newest checkpoint that is whole (sealing it if needed); None if there is none."""
    for k in reversed(iterations(save_dir)):
        if seal(save_dir, k, world_size) is not None:
            return k
    return None


def weights_id(save_dir: Path, rollout_id: int, world_size: int | None = None, init: str = "") -> str | None:
    """What identifies the weights rollout rollout_id runs with: the sealed checkpoint rollout_id - 1, or for the
    first rollout the initial weights (init: the run's fingerprint, which names the base and any INIT_ADAPTER).
    None if the checkpoint before it is not sealed: that rollout's journal can't be reused."""
    if rollout_id == 0:
        return "init:" + hashlib.sha256(init.encode()).hexdigest()
    record = seal(save_dir, rollout_id - 1, world_size)
    if record is None:
        return None
    return "ckpt:" + hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def normalize_args(argv: list[str]) -> list[str]:
    out, skip = [], 0
    for a in argv:
        if skip:
            skip -= 1
            continue
        if a in VOLATILE:
            skip = VOLATILE[a]
            continue
        out.append(a)
    return out


def fingerprint(argv: list[str], data_files: list[Path]) -> dict:
    return {"args": hashlib.sha256("\0".join(normalize_args(argv)).encode()).hexdigest(),
            "data": {Path(p).name: sha256_file(Path(p)) for p in data_files}}


def check_fingerprint(save_dir: Path, fp: dict, resume: bool) -> str | None:
    """Fresh start: record fp. Resume: None if it matches the recorded one, else why not."""
    path = Path(save_dir) / FINGERPRINT
    if not resume:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        atomic_write(path, json.dumps(fp, indent=1, sort_keys=True))
        return None
    if not path.is_file():
        return f"{path} missing: not a run started with this code, so nothing to check the resume against"
    old = json.loads(path.read_text())
    diffs = [k for k in sorted(set(old) | set(fp)) if old.get(k) != fp.get(k)]
    return f"run changed since it started: {', '.join(diffs)} differ" if diffs else None


def load_view(base: Path, save_dir: Path, view: Path | None = None) -> Path:
    """A --load directory that reads the base weights from `base` and the rollout state from `save_dir`.

    On resume Miles reloads the data cursor from <--load>/rollout/<k>, but --load is the base torch_dist checkpoint
    (native LoRA loads the base from there), so that directory would not exist. The view links every entry of base and
    adds rollout -> save_dir/rollout."""
    view = Path(view or Path(save_dir) / "load_view")
    view.mkdir(parents=True, exist_ok=True)
    for entry in Path(base).iterdir():
        if entry.name == "rollout":
            continue
        link = view / entry.name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(entry.resolve())
    link = view / "rollout"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to((Path(save_dir) / "rollout").resolve())
    return view


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("latest", "seal", "fingerprint", "load-view"):
        s = sub.add_parser(name)
        s.add_argument("--save-dir", type=Path, required=True)
        s.add_argument("--world-size", type=int, default=int(os.environ.get("ACTOR_WORLD_SIZE", 0)) or None)
        if name == "seal":
            s.add_argument("--iteration", type=int, required=True)
        if name == "fingerprint":
            s.add_argument("--args-file", type=Path, required=True, help="the Miles command line, one arg per line")
            s.add_argument("--data", type=Path, nargs="+", required=True)
            s.add_argument("--resume", action="store_true")
        if name == "load-view":
            s.add_argument("--base", type=Path, required=True)
    a = p.parse_args(argv)
    if a.cmd == "latest":
        k = latest_sealed(a.save_dir, a.world_size)
        print(-1 if k is None else k)
    elif a.cmd == "seal":
        record = seal(a.save_dir, a.iteration, a.world_size)
        if record is None:
            print(f"not sealed: {check(a.save_dir, a.iteration, a.world_size)}", file=sys.stderr)
            return 1
        print(json.dumps(record))
    elif a.cmd == "fingerprint":
        fp = fingerprint(a.args_file.read_text().splitlines(), a.data)
        problem = check_fingerprint(a.save_dir, fp, a.resume)
        if problem:
            print(f"refusing to resume: {problem}", file=sys.stderr)
            return 3
        print(json.dumps(fp))
    elif a.cmd == "load-view":
        print(load_view(a.base, a.save_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())

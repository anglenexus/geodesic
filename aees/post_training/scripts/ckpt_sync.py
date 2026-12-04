#!/usr/bin/env python3
"""On the GPU node, next to a GRPO run: seal each finished checkpoint, upload it to S3 in the background, mark it
S3_COMPLETE once every file is verified there, and keep only the newest few on the local disk
(aux_reward_post_train_cost_roi.md, E4).

Training never waits for S3: Miles saves to the local disk every step (SAVE_INTERVAL=1), and this loop copies what is
sealed. A node that comes back after a preemption resumes from its own disk; a replacement node resumes from the
newest checkpoint marked S3_COMPLETE (--restore). Upload layout under <dest>/<run>/:
  iter_<k>/adapter/...        the checkpoint (adapter shards, training state, COMPLETE.json)
  rollout/<k>/...             Miles' rollout side (data cursor)
  fingerprint.json            the run's config and data fingerprint (run_state.py)
  journal/rollout_<k>.bin     rollout k's journal (grpo/journal.py) once iter_<k> is verified: every trial's sample,
                              the exact token stream with thinking, loss mask and log-probs (next generation's SFT data)
  iter_<k>/S3_COMPLETE        written last: the COMPLETE.json the upload was verified against

  python3 scripts/ckpt_sync.py --save-dir /data/ckpt/<run> --dest s3://aees-grpo-backups-611728564241 --run <run>
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from grpo import run_state  # noqa: E402
from grpo.journal import TRAINED  # noqa: E402

DONE = "uploaded.json"                                  # local record of the iterations verified in S3
MARKER = "S3_COMPLETE"


def remote_sizes(s3, key: str) -> dict[str, int]:
    """S3's files under key without the S3_COMPLETE marker: a checkpoint rerun under the same number (a discarded
    step) finds the old one's marker there, which this account can't delete; the verified upload rewrites it."""
    return {n: v for n, v in s3.sizes(key).items() if n != MARKER}


class S3:
    """aws CLI. Tests replace this class with one writing to a directory."""

    def __init__(self, dest: str):
        self.dest = dest.rstrip("/")

    def _run(self, *a, timeout=3600, stdin=None):
        return subprocess.run(["aws", "s3", *a], capture_output=True, text=True, timeout=timeout, input=stdin)

    def upload_dir(self, local: Path, key: str) -> bool:
        return self._run("cp", "--recursive", "--only-show-errors", str(local), f"{self.dest}/{key}").returncode == 0

    def upload_file(self, local: Path, key: str) -> bool:
        return self._run("cp", "--only-show-errors", str(local), f"{self.dest}/{key}").returncode == 0

    def sizes(self, key: str) -> dict[str, int]:
        r = self._run("ls", "--recursive", f"{self.dest}/{key}/", timeout=600)
        out = {}
        prefix = self.dest.split("/", 3)[3] + "/" + key + "/" if self.dest.count("/") >= 3 else key + "/"
        for line in r.stdout.splitlines():
            parts = line.split(None, 3)
            if len(parts) == 4:
                out[parts[3][len(prefix):] if parts[3].startswith(prefix) else parts[3]] = int(parts[2])
        return out

    def put_text(self, key: str, text: str) -> bool:
        return self._run("cp", "-", f"{self.dest}/{key}", stdin=text).returncode == 0

    def get_text(self, key: str) -> str | None:
        r = self._run("cp", f"{self.dest}/{key}", "-", timeout=600)
        return r.stdout if r.returncode == 0 else None

    def download_dir(self, key: str, local: Path) -> bool:
        return self._run("cp", "--recursive", "--only-show-errors", f"{self.dest}/{key}", str(local)).returncode == 0

    def download_file(self, key: str, local: Path) -> bool:
        return self._run("cp", "--only-show-errors", f"{self.dest}/{key}", str(local)).returncode == 0

    def complete_iterations(self, run: str) -> list[int]:
        """Iterations of the run whose S3_COMPLETE marker exists."""
        r = self._run("ls", "--recursive", f"{self.dest}/{run}/", timeout=600)
        out = []
        for line in r.stdout.splitlines():
            name = line.rsplit(None, 1)[-1]
            if name.endswith("/S3_COMPLETE") and (m := run_state.ITER.search(name.rsplit("/", 2)[-2])):
                out.append(int(m.group(1)))
        return sorted(out)


def local_sizes(d: Path) -> dict[str, int]:
    return {str(p.relative_to(d)): p.stat().st_size for p in d.rglob("*") if p.is_file()}


def sync_once(save_dir: Path, run: str, s3, keep: int = 3, world_size: int | None = None, log=print) -> list[int]:
    """Upload every sealed checkpoint not yet verified in S3, oldest first; prune the local disk. Returns the
    iterations uploaded this call."""
    save_dir = Path(save_dir)
    done_path = save_dir / DONE
    done = set(json.loads(done_path.read_text())) if done_path.is_file() else set()
    fp = save_dir / run_state.FINGERPRINT
    uploaded = []
    for k in run_state.iterations(save_dir):
        if k in done:
            continue
        record = run_state.seal(save_dir, k, world_size)
        if record is None:
            continue                                     # still being written, or torn by a preemption
        it, ro = save_dir / f"iter_{k:07d}", run_state.rollout_dir(save_dir, k)
        ok = s3.upload_dir(it, f"{run}/iter_{k:07d}") and s3.upload_dir(ro, f"{run}/rollout/{k}")
        if fp.is_file():
            ok = ok and s3.upload_file(fp, f"{run}/{run_state.FINGERPRINT}")
        if (env := save_dir.parent / f"{run}.env").is_file():          # the run's settings, for a replacement node
            ok = ok and s3.upload_file(env, f"{run}/{run}.env")
        ok = ok and remote_sizes(s3, f"{run}/iter_{k:07d}") == local_sizes(it) \
            and remote_sizes(s3, f"{run}/rollout/{k}") == local_sizes(ro)
        if not ok:
            log(f"iter {k}: upload not verified, retrying next pass")
            break                                        # keep S3_COMPLETE markers in order
        s3.put_text(f"{run}/iter_{k:07d}/{MARKER}", json.dumps(record, sort_keys=True))
        done.add(k)
        run_state.atomic_write(done_path, json.dumps(sorted(done)))
        uploaded.append(k)
        log(f"iter {k}: in S3 and verified")
    sealed = [k for k in run_state.iterations(save_dir) if (run_state.iter_dir(save_dir, k) / run_state.COMPLETE).is_file()]
    for k in sealed[:-keep] if keep > 0 else []:
        if k in done:                                    # never delete a checkpoint S3 doesn't have
            shutil.rmtree(save_dir / f"iter_{k:07d}", ignore_errors=True)
            shutil.rmtree(run_state.rollout_dir(save_dir, k), ignore_errors=True)
    return uploaded


JOURNALS_DONE = "journals_uploaded.json"              # local record of the journals verified in S3
_kept: set[Path] = set()                                # journals in S3 this process can't delete (logged once)


def drop_uploaded(p: Path, log=print) -> None:
    """Delete a trained journal that is verified in S3. The trainer's container writes journal/ as root, so this may
    not be allowed: the file then stays on disk (a few hundred MB per run) and the uploads go on."""
    try:
        p.unlink()
    except PermissionError:
        if p not in _kept:
            _kept.add(p)
            log(f"{p.name}: in S3, left on disk (owned by root)")


def sync_journals(save_dir: Path, run: str, s3, log=print) -> list[int]:
    """Upload rollout k's journal once checkpoint k (trained on it) is verified in S3, and check its size there. A
    journal already moved to journal/trained/ (grpo/journal.py prune) is deleted locally after that. Returns the
    rollouts uploaded this call."""
    save_dir = Path(save_dir)
    ckpts = set(json.loads((save_dir / DONE).read_text())) if (save_dir / DONE).is_file() else set()
    done_path = save_dir / JOURNALS_DONE
    done = set(json.loads(done_path.read_text())) if done_path.is_file() else set()
    jdir = save_dir / "journal"
    uploaded = []
    number = lambda p: int(p.name[len("rollout_"):-len(".bin")])
    for p in sorted([*jdir.glob("rollout_*.bin"), *(jdir / TRAINED).glob("rollout_*.bin")], key=number):
        k = number(p)
        if k in done or k not in ckpts:
            if k in done and p.parent.name == TRAINED:
                drop_uploaded(p, log)
            continue
        if not (s3.upload_file(p, f"{run}/journal/{p.name}") and s3.sizes(f"{run}/journal").get(p.name) == p.stat().st_size):
            log(f"journal {k}: upload not verified, retrying next pass")
            continue
        done.add(k)
        run_state.atomic_write(done_path, json.dumps(sorted(done)))
        uploaded.append(k)
        log(f"journal {k}: in S3 and verified")
        if p.parent.name == TRAINED:
            drop_uploaded(p, log)
    return uploaded


def verify(save_dir: Path, k: int, record: dict) -> str | None:
    """None if checkpoint k on the disk has exactly the files and contents of its COMPLETE record."""
    d = run_state.iter_dir(save_dir, k)
    for name, digest in record["files"].items():
        if not (d / name).is_file() or run_state.sha256_file(d / name) != digest:
            return f"{name} differs from its S3_COMPLETE record"
    return None


def restore_latest(save_dir: Path, run: str, s3, log=print) -> int | None:
    """Bring the newest S3_COMPLETE checkpoint (and the run's fingerprint) to save_dir, verified file by file.
    Returns its iteration, or None if S3 has none that verifies."""
    save_dir = Path(save_dir)
    for k in reversed(s3.complete_iterations(run)):
        record = json.loads(s3.get_text(f"{run}/iter_{k:07d}/S3_COMPLETE") or "null")
        if not record:
            continue
        ok = (s3.download_dir(f"{run}/iter_{k:07d}", save_dir / f"iter_{k:07d}")
              and s3.download_dir(f"{run}/rollout/{k}", run_state.rollout_dir(save_dir, k))
              and s3.download_file(f"{run}/{run_state.FINGERPRINT}", save_dir / run_state.FINGERPRINT))
        problem = "download failed" if not ok else verify(save_dir, k, record)
        if problem is None:
            done_path = save_dir / DONE
            done = set(json.loads(done_path.read_text())) if done_path.is_file() else set()
            run_state.atomic_write(done_path, json.dumps(sorted(done | {k})))
            log(f"restored iter {k} from S3")
            return k
        log(f"iter {k}: {problem}; trying the one before")
        # It carries a COMPLETE.json from S3, so left on the disk it would be the one resumed from.
        shutil.rmtree(save_dir / f"iter_{k:07d}", ignore_errors=True)
        shutil.rmtree(run_state.rollout_dir(save_dir, k), ignore_errors=True)
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--save-dir", type=Path, required=True)
    p.add_argument("--dest", default="s3://aees-grpo-backups-611728564241")
    p.add_argument("--run", required=True)
    p.add_argument("--keep", type=int, default=3, help="newest checkpoints kept on the local disk")
    p.add_argument("--world-size", type=int, default=None)
    p.add_argument("--poll", type=float, default=30)
    p.add_argument("--once", action="store_true")
    p.add_argument("--restore", action="store_true", help="download the newest S3_COMPLETE checkpoint, then exit")
    a = p.parse_args(argv)
    s3 = S3(a.dest)
    log = lambda m: print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)
    if a.restore:
        k = restore_latest(a.save_dir, a.run, s3, log)
        print(-1 if k is None else k)
        return 0 if k is not None else 4
    while True:
        try:
            sync_once(a.save_dir, a.run, s3, a.keep, a.world_size, log)
            sync_journals(a.save_dir, a.run, s3, log)
        except Exception as e:                           # one bad pass must not stop the uploads
            log(f"pass failed: {e!r}")
        if a.once:
            return 0
        time.sleep(a.poll)


if __name__ == "__main__":
    sys.exit(main())

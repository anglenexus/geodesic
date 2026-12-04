"""Rollout journal: every finished trial of a GRPO step is kept on disk as it completes, so a step that a preemption
interrupts reruns only the trials that had not finished (aux_reward_post_train_cost_roi.md, E4).

The reused trials are on-policy: a rollout runs with the weights of the checkpoint saved just before it, and the
journal records which (run_state.weights_id). On resume, a journal is reused only when the rollout now starts from
the same sealed checkpoint; otherwise it is set aside and the step reruns in full.

File: SAVE_DIR/journal/rollout_<k>.bin, a header record then one record per trial. Each record is
MAGIC | 8-byte length | sha256(payload) | payload (pickle), appended and fsynced before the trial counts as done.
A preemption can only tear the last record: that one is dropped and the file is cut back before new appends. A bad
checksum anywhere else is corruption: the whole journal is set aside.

A trial that failed for infrastructure reasons (grpo/infra_filter.infra_cause: e.g. the agent server died with the
node mid-trial) is neither journaled nor reused: a resume reruns it, like a trial that never finished. Otherwise a
preemption's casualties would be replayed on every resume and trip infra_filter's outage check (gen 2, step 6).

Miles glue (the generate wrapper and the rollout function) is in grpo/journal_rollout.py; this module has no Miles
imports so the laptop tests run without it.
"""
import hashlib
import json
import logging
import os
import pickle
import struct
import time
import uuid
from collections import Counter
from pathlib import Path

from grpo.infra_filter import infra_cause

logger = logging.getLogger(__name__)

MAGIC = b"AEJ1"
HEAD = struct.Struct(">4sQ32s")                        # magic, payload length, sha256 of the payload
ACTIVE = None                                          # the journal of the rollout in progress (set by RolloutFn)


class JournalCorrupt(Exception):
    pass


def _frame(obj) -> bytes:
    payload = pickle.dumps(obj, protocol=5)
    return HEAD.pack(MAGIC, len(payload), hashlib.sha256(payload).digest()) + payload


def read_records(path: Path) -> tuple[list, int, bool]:
    """(records, bytes of whole records, whether a torn last record was found). Raises JournalCorrupt."""
    data = Path(path).read_bytes()
    records, pos = [], 0
    while pos < len(data):
        if len(data) - pos < HEAD.size:
            return records, pos, True
        magic, n, digest = HEAD.unpack_from(data, pos)
        if magic != MAGIC:
            raise JournalCorrupt(f"{path}: bad record header at byte {pos}")
        end = pos + HEAD.size + n
        if end > len(data):
            return records, pos, True                  # the write the preemption interrupted
        payload = data[pos + HEAD.size:end]
        if hashlib.sha256(payload).digest() != digest:
            raise JournalCorrupt(f"{path}: checksum mismatch in the record at byte {pos}")
        records.append(pickle.loads(payload))
        pos = end
    return records, pos, False


def infra_failure(samples: list[dict]) -> str | None:
    """The infrastructure cause of a finished trial's failure (its samples as dicts), or None if it stands."""
    for d in samples:
        cause = infra_cause(d.get("metadata") or {})
        if cause:
            return cause
    return None


def prompt_key(sample) -> str:
    """What a journaled trial must match besides its index: the prompt and the label (the task)."""
    prompt = sample.prompt if isinstance(sample.prompt, str) else json.dumps(sample.prompt, sort_keys=True)
    return hashlib.sha256(f"{prompt}\0{sample.label}".encode()).hexdigest()


class Journal:
    """The journal of one rollout. weights_id None: written, but never reusable (its weights can't be named)."""

    def __init__(self, directory: Path, rollout_id: int, weights_id: str | None):
        self.directory, self.rollout_id = Path(directory), rollout_id
        self.weights_id = weights_id or f"unsealed:{uuid.uuid4().hex}"
        self.path = self.directory / f"rollout_{rollout_id}.bin"
        self.restored: dict[int, dict] = {}
        self.reused = self.recorded = 0
        self.directory.mkdir(parents=True, exist_ok=True)
        self._open()

    def _set_aside(self, why: str):
        dest = self.path.with_name(f"{self.path.name}.stale-{time.strftime('%Y%m%d_%H%M%S')}-{uuid.uuid4().hex[:6]}")
        os.replace(self.path, dest)
        logger.warning(f"journal {self.path.name} set aside ({why}): {dest.name}")

    def _open(self):
        if self.path.exists():
            try:
                records, good, torn = read_records(self.path)
            except JournalCorrupt as e:
                self._set_aside(str(e))
                records, good, torn = [], 0, False
            header = records[0] if records else None
            if header is not None and header.get("rollout_id") == self.rollout_id \
                    and header.get("weights_id") == self.weights_id and not self.weights_id.startswith("unsealed:"):
                if torn:
                    with open(self.path, "r+b") as f:   # cut the torn record so appends follow whole ones
                        f.truncate(good)
                        f.flush()
                        os.fsync(f.fileno())
                    logger.warning(f"journal {self.path.name}: dropped a torn last record")
                rerun = Counter()
                for r in records[1:]:
                    cause = infra_failure(r["samples"])
                    if cause:
                        rerun[cause] += 1                  # journaled before infra failures were left out
                        self.restored.pop(r["index"], None)
                        continue
                    self.restored[r["index"]] = r
                self._f = open(self.path, "ab")
                logger.info(f"journal {self.path.name}: {len(self.restored)} finished trials reusable"
                            + (f"; rerunning {sum(rerun.values())} infrastructure failures {dict(rerun)}" if rerun else ""))
                return
            if self.path.exists():
                self._set_aside("written with other weights" if header else "no header")
        self._f = open(self.path, "ab")
        self._write({"rollout_id": self.rollout_id, "weights_id": self.weights_id, "created": time.time()})

    def _write(self, obj):
        self._f.write(_frame(obj))
        self._f.flush()
        os.fsync(self._f.fileno())

    def lookup(self, index: int, key: str) -> dict | None:
        r = self.restored.get(index)
        if r is None:
            return None
        if r["key"] != key:
            logger.warning(f"journal {self.path.name}: trial {index} was a different prompt; rerunning it")
            return None
        return r

    def append(self, index: int, key: str, samples: list[dict], is_list: bool):
        self._write({"index": index, "key": key, "samples": samples, "is_list": is_list})
        self.restored[index] = {"index": index, "key": key, "samples": samples, "is_list": is_list}
        self.recorded += 1

    def close(self):
        if not self._f.closed:
            self._f.close()


JOURNAL_STATUSES = ("completed", "truncated", "failed")   # never aborted: those are rerun anyway


async def journaled_generate(input, *, inner, to_dict, from_dict, wrap):
    """Miles generate function around `inner`: a trial already in the active journal is returned from it without
    calling the model or the agent; any other finished trial is appended to the journal before it is returned."""
    journal = ACTIVE
    if journal is None or input.evaluation:
        return await inner(input)
    sample = input.sample
    key = prompt_key(sample)
    hit = journal.lookup(sample.index, key)
    if hit is not None:
        journal.reused += 1
        samples = [from_dict(d) for d in hit["samples"]]
        return wrap(samples=samples if hit["is_list"] else samples[0])
    output = await inner(input)
    out = output.samples
    samples = out if isinstance(out, list) else [out]
    if all(getattr(s.status, "value", s.status) in JOURNAL_STATUSES for s in samples):
        dicts = [to_dict(s) for s in samples]
        if infra_failure(dicts) is None:                   # an infrastructure failure reruns on resume
            journal.append(sample.index, key, dicts, isinstance(out, list))
    return output


TRAINED = "trained"                                    # journals of trained steps, until ckpt_sync has them in S3


def prune(directory: Path, keep_from: int) -> list[Path]:
    """Rollouts before keep_from are trained and saved: move their journals to <directory>/trained/, where
    scripts/ckpt_sync.py uploads them (each is the step's exact token streams, thinking included: training data for
    the next generation) and then deletes them. Set-aside journals were never trained on: deleted."""
    gone = []
    for p in Path(directory).glob("rollout_*.bin*"):
        k = int(p.name.split("_", 1)[1].split(".", 1)[0])
        if k < keep_from:
            if p.name.endswith(".bin"):
                (Path(directory) / TRAINED).mkdir(exist_ok=True)
                os.replace(p, Path(directory) / TRAINED / p.name)
            else:
                p.unlink()
            gone.append(p)
    return gone

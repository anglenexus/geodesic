"""scripts/ckpt_sync.py against a fake S3 (a directory): only sealed checkpoints go up, S3_COMPLETE is written after
verification, the local disk keeps the newest few, and a replacement node restores the newest verified one."""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import ckpt_sync  # noqa: E402

from grpo import run_state  # noqa: E402
from test_run_state import make_ckpt, truncate  # noqa: E402


class FakeS3:
    def __init__(self, root: Path, drop=None):
        self.root, self.drop = root, drop                # drop: a file name the upload silently loses

    def upload_dir(self, local, key):
        dest = self.root / key
        shutil.copytree(local, dest, dirs_exist_ok=True)
        if self.drop:
            for p in dest.rglob(self.drop):
                p.unlink()
        return True

    def upload_file(self, local, key):
        (self.root / key).parent.mkdir(parents=True, exist_ok=True)
        if not (self.drop and Path(key).match(self.drop)):
            shutil.copy(local, self.root / key)
        return True

    def sizes(self, key):
        d = self.root / key
        return {str(p.relative_to(d)): p.stat().st_size for p in d.rglob("*") if p.is_file()} if d.is_dir() else {}

    def put_text(self, key, text):
        (self.root / key).parent.mkdir(parents=True, exist_ok=True)
        (self.root / key).write_text(text)
        return True

    def get_text(self, key):
        return (self.root / key).read_text() if (self.root / key).is_file() else None

    def download_dir(self, key, local):
        shutil.copytree(self.root / key, local, dirs_exist_ok=True)
        return True

    def download_file(self, key, local):
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(self.root / key, local)
        return True

    def complete_iterations(self, run):
        return sorted(int(p.parent.name[5:]) for p in (self.root / run).glob("iter_*/S3_COMPLETE"))


def setup_run(tmp_path, ks=(0, 1, 2)):
    save = tmp_path / "ckpt" / "r1"
    for k in ks:
        make_ckpt(save, k)
    (save / run_state.FINGERPRINT).write_text('{"args": "x"}')
    (tmp_path / "ckpt" / "r1.env").write_text("NUM_ROLLOUT=50\n")
    return save


def test_sealed_checkpoints_go_up_verified_and_in_order(tmp_path):
    save = setup_run(tmp_path)
    truncate(run_state.iter_dir(save, 2) / "adapter_megatron_rank0.pt")       # still being written
    s3 = FakeS3(tmp_path / "s3")
    assert ckpt_sync.sync_once(save, "r1", s3, keep=5) == [0, 1]
    assert s3.complete_iterations("r1") == [0, 1]
    assert json.loads(s3.get_text("r1/iter_0000001/S3_COMPLETE")) == json.loads(
        (run_state.iter_dir(save, 1) / run_state.COMPLETE).read_text())
    assert s3.get_text("r1/r1.env") == "NUM_ROLLOUT=50\n" and s3.get_text("r1/fingerprint.json")
    make_ckpt(save, 2)                                                        # the save finished
    assert ckpt_sync.sync_once(save, "r1", s3, keep=5) == [2]
    assert ckpt_sync.sync_once(save, "r1", s3, keep=5) == []                  # nothing twice


def test_an_unverified_upload_gets_no_marker_and_is_retried(tmp_path):
    save = setup_run(tmp_path, ks=(0,))
    bad = FakeS3(tmp_path / "s3", drop="training_state_rank1.pt")
    logs = []
    assert ckpt_sync.sync_once(save, "r1", bad, log=logs.append) == []
    assert bad.complete_iterations("r1") == [] and "not verified" in logs[0]
    assert ckpt_sync.sync_once(save, "r1", FakeS3(tmp_path / "s3")) == [0]


def test_local_prune_keeps_the_newest_and_never_what_s3_lacks(tmp_path):
    save = setup_run(tmp_path, ks=range(6))
    s3 = FakeS3(tmp_path / "s3", drop="adapter_config.json")                  # every upload fails verification
    ckpt_sync.sync_once(save, "r1", s3, keep=2)
    assert run_state.iterations(save) == list(range(6))                      # nothing deleted
    ckpt_sync.sync_once(save, "r1", FakeS3(tmp_path / "s3"), keep=2)
    assert run_state.iterations(save) == [4, 5]
    assert not run_state.rollout_dir(save, 3).exists() and run_state.rollout_dir(save, 5).exists()


def test_restore_brings_back_the_newest_verified_checkpoint(tmp_path):
    save = setup_run(tmp_path)
    s3 = FakeS3(tmp_path / "s3")
    ckpt_sync.sync_once(save, "r1", s3)
    # S3's copy of iteration 2 was damaged after upload: restore falls back to 1
    (tmp_path / "s3" / "r1" / "iter_0000002" / "adapter" / "training_state_rank0.pt").write_bytes(b"bad")
    new = tmp_path / "newnode" / "r1"
    assert ckpt_sync.restore_latest(new, "r1", s3) == 1
    assert run_state.latest_sealed(new) == 1
    assert (run_state.rollout_dir(new, 1) / "data_source" / "state.pt").read_bytes() == b"cursor1"
    assert (new / run_state.FINGERPRINT).read_text() == '{"args": "x"}'
    assert ckpt_sync.restore_latest(tmp_path / "x", "nope", s3) is None


def test_trained_journals_go_up_after_their_checkpoint_and_leave_the_disk_only_then(tmp_path):
    """Rollout k's journal (exact token streams with thinking: next generation's SFT data) is uploaded once
    checkpoint k is verified; a journal journal.prune moved to trained/ is deleted locally after that."""
    from grpo import journal
    save = setup_run(tmp_path, ks=(0, 1))
    for k in range(3):
        journal.Journal(save / "journal", k, "ckpt:w").close()
    journal.prune(save / "journal", keep_from=1)                             # rollout 0 is trained: to trained/
    s3 = FakeS3(tmp_path / "s3")
    assert ckpt_sync.sync_journals(save, "r1", s3) == []                    # no checkpoint verified yet
    assert ckpt_sync.sync_once(save, "r1", s3, keep=5) == [0, 1]
    assert ckpt_sync.sync_journals(save, "r1", s3) == [0, 1]                 # rollout 2: no checkpoint 2 yet
    assert sorted(s3.sizes("r1/journal")) == ["rollout_0.bin", "rollout_1.bin"]
    assert not (save / "journal" / "trained" / "rollout_0.bin").exists()    # in S3: off the disk
    assert (save / "journal" / "rollout_1.bin").exists()                     # still the live journal: kept
    journal.prune(save / "journal", keep_from=2)
    assert ckpt_sync.sync_journals(save, "r1", s3) == []                    # nothing twice ...
    assert not (save / "journal" / "trained" / "rollout_1.bin").exists()    # ... and the moved copy is cleaned up


def test_an_unverified_journal_upload_is_kept_and_retried(tmp_path):
    from grpo import journal
    save = setup_run(tmp_path, ks=(0,))
    journal.Journal(save / "journal", 0, "ckpt:w").close()
    journal.prune(save / "journal", keep_from=1)
    ckpt_sync.sync_once(save, "r1", FakeS3(tmp_path / "s3"))
    logs = []
    assert ckpt_sync.sync_journals(save, "r1", FakeS3(tmp_path / "s3", drop="rollout_0.bin"), logs.append) == []
    assert "not verified" in logs[0] and (save / "journal" / "trained" / "rollout_0.bin").exists()
    assert ckpt_sync.sync_journals(save, "r1", FakeS3(tmp_path / "s3")) == [0]


def test_a_marker_left_by_a_discarded_checkpoint_of_the_same_number_does_not_block_the_upload(tmp_path):
    """gen 2, 11-20: step 6 was discarded after iter 5 had gone up; this account can't delete S3 objects, so the old
    S3_COMPLETE stayed, and the rerun's iter 5 (and every later one) never verified."""
    save = setup_run(tmp_path, ks=(0, 1))
    s3 = FakeS3(tmp_path / "s3")
    s3.put_text("r1/iter_0000000/S3_COMPLETE", '{"old": true}')
    assert ckpt_sync.sync_once(save, "r1", s3, keep=5) == [0, 1]
    assert json.loads(s3.get_text("r1/iter_0000000/S3_COMPLETE")) != {"old": True}     # rewritten for this upload


def test_a_journal_the_sync_cant_delete_stays_on_disk_and_the_next_ones_still_go_up(tmp_path, monkeypatch):
    from grpo import journal
    save = setup_run(tmp_path, ks=(0, 1))
    for k in range(2):
        journal.Journal(save / "journal", k, "ckpt:w").close()
    journal.prune(save / "journal", keep_from=2)                             # both trained: in trained/
    s3 = FakeS3(tmp_path / "s3")
    ckpt_sync.sync_once(save, "r1", s3, keep=5)
    real = Path.unlink

    def root_owned(self, *a, **kw):
        if self.parent.name == "trained":
            raise PermissionError(13, "Permission denied")
        return real(self, *a, **kw)

    monkeypatch.setattr(Path, "unlink", root_owned)
    logs = []
    assert ckpt_sync.sync_journals(save, "r1", s3, logs.append) == [0, 1]
    assert (save / "journal" / "trained" / "rollout_0.bin").exists() and any("left on disk" in m for m in logs)
    assert ckpt_sync.sync_journals(save, "r1", s3, logs.append) == []        # nothing twice, no new error

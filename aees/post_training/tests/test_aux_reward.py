"""grpo/aux_reward.patch (--opd-baseline exact) on the laptop: the code is rebuilt from the patch itself (the new
module aux_q.py, the added opd.py function), so no Miles checkout is needed. The Megatron passes run in
tests/gpu/aux_q_e2e.sh. Also configs/grpo.sh's AUX switch."""
import os
import re
import subprocess
import threading
from argparse import Namespace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parent.parent
PATCH = (ROOT / "grpo" / "aux_reward.patch").read_text()


def file_diff(path: str) -> str:
    m = re.search(rf"^diff --git a/{re.escape(path)} .*?(?=^diff --git |\Z)", PATCH, re.S | re.M)
    assert m, path
    return m.group(0)


def new_file(path: str) -> str:
    """A file the patch creates: its '+' lines."""
    body = file_diff(path).split("\n@@", 1)[1].split("\n", 1)[1]
    return "\n".join(line[1:] for line in body.splitlines() if line.startswith("+"))


def added_function(path: str, name: str) -> str:
    """One function the patch adds to an existing file (a contiguous run of '+' lines)."""
    added = "\n".join(line[1:] for line in file_diff(path).splitlines() if line.startswith("+") and not line.startswith("+++"))
    m = re.search(rf"^def {name}\(.*?(?=^def |^class |\Z)", added + "\n", re.S | re.M)
    assert m, name
    return m.group(0)


aux_q = type(os)("aux_q")
exec(new_file("miles/backends/megatron_utils/aux_q.py"), aux_q.__dict__)
ns = {"Namespace": Namespace, "torch": torch, "RolloutBatch": dict}
exec(added_function("miles/backends/training_utils/loss/hub/opd.py", "apply_opd_exact_to_advantages"), ns)
exec(added_function("miles/backends/training_utils/loss/hub/opd.py", "aux_reply_mask"), ns)
apply_exact, reply_mask = ns["apply_opd_exact_to_advantages"], ns["aux_reply_mask"]


def test_patch_touches_only_the_expected_files_and_keeps_the_default():
    files = re.findall(r"^diff --git a/(\S+)", PATCH, re.M)
    assert files == ["miles/backends/megatron_utils/actor.py", "miles/backends/megatron_utils/aux_q.py",
                     "miles/backends/megatron_utils/model.py",
                     "miles/backends/training_utils/loss/hub/logit_processors.py",
                     "miles/backends/training_utils/loss/hub/opd.py", "miles/ray/specs/train.py",
                     "miles/utils/arguments.py"]
    args = file_diff("miles/utils/arguments.py")
    assert '+                choices=["student_logp", "exact"],' in args and '+                default="student_logp",' in args
    removed = re.findall(r"^-(?!--)(.*)$", PATCH, re.M)
    assert removed == ['                and trainer_args.opd_type == "megatron",',      # the teacher-model flag
                       '        if args.opd_type == "megatron":'], removed               # -> elif after the LoRA check
    assert '+        elif args.opd_type == "megatron":' in PATCH
    assert "+                and not trainer_args.opd_teacher_lora_path," in PATCH


# --- aux_q.aq_rows: A^Q = Q(s, x) − Σ_a π(a|s)·Q(s, a) ---

def setup(n=6, vocab=11, hidden=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, vocab, generator=g), torch.randn(n, hidden, generator=g),
            torch.randn(vocab, hidden, generator=g), torch.randint(0, vocab, (n,), generator=g))


def test_aq_rows_match_a_direct_computation():
    z_pi, h_q, w, x = setup()
    z_q = (h_q @ w.T).double()
    want = z_q[torch.arange(6), x] - (z_pi.double().softmax(-1) * z_q).sum(-1)
    torch.testing.assert_close(aux_q.aq_rows(z_pi, h_q, w, x).double(), want, rtol=1e-5, atol=1e-5)


def test_hand_example():
    """π = (1/2, 1/4, 1/4), Q = (2, 0, 4): V = Σπ·Q = 2, so A^Q = Q(x) − 2."""
    z_pi = torch.log(torch.tensor([[0.5, 0.25, 0.25]] * 3))
    got = aux_q.aq_rows(z_pi, torch.tensor([[2.0, 0.0, 4.0]] * 3), torch.eye(3), torch.tensor([0, 1, 2]))
    torch.testing.assert_close(got, torch.tensor([0.0, -2.0, 2.0]))


def test_level_free_zero_mean_under_pi_and_matches_the_offline_definition():
    """A per-row constant added to Q cancels; Σ_x π(x)·A^Q(x) = 0; and A^Q = log p_Q(x) − Σ π·log p_Q (the form
    aees/reward/qfunc/aq.py computes offline)."""
    z_pi, h_q, w, x = setup()
    w1, shift = torch.cat([w, torch.ones(11, 1)], 1), torch.tensor([[0.0], [5.0], [-3.0], [40.0], [1.0], [2.0]])
    base = aux_q.aq_rows(z_pi, torch.cat([h_q, torch.zeros(6, 1)], 1), w1, x)
    torch.testing.assert_close(aux_q.aq_rows(z_pi, torch.cat([h_q, shift], 1), w1, x), base, rtol=1e-4, atol=1e-4)
    pi = z_pi.double().softmax(-1)
    every = torch.stack([aux_q.aq_rows(z_pi, h_q, w, torch.full((6,), v)) for v in range(11)], -1).double()
    torch.testing.assert_close((pi * every).sum(-1), torch.zeros(6, dtype=torch.float64), rtol=0, atol=1e-5)
    logp_q = (h_q @ w.T).double().log_softmax(-1)
    torch.testing.assert_close(base.double(), logp_q[torch.arange(6), x] - (pi * logp_q).sum(-1), rtol=1e-5, atol=1e-5)


def test_temperature_scales_pi_not_q_and_padded_vocab_is_dropped():
    z_pi, h_q, w, x = setup()
    z_q = (h_q @ w.T).double()
    hot = z_q[torch.arange(6), x] - ((z_pi.double() / 0.7).softmax(-1) * z_q).sum(-1)
    torch.testing.assert_close(aux_q.aq_rows(z_pi, h_q, w, x, temperature=0.7).double(), hot, rtol=1e-5, atol=1e-5)
    # Megatron pads the vocab: logits beyond args.vocab_size must not enter π or V
    padded_pi, padded_w = torch.cat([z_pi, torch.zeros(6, 5)], 1), torch.cat([w, torch.zeros(5, 5)], 0)
    torch.testing.assert_close(aux_q.aq_rows(padded_pi, h_q, padded_w, x, vocab=11), aux_q.aq_rows(z_pi, h_q, w, x))


@pytest.mark.parametrize("chunk", [1, 4, 1000])
def test_chunking_and_empty(chunk):
    z_pi, h_q, w, x = setup()
    torch.testing.assert_close(aux_q.aq_rows(z_pi, h_q, w, x, chunk=chunk), aux_q.aq_rows(z_pi, h_q, w, x))
    assert aux_q.aq_rows(z_pi[:0], h_q[:0], w, x[:0]).shape == (0,)


# --- tensor parallel: vocabulary split over ranks, reductions over the group (an all-reduce stand-in per thread) ---

class FakeGroup:
    """All-reduce across `n` threads, one per rank: every rank waits for all, then gets the sum or the max."""

    def __init__(self, n):
        self.n, self.barrier, self.slots = n, threading.Barrier(n), [None] * n

    def reduce_for(self, rank):
        def reduce(t, op):
            self.slots[rank] = t.clone()
            self.barrier.wait()
            stacked = torch.stack(self.slots)
            out = stacked.amax(0) if op == "max" else stacked.sum(0)
            self.barrier.wait()
            return out
        return reduce


def sharded(z_pi, h_q, w, x, tp, **kw):
    """aq_rows on `tp` vocabulary slices in parallel threads; every rank's result (they must agree)."""
    group, results, width = FakeGroup(tp), [None] * tp, w.shape[0] // tp

    def run(r):
        sl = slice(r * width, (r + 1) * width)
        results[r] = aux_q.aq_rows(z_pi[:, sl], h_q, w[sl], x, vocab_start=r * width, reduce=group.reduce_for(r), **kw)
    threads = [threading.Thread(target=run, args=(r,)) for r in range(tp)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


@pytest.mark.parametrize("tp", [2, 4])
def test_tensor_parallel_slices_give_the_unsplit_result(tp):
    z_pi, h_q, w, x = setup(n=7, vocab=12)
    want = aux_q.aq_rows(z_pi, h_q, w, x, temperature=0.7, chunk=3)
    for got in sharded(z_pi, h_q, w, x, tp, temperature=0.7, chunk=3):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_tensor_parallel_drops_padding_even_a_slice_of_only_padding():
    """True vocab 11 padded to 16 over 4 ranks: rank 2 holds 3 real entries, rank 3 none."""
    z_pi, h_q, w, x = setup()
    pad_pi, pad_w = torch.cat([z_pi, torch.randn(6, 5)], 1), torch.cat([w, torch.randn(5, 5)], 0)
    want = aux_q.aq_rows(z_pi, h_q, w, x)
    for got in sharded(pad_pi, h_q, pad_w, x, 4, vocab=11):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


# --- --opd-aux-reply-only: A^Q on reply tokens, not on the thinking before each turn's </think> ---

END = 99


def test_reply_mask_marks_tokens_after_each_turns_first_think_end():
    # turn 1: thinking, </think>, reply (a later 99 in the reply stays reply); observation (its 99 doesn't count);
    # turn 2: thinking, </think>, reply; observation; turn 3: cut at the token cap, no </think>: all thinking
    tokens = torch.tensor([1, 2, END, 3, END, 4, 5, END, 6, 7, END, 8, 9, 10, 11])
    mask = torch.tensor([1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1])
    want = torch.tensor([0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0], dtype=torch.float32)
    assert torch.equal(reply_mask(tokens, mask, END), want)
    assert torch.equal(reply_mask(tokens[:0], mask[:0], END), torch.zeros(0))
    with pytest.raises(ValueError, match="loss mask"):
        reply_mask(tokens, mask[:-1], END)


@pytest.fixture
def local_masks(monkeypatch):
    """Stands in for Miles' get_local_response_loss_masks (training_utils/data/context_parallel.py): `cut` maps a
    whole-response mask to this rank's rows; the identity is context parallel size 1."""
    import sys
    import types

    state = {"cut": lambda m: m, "calls": []}

    def get_local_response_loss_masks(total_lengths, response_lengths, loss_masks, qkv_format="thd",
                                      max_seq_lens=None):
        state["calls"].append([len(m) for m in loss_masks])
        return [state["cut"](m) for m in loss_masks]

    names = ["miles", "miles.backends", "miles.backends.training_utils", "miles.backends.training_utils.data"]
    for n in names:
        monkeypatch.setitem(sys.modules, n, types.ModuleType(n))
    cp = types.ModuleType("miles.backends.training_utils.data.context_parallel")
    cp.get_local_response_loss_masks = get_local_response_loss_masks
    monkeypatch.setitem(sys.modules, cp.__name__, cp)
    return state


def reply_only_data(aq, local_len):
    response = [1, END, 3, 4, 5, 6, END, 8]
    return {"aux_q": [aq], "teacher_log_probs": [torch.zeros(local_len)], "tokens": [[7, 7, 7] + response],
            "loss_masks": [torch.tensor([1, 1, 1, 0, 1, 1, 1, 1])], "response_lengths": [8], "total_lengths": [11]}


REPLY = Namespace(opd_kl_coef=2.0, opd_aux_reply_only=True, opd_think_end_token_id=END, qkv_format="thd")


def test_reply_only_adds_aq_on_reply_tokens_only(local_masks):
    aq = torch.arange(1.0, 9.0)
    adv = [torch.zeros(8)]
    apply_exact(REPLY, reply_only_data(aq, 8), adv, [torch.zeros(8)])
    torch.testing.assert_close(adv[0], 2.0 * aq * torch.tensor([0, 0, 1, 0, 0, 0, 0, 1.0]))


def test_reply_only_under_context_parallel_cuts_the_whole_response_mask(local_masks):
    # This rank holds response rows 0-1 and 6-7 (a zigzag split): A^Q and the advantages come in that local layout.
    # The reply mask must be built on the whole response, then cut like the loss masks, not taken from its tail.
    rows = [0, 1, 6, 7]
    local_masks["cut"] = lambda m: m[rows]
    aq = torch.tensor([1.0, 2.0, 7.0, 8.0])
    adv = [torch.zeros(4)]
    apply_exact(REPLY, reply_only_data(aq, 4), adv, [torch.zeros(4)])
    assert local_masks["calls"] == [[8]]                                   # the whole response went to the cut
    torch.testing.assert_close(adv[0], 2.0 * aq * torch.tensor([0, 0, 0, 1.0]))


def test_the_think_end_id_is_the_tokenizers():
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-27B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen3.6-27B tokenizer not in the local cache")
    assert tok.convert_tokens_to_ids("</think>") == 248069
    assert re.search(r'THINK_END_ID:-248069', (ROOT / "configs" / "grpo.sh").read_text())


# --- aux_q.AuxQ: teacher pass saves hidden states per micro-batch, policy pass reads them in order ---

class Chunk(torch.nn.Module):
    """Stands in for a Megatron model chunk: a body and an output_layer fed [S, 1, H] (sequence first)."""

    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.body = torch.nn.Linear(4, 4)
        self.output_layer = torch.nn.Linear(4, 9, bias=False)
        with torch.no_grad():
            self.body.weight.copy_(torch.randn(4, 4, generator=g))
            self.output_layer.weight.copy_(torch.randn(9, 4, generator=torch.Generator().manual_seed(99)))

    def forward(self, x):                       # x [S, 4] -> logits [1, S, 9]
        return self.output_layer(self.body(x)[:, None]).transpose(0, 1)


def test_teacher_then_policy_pass_pair_micro_batches(tmp_path, monkeypatch):
    monkeypatch.setenv("MILES_AUX_Q_DIR", str(tmp_path / "aux"))
    args = Namespace(opd_baseline="exact")
    teacher, policy = [Chunk(1)], [Chunk(2)]
    batches = [torch.randn(5, 4), torch.randn(3, 4)]
    aux = aux_q.begin(args, teacher, "teacher_")
    for b in batches:
        assert aux.after_forward(teacher[0](b)) == {}
    aux.end()
    aux = aux_q.begin(args, policy, "")
    for b in batches:
        out = aux.after_forward(policy[0](b))
        h_teacher = teacher[0].body(b)[None]
        torch.testing.assert_close(out["aux_hidden"], h_teacher)          # the same micro-batch's teacher states
        assert out["aux_weight"] is policy[0].output_layer.weight
    aux.end()
    assert not (tmp_path / "aux" / "rank0").exists()                       # cleaned after the policy pass


class TiedChunk(torch.nn.Module):
    """Output layer without its own weight: Megatron passes the (tied) embedding weight at call time."""

    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Parameter(torch.randn(9, 4, generator=torch.Generator().manual_seed(5)))
        self.output_layer = Head()

    def forward(self, x):
        return self.output_layer(x[:, None], weight=self.embed).transpose(0, 1)


class Head(torch.nn.Module):
    weight = None

    def forward(self, h, weight=None):
        return h @ weight.T


def test_tied_output_layer_uses_the_weight_passed_at_call_time(tmp_path, monkeypatch):
    monkeypatch.setenv("MILES_AUX_Q_DIR", str(tmp_path / "aux"))
    args, model, b = Namespace(opd_baseline="exact"), [TiedChunk()], torch.randn(5, 4)
    aux = aux_q.begin(args, model, "teacher_")
    aux.after_forward(model[0](b))
    aux.end()
    aux = aux_q.begin(args, model, "")
    out = aux.after_forward(model[0](b))
    aux.end()
    assert out["aux_weight"] is model[0].embed


def test_mismatched_passes_fail_loudly(tmp_path, monkeypatch):
    monkeypatch.setenv("MILES_AUX_Q_DIR", str(tmp_path / "aux"))
    args = Namespace(opd_baseline="exact")
    with pytest.raises(AssertionError, match="teacher pass first"):
        aux_q.begin(args, [Chunk(1)], "")
    teacher, policy = [Chunk(1)], [Chunk(2)]
    aux = aux_q.begin(args, teacher, "teacher_")
    aux.after_forward(teacher[0](torch.randn(5, 4)))
    aux.after_forward(teacher[0](torch.randn(3, 4)))
    aux.end()
    aux = aux_q.begin(args, policy, "")
    with pytest.raises(AssertionError, match="micro-batch 0"):
        aux.after_forward(policy[0](torch.randn(4, 4)))                    # different packing
    aux.hook.remove()
    aux = aux_q.begin(args, policy, "")
    aux.after_forward(policy[0](torch.randn(5, 4)))
    with pytest.raises(AssertionError, match="ran 1 micro-batches, teacher pass 2"):
        aux.end()


class SPHead(torch.nn.Module):
    """Sequence parallel stand-in: called with this rank's slice of the sequence (what the pre-hook sees); returns
    logits for the whole sequence, as Megatron's output layer does after its all-gather."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(9, 4, generator=torch.Generator().manual_seed(3)))

    def forward(self, h_local, full):
        return full @ self.weight.T


class SPChunk(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.body = torch.nn.Linear(4, 4)
        with torch.no_grad():
            self.body.weight.copy_(torch.randn(4, 4, generator=torch.Generator().manual_seed(seed)))
        self.output_layer = SPHead()

    def forward(self, x):                       # rank 0 of 2: the first half of the sequence
        h = self.body(x)[:, None]
        return self.output_layer(h[: h.shape[0] // 2], full=h).transpose(0, 1)


def test_sequence_parallel_saves_this_ranks_slice_and_gathers_it_for_the_policy_pass(tmp_path, monkeypatch):
    monkeypatch.setenv("MILES_AUX_Q_DIR", str(tmp_path / "aux"))
    monkeypatch.setitem(aux_q.__dict__, "_tp", lambda: (2, 0, "tp-group"))
    teacher, b = [SPChunk(1)], torch.randn(6, 4)
    full_teacher = teacher[0].body(b)[None]                                  # [1, 6, 4]
    gathered = []

    def fake_gather(h, size, group):                                         # the other rank holds the second half
        assert (size, group) == (2, "tp-group") and torch.equal(h, full_teacher[:, :3])
        gathered.append(h)
        return full_teacher

    monkeypatch.setitem(aux_q.__dict__, "gather_sequence", fake_gather)
    args = Namespace(opd_baseline="exact", sequence_parallel=True)
    aux = aux_q.begin(args, teacher, "teacher_")
    assert aux.after_forward(teacher[0](b)) == {}
    aux.end()
    assert torch.load(tmp_path / "aux" / "rank0" / "0.pt").shape == (1, 3, 4)   # the slice, not the whole sequence
    policy = [SPChunk(2)]
    aux = aux_q.begin(args, policy, "")
    out = aux.after_forward(policy[0](b))
    aux.end()
    assert len(gathered) == 1 and torch.equal(out["aux_hidden"], full_teacher)
    with pytest.raises(AssertionError):                                      # without sequence parallel: wrong rows
        aux = aux_q.begin(Namespace(opd_baseline="exact"), teacher, "teacher_")
        aux.after_forward(teacher[0](b))


def test_begin_is_off_unless_exact_and_for_other_passes(tmp_path, monkeypatch):
    monkeypatch.setenv("MILES_AUX_Q_DIR", str(tmp_path / "aux"))
    assert aux_q.begin(Namespace(opd_baseline="student_logp"), [Chunk(1)], "teacher_") is None
    assert aux_q.begin(Namespace(), [Chunk(1)], "") is None
    assert aux_q.begin(Namespace(opd_baseline="exact"), [Chunk(1)], "ref_") is None


# --- opd.apply_opd_exact_to_advantages ---

# Loss masks of three responses: 1 = generated by the model (thinking and reply), 0 = tool or terminal output.
MASKS = [[1, 1, 0, 1], [1, 0, 0, 0, 1, 1], [1, 1]]
EXACT = Namespace(opd_kl_coef=0.3, qkv_format="thd")


def rollout(n=3):
    g = torch.Generator().manual_seed(0)
    lengths = [4, 6, 2][:n]
    return {"aux_q": [torch.randn(k, generator=g) for k in lengths],
            "teacher_log_probs": [-torch.rand(k, generator=g) for k in lengths],
            "loss_masks": [torch.tensor(m) for m in MASKS[:n]], "response_lengths": lengths,
            "total_lengths": [k + 3 for k in lengths]}, \
        [torch.full((k,), float(i)) for i, k in enumerate(lengths)], [-torch.rand(k, generator=g) for k in lengths]


def test_exact_adds_beta_times_aq_on_generated_tokens_and_logs_reverse_kl(local_masks):
    data, adv, student = rollout()
    before = [a.clone() for a in adv]
    apply_exact(EXACT, data, adv, student)
    for a, b, q, m in zip(adv, before, data["aux_q"], MASKS):
        torch.testing.assert_close(a, b + 0.3 * q * torch.tensor(m, dtype=torch.float32))
    for kl, s, t in zip(data["opd_reverse_kl"], student, data["teacher_log_probs"]):
        torch.testing.assert_close(kl, s - t)


def test_no_aux_term_on_terminal_output_and_the_full_term_on_thinking_and_reply(local_masks):
    # one turn: <think> t t </think> reply reply, then terminal output, then the next turn's thinking
    tokens = [7, 7, 7, 1, 2, END, 4, 5, 9, 9, 9, 1, 2]
    loss_mask = torch.tensor([1, 1, 1, 1, 1, 0, 0, 0, 1, 1])
    aq = torch.arange(1.0, 11.0)
    data = {"aux_q": [aq], "teacher_log_probs": [torch.zeros(10)], "tokens": [tokens], "loss_masks": [loss_mask],
            "response_lengths": [10], "total_lengths": [13]}
    adv = [torch.full((10,), 0.5)]
    apply_exact(Namespace(opd_kl_coef=0.91, qkv_format="thd"), data, adv, [torch.zeros(10)])
    want = 0.5 + 0.91 * aq * loss_mask.float()
    torch.testing.assert_close(adv[0], want)
    assert torch.equal(adv[0][5:8], torch.full((3,), 0.5))              # terminal output: G_i only
    assert (adv[0][:5] != 0.5).all() and (adv[0][8:] != 0.5).all()      # thinking, </think> and reply: + β·A^Q


def test_aux_mask_follows_the_context_parallel_cut_of_the_loss_mask(local_masks):
    rows = [0, 3]                                                         # this rank's local rows of sample 0
    local_masks["cut"] = lambda m: m[rows]
    data = {"aux_q": [torch.tensor([1.0, 4.0])], "teacher_log_probs": [torch.zeros(2)],
            "loss_masks": [torch.tensor([1, 1, 1, 0])], "response_lengths": [4], "total_lengths": [7]}
    adv = [torch.zeros(2)]
    apply_exact(Namespace(opd_kl_coef=1.0, qkv_format="thd"), data, adv, [torch.zeros(2)])
    assert local_masks["calls"] == [[4]]
    torch.testing.assert_close(adv[0], torch.tensor([1.0, 0.0]))


def test_beta_zero_is_vanilla_grpo(local_masks):
    data, adv, student = rollout()
    before = [a.clone() for a in adv]
    apply_exact(Namespace(opd_kl_coef=0.0, qkv_format="thd"), data, adv, student)
    assert all(torch.equal(a, b) for a, b in zip(adv, before))


def test_exact_rejects_missing_or_misshapen_inputs(local_masks):
    data, adv, student = rollout()
    with pytest.raises(ValueError, match="needs aux_q"):
        apply_exact(Namespace(opd_kl_coef=1.0, qkv_format="thd"), {"teacher_log_probs": data["teacher_log_probs"]}, adv, student)
    data["aux_q"][1] = torch.zeros(5)
    with pytest.raises(ValueError, match="shape mismatch at sample 1"):
        apply_exact(Namespace(opd_kl_coef=1.0, qkv_format="thd"), data, adv, student)
    data, adv, student = rollout()
    with pytest.raises(ValueError, match="length mismatch"):
        apply_exact(Namespace(opd_kl_coef=1.0, qkv_format="thd"), data, adv[:2], student)


# --- configs/grpo.sh ---

def grpo_args(**env) -> list[str]:
    r = subprocess.run(["bash", "-c", 'source configs/grpo.sh && printf "%s\\n" "${GRPO_ARGS[@]}"'], cwd=ROOT,
                       env={"PATH": os.environ["PATH"], "SAVE_DIR": "/tmp/x", "MAX_LEN": "49152", **env},
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


def test_aux_switch_adds_the_teacher_args_and_default_is_unchanged():
    base = grpo_args()
    assert not any(a.startswith("--opd") or a == "--use-opd" for a in base)
    aux = grpo_args(AUX="1", AUX_BETA="0.25")
    want = ["--use-opd", "--opd-type", "megatron", "--opd-teacher-lora-path", "/root/models/qfunc_adapter",
            "--opd-kl-coef", "0.25", "--opd-baseline", "exact"]
    i = aux.index("--use-opd")
    assert aux[i:i + len(want)] == want and aux[:i] + aux[i + len(want):] == base     # inserted, nothing else changed


def test_reply_only_switch_adds_the_flag_and_the_think_end_id():
    aux = grpo_args(AUX="1", AUX_BETA="0.25")
    reply = grpo_args(AUX="1", AUX_BETA="0.25", AUX_REPLY_ONLY="1")
    i = reply.index("--opd-aux-reply-only")
    assert reply[i:i + 3] == ["--opd-aux-reply-only", "--opd-think-end-token-id", "248069"]
    assert reply[:i] + reply[i + 3:] == aux


def test_aux_without_beta_fails():
    r = subprocess.run(["bash", "-c", "source configs/grpo.sh"], cwd=ROOT,
                       env={"PATH": os.environ["PATH"], "SAVE_DIR": "/tmp/x", "MAX_LEN": "49152", "AUX": "1"},
                       capture_output=True, text=True)
    assert r.returncode != 0 and "AUX_BETA" in r.stderr


# --- aux_q.teacher_lora: the teacher's adapter swapped in for the teacher pass, the policy's restored after ---

def test_teacher_lora_swaps_in_and_restores_even_on_error(monkeypatch):
    import sys, types
    params = {"a": torch.nn.Parameter(torch.ones(3)), "b": torch.nn.Parameter(torch.zeros(2))}
    loaded = []

    def fake_load(model, path):
        loaded.append(path)
        with torch.no_grad():
            params["a"].fill_(7.0); params["b"].fill_(9.0)

    mods = {"miles": types.ModuleType("miles"),
            "miles.backends.megatron_utils.lora.native.hf_adapter": types.SimpleNamespace(load_lora_adapter_hf=fake_load),
            "miles.backends.megatron_utils.lora.utils": types.SimpleNamespace(_adapter_shard_params=lambda m: params)}
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    with aux_q.teacher_lora("model", "/q/adapter"):
        assert params["a"].tolist() == [7.0] * 3 and params["b"].tolist() == [9.0] * 2
    assert params["a"].tolist() == [1.0] * 3 and params["b"].tolist() == [0.0] * 2 and loaded == ["/q/adapter"]
    with pytest.raises(RuntimeError):
        with aux_q.teacher_lora("model", "/q/adapter"):
            raise RuntimeError("teacher pass failed")
    assert params["a"].tolist() == [1.0] * 3

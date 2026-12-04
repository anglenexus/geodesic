"""grpo/logits_chunk.patch (--logits-chunk-size) on the laptop: chunked_logits.py is rebuilt from the patch itself
and run on the CPU against the unchunked path (logits for the whole pass, then the log-prob op), with an op that has
the fused op's interface. The fused Triton op itself and the Megatron pass run in tests/gpu/mem_xp.sh, which compares
the gradients of the chunked and unchunked runs."""
import os
import re
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parent.parent
PATCH = (ROOT / "grpo" / "logits_chunk.patch").read_text()


def file_diff(path: str) -> str:
    m = re.search(rf"^diff --git a/{re.escape(path)} .*?(?=^diff --git |\Z)", PATCH, re.S | re.M)
    assert m, path
    return m.group(0)


def new_file(path: str) -> str:
    body = file_diff(path).split("\n@@", 1)[1].split("\n", 1)[1]
    return "\n".join(line[1:] for line in body.splitlines() if line.startswith("+"))


cl = type(os)("chunked_logits")
exec(new_file("miles/backends/megatron_utils/chunked_logits.py"), cl.__dict__)


def ref_op(logits, rows, targets, *, temperature=1.0, with_entropy=False, entropy_requires_grad=True, **_):
    """The fused op's contract on one vocabulary shard (TP 1): fp32 log-probs of `targets` at `rows`, entropies."""
    z = logits[rows].to(torch.promote_types(logits.dtype, torch.float32)) / temperature   # fp32, or fp64 in tests
    logp = torch.log_softmax(z, -1)
    lp = logp.gather(-1, targets[:, None]).squeeze(-1)
    if not with_entropy:
        return lp, None
    ent = -(logp.exp() * logp).sum(-1)
    return lp, (ent if entropy_requires_grad else ent.detach())


class _InplaceBackward(torch.autograd.Function):
    """Like the fused op with inplace_backward: backward writes the logits' gradient into the logits buffer."""

    @staticmethod
    def forward(ctx, logits, rows, targets):
        ctx.save_for_backward(logits, rows, targets)
        return torch.log_softmax(logits[rows], -1).gather(-1, targets[:, None]).squeeze(-1)

    @staticmethod
    def backward(ctx, g):
        logits, rows, targets = ctx.saved_tensors
        p = torch.softmax(logits[rows], -1)
        p[torch.arange(len(rows)), targets] -= 1
        logits.zero_()
        logits[rows] = (-(p * g[:, None])).to(logits.dtype)    # in place: nothing may read the logits after this
        return logits, None, None


def inplace_op(logits, rows, targets, **_):
    return _InplaceBackward.apply(logits, rows, targets), None


def setup(dtype=torch.float64, T=37, H=16, V=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, H, generator=g, dtype=dtype)
    lora = torch.nn.Linear(H, H, bias=False, dtype=dtype)          # stands in for the trained adapter upstream
    with torch.no_grad():
        lora.weight.copy_(torch.randn(H, H, generator=g, dtype=dtype) / H ** 0.5)
    W = torch.randn(V, H, generator=g, dtype=dtype)                  # the frozen output layer
    rows = torch.cat([torch.arange(3, 15), torch.arange(20, 36)])     # two samples' response rows; prompt rows skipped
    targets = torch.randint(0, V, (rows.numel(),), generator=g)
    return x, lora, W, rows, targets


def unchunked(x, lora, W, rows, targets, op, **kw):
    h = lora(x)
    return op(torch.nn.functional.linear(h, W), rows, targets, **kw)


def chunked(x, lora, W, rows, targets, op, chunk, **kw):
    return cl.log_probs_and_entropy(lora(x), rows, targets, W, chunk, op, **kw)


def grads(lora, f):
    lora.zero_grad()
    lp, ent = f()
    (lp.sum() * 0.7 + (ent.sum() * 0.3 if ent is not None and ent.requires_grad else 0)).backward()
    return lp.detach(), None if ent is None else ent.detach(), lora.weight.grad.clone()


@pytest.mark.parametrize("chunk", [1, 5, 7, 28, 1000])
@pytest.mark.parametrize("with_entropy", [False, True])
def test_chunked_matches_unchunked_values_and_gradients(chunk, with_entropy):
    x, lora, W, rows, targets = setup()
    kw = dict(temperature=0.8, with_entropy=with_entropy)
    lp0, ent0, g0 = grads(lora, lambda: unchunked(x, lora, W, rows, targets, ref_op, **kw))
    lp1, ent1, g1 = grads(lora, lambda: chunked(x, lora, W, rows, targets, ref_op, chunk, **kw))
    torch.testing.assert_close(lp1, lp0, rtol=0, atol=1e-12)
    torch.testing.assert_close(g1, g0, rtol=1e-12, atol=1e-12)
    if with_entropy:
        torch.testing.assert_close(ent1, ent0, rtol=0, atol=1e-12)
    else:
        assert ent1 is None


@pytest.mark.parametrize("chunk", [4, 9])
def test_an_op_that_overwrites_its_logits_in_backward_is_safe_under_the_checkpoint(chunk):
    x, lora, W, rows, targets = setup()
    _, _, g0 = grads(lora, lambda: unchunked(x, lora, W, rows, targets, inplace_op))
    _, _, g1 = grads(lora, lambda: chunked(x, lora, W, rows, targets, inplace_op, chunk))
    _, _, g2 = grads(lora, lambda: unchunked(x, lora, W, rows, targets, ref_op))
    torch.testing.assert_close(g1, g0, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(g0, g2, rtol=1e-12, atol=1e-12)      # the stand-in op is right


def test_entropy_without_grad_is_detached_and_only_log_probs_train():
    x, lora, W, rows, targets = setup()
    kw = dict(with_entropy=True, entropy_requires_grad=False)
    lp0, ent0, g0 = grads(lora, lambda: unchunked(x, lora, W, rows, targets, ref_op, **kw))
    lp1, ent1, g1 = grads(lora, lambda: chunked(x, lora, W, rows, targets, ref_op, 6, **kw))
    torch.testing.assert_close(g1, g0, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(ent1, ent0, rtol=0, atol=1e-12)


def test_forward_only_pass_needs_no_checkpoint_and_gives_the_same_log_probs():
    x, lora, W, rows, targets = setup()
    with torch.no_grad():
        lp0, _ = unchunked(x, lora, W, rows, targets, ref_op)
        lp1, _ = chunked(x, lora, W, rows, targets, ref_op, 8)
    torch.testing.assert_close(lp1, lp0, rtol=0, atol=1e-12)


def test_bf16_weights_and_fp32_model_output_upcast_each_chunk_like_the_output_layer():
    """Forward-only passes ask Megatron for fp32 output: then the hidden states arrive as fp32 (exact copies of the
    bf16 ones), the matmul still runs in bf16, and the logits are upcast after it."""
    x, lora, W, rows, targets = setup(dtype=torch.float32)
    W, h = W.bfloat16(), lora(x).detach().bfloat16()
    with torch.no_grad():
        lp0, _ = ref_op(torch.nn.functional.linear(h, W).float(), rows, targets)
        lp1, _ = cl.log_probs_and_entropy(h.float(), rows, targets, W, 8, ref_op)
        lp2, _ = cl.log_probs_and_entropy(h, rows, targets, W, 8, ref_op)
    torch.testing.assert_close(lp1, lp0, rtol=0, atol=1e-6)
    torch.testing.assert_close(lp2, lp0, rtol=0, atol=2e-2)       # bf16 logits into the op: as the training pass


def test_no_rows():
    x, lora, W, _, _ = setup()
    lp, ent = cl.log_probs_and_entropy(lora(x), torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long),
                                       W, 8, ref_op)
    assert lp.shape == (0,) and ent is None


class _Config:
    sequence_parallel = False
    tensor_model_parallel_size = 1


def test_install_returns_the_input_and_keeps_the_layer_and_its_state_dict(monkeypatch):
    calls = []
    tp = type(os)("tensor_parallel")
    tp.gather_from_sequence_parallel_region = lambda t, **kw: calls.append(("gather", kw)) or t
    tp.copy_to_tensor_model_parallel_region = lambda t: calls.append(("copy", {})) or t
    core = type(os)("megatron.core")
    core.tensor_parallel = tp
    monkeypatch.setitem(sys.modules, "megatron", type(os)("megatron"))
    monkeypatch.setitem(sys.modules, "megatron.core", core)

    model = torch.nn.Module()
    model.output_layer = torch.nn.Linear(4, 9, bias=False)
    keys = list(model.state_dict())
    cl.install(model, _Config())
    assert list(model.state_dict()) == keys
    h = torch.randn(3, 1, 4)
    out, bias = model.output_layer(h)
    assert out is h and bias is None and cl.output_weight() is model.output_layer.weight and calls == []
    tied = torch.randn(9, 4)
    model.output_layer(h, weight=tied)
    assert cl.output_weight() is tied
    with pytest.raises(AssertionError):
        model.output_layer(h, runtime_gather_output=True)

    cfg = _Config()
    cfg.sequence_parallel, cfg.tensor_model_parallel_size = True, 4
    cl.install(model, cfg)
    model.output_layer(h)
    assert calls == [("gather", {"tensor_parallel_output_grad": True})]   # backward: reduce-scatter over TP
    cfg.sequence_parallel = False
    cl.install(model, cfg)
    model.output_layer(h)
    assert calls[-1] == ("copy", {})


def test_patch_files_default_off_and_unchanged_path_when_off():
    files = re.findall(r"^diff --git a/(\S+)", PATCH, re.M)
    assert files == ["miles/backends/megatron_utils/aux_q.py", "miles/backends/megatron_utils/chunked_logits.py",
                     "miles/backends/megatron_utils/model_provider.py",
                     "miles/backends/training_utils/loss/hub/logit_processors.py", "miles/utils/arguments.py"]
    args = file_diff("miles/utils/arguments.py")
    assert '+                "--logits-chunk-size",' in args and "+                default=0," in args
    for need in ["--log-probs-backend fused", "context parallel 1", "GPTModel provider", "OPD"]:
        assert need in args, need
    # the auxiliary reward (--opd-baseline exact) is allowed; every other OPD mode, true-on-policy and PPO are not
    assert '+        if (args.use_opd and args.opd_baseline != "exact") or args.true_on_policy_mode or args.advantage_estimator == "ppo":' in args
    lp = file_diff("miles/backends/training_utils/loss/hub/logit_processors.py")
    # off: the same op on the full logits, with the same arguments as before the patch
    assert "+        log_probs, entropy = fused_log_probs_and_entropy(flat_logits, rows, torch.cat(targets).to(device), **op_kwargs)" in lp
    assert '+    if getattr(args, "logits_chunk_size", 0) > 0:' in lp
    removed = [l[1:].strip() for l in lp.splitlines() if l.startswith("-") and not l.startswith("---")]
    assert removed[0] == "log_probs, entropy = fused_log_probs_and_entropy(" and len(removed) == 4, removed


def test_configs_pass_the_switches():
    common = (ROOT / "configs" / "common.sh").read_text()
    assert '--recompute-num-layers "${RECOMPUTE_NUM_LAYERS:-1}"' in common
    assert '[ "${LOGITS_CHUNK:-0}" = 0 ] || PERF_ARGS+=(--logits-chunk-size "$LOGITS_CHUNK")' in common
    assert "-e RECOMPUTE_NUM_LAYERS -e LOGITS_CHUNK" in (ROOT / "scripts" / "run.sh").read_text()
    setup = (ROOT / "setup.sh").read_text()
    assert 'apply "$HERE/grpo/logits_chunk.patch"' in setup
    # a re-run on a patched tree must also drop the files the patches added, or git apply refuses (Node A, 11-17)
    step6 = setup[setup.index("== 6/9"):setup.index("== 7/9")]
    assert step6.index("checkout -- .") < step6.index('clean -fdq miles tests') < step6.index("aux_reward.patch")


# --- the auxiliary reward's A^Q with chunked logits (aux_q.py after grpo/aux_reward.patch, then this patch) ---

def patched_aux_q(tmp_path):
    """aux_q.py as the node has it: the new file from aux_reward.patch, then this patch's hunks on it."""
    import subprocess

    aux_patch = (ROOT / "grpo" / "aux_reward.patch").read_text()
    m = re.search(r"^diff --git a/miles/backends/megatron_utils/aux_q.py .*?(?=^diff --git |\Z)", aux_patch, re.S | re.M)
    body = m.group(0).split("\n@@", 1)[1].split("\n", 1)[1]
    path = tmp_path / "miles" / "backends" / "megatron_utils" / "aux_q.py"
    path.parent.mkdir(parents=True)
    path.write_text("\n".join(line[1:] for line in body.splitlines() if line.startswith("+")) + "\n")
    r = subprocess.run(["git", "apply", "--include=miles/backends/megatron_utils/aux_q.py",
                        str(ROOT / "grpo" / "logits_chunk.patch")], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    mod = type(os)("aux_q")
    exec(path.read_text(), mod.__dict__)
    return mod


def aq_setup(V=50, H=16, R=37, seed=1):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(V, H, generator=g).bfloat16()                       # the shared output layer, bf16 as on the GPU
    h_pi = torch.randn(R, H, generator=g).bfloat16().float()             # forward-only passes upcast the output to fp32
    h_q = torch.randn(R, H, generator=g).bfloat16()
    x = torch.randint(0, V, (R,), generator=g)
    return W, h_pi, h_q, x


@pytest.mark.parametrize("chunk", [1, 8, 1024])
@pytest.mark.parametrize("vocab", [None, 45])
def test_aq_from_the_policys_hidden_states_equals_aq_from_its_logits(tmp_path, chunk, vocab):
    aux_q = patched_aux_q(tmp_path)
    W, h_pi, h_q, x = aq_setup()
    x = x.clamp(max=(vocab or 50) - 1)
    z_pi = torch.nn.functional.linear(h_pi.bfloat16(), W).float()      # what the output layer hands the loss
    want = aux_q.aq_rows(z_pi, h_q, W, x, 0.8, vocab, chunk)
    got = aux_q.aq_rows(h_pi, h_q, W, x, 0.8, vocab, chunk, policy_hidden=True)
    torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_aq_from_hidden_states_on_one_vocabulary_shard(tmp_path):
    aux_q = patched_aux_q(tmp_path)
    W, h_pi, h_q, x = aq_setup()
    shard = W[25:]                                                       # TP rank 1 of 2: entries 25..49
    z_pi = torch.nn.functional.linear(h_pi.bfloat16(), shard).float()
    want = aux_q.aq_rows(z_pi, h_q, shard, x, vocab=48, vocab_start=25)
    got = aux_q.aq_rows(h_pi, h_q, shard, x, vocab=48, vocab_start=25, policy_hidden=True)
    torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_per_sample_takes_hidden_states_only_when_logits_are_chunked(tmp_path, monkeypatch):
    import types
    from argparse import Namespace

    aux_q = patched_aux_q(tmp_path)
    lp = types.ModuleType("miles.backends.training_utils.loss.hub.logit_processors")
    lp.get_responses = lambda t, **kw: iter([(t.squeeze(0), kw["unconcat_tokens"][0])])
    for n in ["miles", "miles.backends", "miles.backends.training_utils", "miles.backends.training_utils.loss",
              "miles.backends.training_utils.loss.hub"]:
        monkeypatch.setitem(sys.modules, n, types.ModuleType(n))
    monkeypatch.setitem(sys.modules, lp.__name__, lp)
    W, h_pi, h_q, x = aq_setup()
    kw = dict(unconcat_tokens=[x], total_lengths=[37], response_lengths=[37])
    on = Namespace(logits_chunk_size=16384, rollout_temperature=1.0, vocab_size=50)
    off = Namespace(logits_chunk_size=0, rollout_temperature=1.0, vocab_size=50)
    got = aux_q.per_sample(h_pi[None], h_q[None], W, args=on, **kw)
    want = aux_q.per_sample(torch.nn.functional.linear(h_pi.bfloat16(), W).float()[None], h_q[None], W, args=off, **kw)
    torch.testing.assert_close(got[0], want[0], rtol=0, atol=0)
    with pytest.raises(AssertionError):                                   # hidden states without the switch
        aux_q.per_sample(h_pi[None], h_q[None], W, args=off, **kw)

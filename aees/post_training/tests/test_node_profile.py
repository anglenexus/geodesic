"""configs/h100x8.sh (one 8xH100 node per GRPO run, one_node_grpo.md): the flags Miles gets, rendered from the shell
configs exactly as scripts/run.sh sources them, and that leaving the profile out changes nothing."""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def render(profile: str | None = None, **env) -> dict[str, list[str]]:
    """Every flag array after sourcing [profile,] common.sh and grpo.sh (MODEL_ARGS needs Miles: left empty here)."""
    src = (f"source configs/{profile}.sh; " if profile else "") + "source configs/common.sh 2>/dev/null; source configs/grpo.sh"
    arrays = ["PERF_ARGS", "CLUSTER_ARGS", "GRPO_ARGS", "LORA_ARGS", "CKPT_ARGS"]
    body = src + "".join(f'; echo "== {a}"; printf "%s\\n" "${{{a}[@]}}"' for a in arrays)
    r = subprocess.run(["bash", "-c", body], cwd=ROOT, capture_output=True, text=True,
                       env={"PATH": os.environ["PATH"], "SAVE_DIR": "/tmp/x", **env})
    assert r.returncode == 0, r.stderr
    out, cur = {}, None
    for line in r.stdout.splitlines():
        if line.startswith("== "):
            cur = out.setdefault(line[3:], [])
        else:
            cur.append(line)
    return out


def flag(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


def test_h100x8_profile():
    a = render("h100x8")
    perf, cluster, grpo = a["PERF_ARGS"], a["CLUSTER_ARGS"], a["GRPO_ARGS"]
    assert flag(perf, "--tensor-model-parallel-size") == "4" and "--sequence-parallel" in perf
    assert flag(perf, "--context-parallel-size") == "1" and flag(perf, "--pipeline-model-parallel-size") == "1"
    assert flag(perf, "--max-tokens-per-gpu") == "65536"
    assert flag(cluster, "--actor-num-gpus-per-node") == "8" and flag(cluster, "--num-gpus-per-node") == "8"
    assert "--colocate" in cluster
    assert flag(grpo, "--rollout-num-gpus") == "8" and flag(grpo, "--rollout-num-gpus-per-engine") == "2"
    assert flag(grpo, "--max-seq-len") == "65536" and flag(grpo, "--rollout-max-response-len") == "16384"
    assert flag(grpo, "--sglang-context-length") == "65536"
    assert flag(grpo, "--sglang-max-running-requests") == "16"
    assert flag(grpo, "--sglang-mem-fraction-static") == "0.85"
    assert flag(grpo, "--apply-chat-template-kwargs") == '{"enable_thinking": true, "preserve_thinking": true}'
    assert flag(grpo, "--rollout-temperature") == "1.0" and flag(grpo, "--rollout-top-p") == "0.95"   # T 1 as in SFT; top_p in SGLang only
    assert flag(grpo, "--rollout-batch-size") == "20" and flag(grpo, "--n-samples-per-prompt") == "8"
    assert flag(grpo, "--global-batch-size") == "160"
    assert a["LORA_ARGS"][:6] == ["--lora-rank", "64", "--lora-alpha", "64", "--lora-dropout", "0.0"]


def test_without_a_profile_the_one_gpu_flags_are_unchanged():
    a = render(MAX_LEN="49152")
    perf, cluster, grpo = a["PERF_ARGS"], a["CLUSTER_ARGS"], a["GRPO_ARGS"]
    assert flag(perf, "--tensor-model-parallel-size") == "1" and "--sequence-parallel" not in perf
    assert cluster == ["--colocate", "--actor-num-nodes", "1", "--actor-num-gpus-per-node", "1", "--num-gpus-per-node", "1"]
    assert flag(grpo, "--rollout-num-gpus") == "1" and flag(grpo, "--rollout-num-gpus-per-engine") == "1"
    assert flag(grpo, "--apply-chat-template-kwargs") == '{"enable_thinking": false}'
    assert flag(grpo, "--sglang-context-length") == str(49152 + 8192)
    assert flag(grpo, "--rollout-max-response-len") == "8192"
    assert "--sglang-max-running-requests" not in grpo


def test_profile_values_can_still_be_overridden():
    a = render("h100x8", TP="8", SGLANG_MEM="0.8")
    assert flag(a["PERF_ARGS"], "--tensor-model-parallel-size") == "8"
    assert flag(a["GRPO_ARGS"], "--sglang-mem-fraction-static") == "0.8"


def test_init_adapter_takes_an_hf_adapter_or_native_shards(tmp_path):
    hf, native, save = tmp_path / "hf", tmp_path / "native", tmp_path / "save"
    hf.mkdir(); native.mkdir()
    for f in ("adapter_config.json", "adapter_model.safetensors"):
        (hf / f).write_text("x")
    for f in ("adapter_config.json", "adapter_megatron_rank0.pt", "adapter_megatron_rank1.pt"):
        (native / f).write_text("x")
    for src, want in ((hf, {"adapter_config.json", "adapter_model.safetensors"}),
                      (native, {"adapter_config.json", "adapter_megatron_rank0.pt", "adapter_megatron_rank1.pt"})):
        out = save / src.name
        a = render("h100x8", INIT_ADAPTER=str(src), SAVE_DIR=str(out))
        assert {p.name for p in (out / "init_adapter").iterdir()} == want
        assert flag(a["GRPO_ARGS"], "--lora-adapter-path") == f"{out}/init_adapter"
        assert "--no-load-optim" in a["CKPT_ARGS"]                     # weights only: a fresh optimizer


def test_e1_synthetic_trajectories_have_the_asked_length_and_replies():
    import importlib.util, random
    spec = importlib.util.spec_from_file_location("e1_rollout", ROOT / "tests" / "gpu" / "e1_rollout.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    rng = random.Random(0)
    for total in (1042, 5016, 20162, 65536):
        prompt, response, mask = m.trajectory(total, rng, 248320)
        assert len(prompt) + len(response) == total and len(mask) == len(response) and response
        if total > 3000:                                              # shorter ones are mostly the 1,500-token prompt
            assert m.THINK_END in [t for t, k in zip(response, mask) if k]
    assert len(m.LENGTHS) == 95 and max(m.LENGTHS) < 65536


def test_node_scripts_parse():
    for script in ("tests/gpu/e1_node8_step.sh", "scripts/run.sh", "configs/h100x8.sh"):
        r = subprocess.run(["bash", "-n", script], cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0, (script, r.stderr)


def test_run_sh_sources_the_profile_first_and_passes_it_into_the_container():
    run = (ROOT / "scripts" / "run.sh").read_text()
    assert "-e NODE_PROFILE" in run and "-e AUX_REPLY_ONLY" in run
    inside = run.split("# --- inside the container ---", 1)[1]
    assert inside.index('configs/$NODE_PROFILE.sh"') < inside.index("source /root/post_training/configs/common.sh")
    assert '--num-gpus "${GPUS:-1}"' in inside

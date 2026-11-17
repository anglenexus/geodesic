"""Miles glue for the rollout journal (grpo/journal.py). configs/grpo.sh points Miles at these two:

  --rollout-function-path grpo.journal_rollout.RolloutFn         opens rollout k's journal, keyed on the weights
  --custom-generate-function-path grpo.journal_rollout.generate  wraps JOURNAL_INNER_GENERATE (the agent loop)

RolloutFn is the Harbor example's (agent metrics) with the journal around each training rollout. Before rollout k it
seals checkpoint k-1 (run_state.seal), whose contents name the weights rollout k runs with, and drops journals of
rollouts that are trained and saved. Runs inside the Miles container (PYTHONPATH has /root/post_training and the
Harbor example directory).
"""
import importlib
import logging
import os
from pathlib import Path

from generate import RolloutFn as HarborRolloutFn                     # Miles examples/swe-agent-harbor-docker
from miles.rollout.base_types import GenerateFnOutput
from miles.rollout.inference_rollout.compatibility import load_generate_function
from miles.utils.types import Sample

from grpo import journal, run_state

logger = logging.getLogger(__name__)

INNER = os.environ.get("JOURNAL_INNER_GENERATE", "miles.rollout.generate_hub.agentic_tool_call.generate")
_inner = None


async def generate(input):
    global _inner
    if _inner is None:
        _inner = load_generate_function(INNER)
    return await journal.journaled_generate(input, inner=_inner, to_dict=Sample.to_dict, from_dict=Sample.from_dict,
                                            wrap=GenerateFnOutput)


def _add_arguments(parser):
    """Miles registers a generate function's own flags (agentic_tool_call: --custom-agent-function-path,
    --max-seq-len, ...) through its add_arguments; the wrapper must pass them through or Miles rejects them."""
    module, _, name = INNER.rpartition(".")
    inner = getattr(importlib.import_module(module), name)
    if callable(getattr(inner, "add_arguments", None)):
        inner.add_arguments(parser)


generate.add_arguments = _add_arguments


def init_descriptor(save_dir: Path) -> str:
    """The initial weights of the run, for rollout 0's journal: its fingerprint and the warm-start adapter."""
    fp = Path(save_dir) / run_state.FINGERPRINT
    return (fp.read_text() if fp.is_file() else "") + "\0" + os.environ.get("INIT_ADAPTER", "")


class RolloutFn(HarborRolloutFn):
    async def _call_train(self, input):
        args = self.state.args
        save_dir = Path(args.save)
        world = int(os.environ.get("ACTOR_WORLD_SIZE", 0)) or None
        wid = run_state.weights_id(save_dir, input.rollout_id, world, init=init_descriptor(save_dir))
        if wid is None:
            logger.warning(f"checkpoint {input.rollout_id - 1} is not sealed: rollout {input.rollout_id}'s journal "
                           "will not be reusable")
        journal.prune(save_dir / "journal", keep_from=input.rollout_id - 1)
        j = journal.Journal(save_dir / "journal", input.rollout_id, wid)
        journal.ACTIVE = j
        try:
            return await super()._call_train(input)
        finally:
            journal.ACTIVE = None
            j.close()
            logger.info(f"journal rollout {input.rollout_id}: {j.reused} trials reused, {j.recorded} recorded")

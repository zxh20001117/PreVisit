"""Consultation scalar reward entry for the conclusion-only generation protocol."""

from copy import copy
from functools import lru_cache
from pathlib import Path

import yaml

from previsit.slime.grpo import attach_turn_quality_if_enabled

from ...output_protocol import CONCLUSION_ONLY
from .grpo import run_grpo_reward
from . import NAME


async def interaction_reward(args, sample, **kwargs):
    result = await run_grpo_reward(
        args, sample, response_protocol=CONCLUSION_ONLY, version=NAME, pure_consultation=True,
    )
    attach_turn_quality_if_enabled(args, sample, reward_version=NAME)
    return result


@lru_cache(maxsize=1)
def _full_eval_grpo_config():
    reward_path = Path(__file__).resolve().parents[5] / "configs/reward/grpo.yaml"
    return yaml.safe_load(reward_path.read_text(encoding="utf-8"))["interaction_grpo"]


async def full_eval_reward(args, sample, **kwargs):
    """Use the reference consultation reward for evaluation, including trajectory K coverage."""
    eval_args = copy(args)
    eval_args.interaction_grpo = _full_eval_grpo_config()
    return await run_grpo_reward(
        eval_args, sample, response_protocol=CONCLUSION_ONLY, version=NAME, pure_consultation=True,
    )

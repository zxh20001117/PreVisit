"""Opt-in turn-quality weighting of native Slime GRPO advantages."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite

TURN_QUALITY_KEY = "grpo_turn_quality"
METHOD = "sign_aware_turn_quality"
ADVANTAGE_HOOK_PATH = "previsit.slime.grpo.compute_turn_weighted_advantages"
UNIFORM_ADVANTAGE_HOOK_PATH = "previsit.slime.grpo.compute_turn_uniform_matched_advantages"
_SUPPORTED_REWARDS = ("consultation",)


def _validate_args(args):
    if args.advantage_estimator != "grpo":
        raise ValueError("turn weighting requires native GRPO")
    if not getattr(args, "rewards_normalization", True):
        raise ValueError("turn weighting requires native group reward normalization")
    if getattr(args, "normalize_advantages", False):
        raise ValueError("post-weighting advantage whitening changes signs and zeros")
    if getattr(args, "use_opd", False):
        raise ValueError("post-weighting OPD is not supported by turn-weighted GRPO")


def _score(value):
    if type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1:
        raise ValueError("turn quality must be a finite number in [0, 1]")
    return float(value)


def _reliable(turn):
    if turn["route"] is None:
        # Structural errors are intentional zeros, not judge-service failures.
        if turn["score"] != 0:
            raise ValueError("invalid declarations must have zero reward")
        return True
    judge = turn.get("judge_result")
    if not isinstance(judge, Mapping) or judge.get("judge_status") != "ok":
        return False
    pending = [judge]
    while pending:
        value = pending.pop()
        if isinstance(value, Mapping):
            if "judge_status" in value and value["judge_status"] != "ok":
                return False
            pending.extend(
                item
                for key, item in value.items()
                if key not in {"raw_judge_responses", "raw_response"}
            )
        elif isinstance(value, (list, tuple)):
            pending.extend(value)
    return True


def _spans(info, response_length):
    if (
        not isinstance(info, Mapping)
        or info.get("version") != 1
        or info.get("reward_version") not in _SUPPORTED_REWARDS
        or info.get("response_length") != response_length
        or not isinstance(info.get("spans"), list)
    ):
        raise ValueError("turn qualities missing or invalid after Slime transport")
    seen = set()
    previous_end = 0
    for span in info["spans"]:
        if not isinstance(span, Mapping) or set(span) != {
            "turn_index",
            "token_start",
            "token_end",
            "score",
            "reliable",
        }:
            raise ValueError("invalid turn-quality span fields")
        index, start, end = (
            span[k] for k in ("turn_index", "token_start", "token_end")
        )
        if (
            any(type(v) is not int for v in (index, start, end))
            or index < 0
            or index in seen
            or not previous_end <= start < end <= response_length
        ):
            raise ValueError("turn-quality spans overlap, repeat or exceed response")
        if type(span["reliable"]) is not bool:
            raise ValueError("turn-quality reliability must be boolean")
        _score(span["score"])
        seen.add(index)
        previous_end = end
    return info["spans"]


def _attach_turn_quality(sample, *, reward_version="consultation"):
    record = sample.metadata.get("simu_turn_reward")
    if not isinstance(record, Mapping) or (
        record.get("reward_version") != reward_version or record.get("reward_mode") != "grpo"
    ):
        raise ValueError(f"turn weighting requires scored {reward_version} GRPO metadata")
    length = sample.response_length
    if type(length) is not int or length < 0:
        raise ValueError("invalid GRPO response length")
    mask = sample.loss_mask if sample.loss_mask is not None else [1] * length
    if len(mask) != length or any(value not in (0, 1) for value in mask):
        raise ValueError("GRPO loss mask must be response-aligned and binary")
    turns = {}
    for turn in record["turns"]:
        index = turn["turn_index"]
        if type(index) is not int or index in turns:
            raise ValueError("duplicate or invalid scored turn index")
        turns[index] = turn
    messages = sample.metadata["toolcall_trajectory"]["messages"]
    spans = []
    for message in messages:
        if message["role"] != "assistant":
            continue
        index = message["turn_index"]
        if index not in turns:
            raise ValueError(f"Agent turn has no {reward_version} score")
        turn = turns[index]
        if (
            reward_version == "consultation" and turn["route"] is None
            and turn.get("conclusion_format_error") and turn["score"] == -1.0
        ):
            # Keep the scalar format penalty; the advantage multiplier uses a [0, 1] quality.
            turn = {**turn, "score": 0.0}
        spans.append(
            {
                "turn_index": index,
                "token_start": message["token_start"],
                "token_end": message["token_end"],
                "score": _score(turn["score"]),
                "reliable": _reliable(turn),
            }
        )
    info = {
        "version": 1,
        "reward_version": reward_version,
        "response_length": length,
        "spans": spans,
    }
    _spans(info, length)
    if set(turns) != {span["turn_index"] for span in spans}:
        raise ValueError(f"{reward_version} scores refer to missing Agent turns")
    covered = sum(sum(mask[span["token_start"] : span["token_end"]]) for span in spans)
    if covered != sum(mask):
        raise ValueError("turn qualities do not cover every trainable Agent token")
    metadata = dict(sample.train_metadata or {})
    metadata[TURN_QUALITY_KEY] = info
    sample.train_metadata = metadata
    record["advantage_weighting"] = {
        "method": METHOD,
        "judge_failure": "keep_original_advantage",
    }


def attach_turn_quality_if_enabled(args, sample, *, reward_version):
    """Attach training spans after scalar scoring when the Slime hook is selected."""
    hook = getattr(args, "custom_advantage_function_path", None)
    if hook not in (ADVANTAGE_HOOK_PATH, UNIFORM_ADVANTAGE_HOOK_PATH):
        return
    _validate_args(args)
    for item in sample if isinstance(sample, list) else [sample]:
        _attach_turn_quality(item, reward_version=reward_version)


def _weights(info, mask, reward, *, device, dtype):
    import torch

    if mask.ndim != 1 or not torch.all((mask == 0) | (mask == 1)):
        raise ValueError("GRPO loss mask must be response-aligned and binary")
    spans = _spans(info, mask.numel())
    weights = torch.zeros(mask.numel(), device=device, dtype=dtype)
    covered = torch.zeros(mask.numel(), device=device, dtype=torch.bool)
    for span in spans:
        start, end = span["token_start"], span["token_end"]
        score = span["score"]
        weights[start:end] = (
            (score if reward >= 0 else 1 - score) if span["reliable"] else 1
        )
        covered[start:end] = True
    trainable = mask.to(device=device, dtype=torch.bool)
    if torch.any(trainable & ~covered):
        raise ValueError("turn qualities do not cover every trainable Agent token")
    return weights.masked_fill(~trainable, 0)


def compute_turn_uniform_matched_advantages(args, rollout_data):
    """Match each weighted GRPO rollout's magnitude with uniform token advantages."""
    compute_turn_weighted_advantages(args, rollout_data, uniform=True)


def compute_turn_weighted_advantages(args, rollout_data, *, uniform=False):
    """Weight native GRPO advantages after group normalization, before pg loss."""
    _validate_args(args)
    import torch
    from megatron.core import mpu
    from slime.backends.megatron_utils.cp_utils import slice_log_prob_with_cp
    from slime.utils.ppo_utils import get_grpo_returns

    rewards = rollout_data["rewards"]  # Already centered/scaled by native BatchBuilder.
    kl = rollout_data["kl"]
    lengths = rollout_data["response_lengths"]
    totals = rollout_data["total_lengths"]
    masks = rollout_data["loss_masks"]
    metadata = rollout_data.get("metadata")
    if metadata is None or not (
        len(rewards)
        == len(kl)
        == len(lengths)
        == len(totals)
        == len(masks)
        == len(metadata)
    ):
        raise ValueError("turn-weighted GRPO is missing aligned training metadata")
    if not kl:
        rollout_data["advantages"], rollout_data["returns"] = [], []
        return
    with torch.no_grad():
        reward_tensor = torch.as_tensor(
            rewards, device=kl[0].device, dtype=torch.float32
        )
        if reward_tensor.ndim != 1 or not torch.isfinite(reward_tensor).all():
            raise ValueError("native GRPO rewards must be finite scalars")
        returns = get_grpo_returns(reward_tensor, kl)
        advantages = []
        cp_size = mpu.get_context_parallel_world_size()
        rows = zip(
            rewards, reward_tensor, returns, masks, lengths, totals, metadata, strict=True
        )
        for reward, advantage, target, mask, length, total, info in rows:
            if mask.numel() != length:
                raise ValueError("GRPO loss mask does not match response length")
            # Fully masked/removed samples have no pg contribution or required spans.
            if not mask.any():
                advantages.append(torch.zeros_like(target))
                continue
            if not isinstance(info, Mapping) or TURN_QUALITY_KEY not in info:
                raise ValueError(
                    "turn qualities were lost during Slime DP transport"
                )
            weights = _weights(
                info[TURN_QUALITY_KEY],
                mask,
                reward,
                device=target.device,
                dtype=target.dtype,
            )
            if uniform:
                # Match the mass of the full response before context-parallel slicing.
                advantage = advantage.to(dtype=weights.dtype)
                mask = mask.to(device=weights.device)
                reduction_dtype = torch.promote_types(weights.dtype, torch.float32)
                mass = (advantage * weights).abs().sum(dtype=reduction_dtype)
                per_token = advantage.sign() * mass / mask.sum(dtype=reduction_dtype)
                weights = torch.where(mask.bool(), per_token.to(weights.dtype), 0)
            if cp_size > 1:
                weights = slice_log_prob_with_cp(weights, total, length)
            if weights.shape != target.shape:
                raise ValueError("turn qualities do not match native CP response slice")
            advantages.append(
                weights if uniform else target * weights
            )  # Out of place: preserve native returns.
    rollout_data["advantages"], rollout_data["returns"] = advantages, returns

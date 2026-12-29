"""Consultation turn judges with an independent scalar reward for native GRPO."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from math import fsum, isfinite
from time import perf_counter

from ...output_protocol import (
    SCENE_ACTION,
    current_protocol,
    guidance_sha256,
    using_protocol,
)
from ...reporting import log_reward_sample
from ...routing import REWARD_METADATA_KEY
from ...scoring import _gather, score_sample_turns
from . import grpo_coverage

COMPONENTS = ("chat", "ask", "conclusion", "k_coverage")
ROUTE_COMPONENTS = {
    "chat_style": "chat",
    "consult_pullback": "chat",
    "consult_question": "ask",
    "consult_result": "conclusion",
}
AGGREGATION = "grpo_route_weighted_mean"


@dataclass(frozen=True)
class GRPORewardConfig:
    chat_weight: float | None = 1.0
    ask_weight: float = 1.5
    conclusion_weight: float = 3.0
    k_coverage_weight: float = 1.5
    require_conclusion: bool = True

    @property
    def weights(self) -> dict[str, float]:
        return {
            name: weight
            for name in COMPONENTS
            if (weight := getattr(self, f"{name}_weight")) is not None
        }

    @classmethod
    def from_args(cls, args, *, pure_consultation: bool = False) -> GRPORewardConfig:
        value = getattr(args, "interaction_grpo", None)
        if value is None:
            value = {}
        if not isinstance(value, Mapping) or set(value) - {
            "weights",
            "require_conclusion",
        }:
            raise ValueError("interaction_grpo requires weights/require_conclusion")
        defaults = cls(chat_weight=None) if pure_consultation else cls()
        supplied = value.get("weights", {})
        weights = defaults.weights
        if not isinstance(supplied, Mapping) or set(supplied) - weights.keys():
            raise ValueError(f"GRPO weights must use {'/'.join(weights)}")
        weights.update(supplied)
        for name, weight in weights.items():
            if (
                isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not isfinite(weight)
                or weight < 0
            ):
                raise ValueError(f"GRPO {name} weight must be finite and nonnegative")
        if not any(weights.values()):
            raise ValueError("GRPO requires at least one positive weight")
        required = value.get("require_conclusion", True)
        if type(required) is not bool:
            raise ValueError("GRPO require_conclusion must be boolean")
        return cls(
            chat_weight=float(weights["chat"]) if "chat" in weights else None,
            ask_weight=float(weights["ask"]),
            conclusion_weight=float(weights["conclusion"]),
            k_coverage_weight=float(weights["k_coverage"]),
            require_conclusion=required,
        )


def aggregate_turns(
    turns: list[dict],
    config: GRPORewardConfig,
    *,
    k_coverage_score: float | None = None,
) -> dict:
    """Average within routes, then combine; never select only successful turns."""
    weights = config.weights
    buckets = {name: [] for name in weights}
    pure_consultation = config.chat_weight is None
    invalid_turns = 0
    conclusion_format_errors = 0
    had_consultation = pure_consultation
    for turn in turns:
        scene = "consult" if pure_consultation else turn["user_scene"]
        if scene not in {"chat", "consult"}:
            raise ValueError(f"unknown GRPO user scene: {scene}")
        had_consultation |= scene == "consult"
        route, score = turn["route"], turn["score"]
        if turn.get("conclusion_format_error"):
            if score != -1.0 or route is not None or turn.get("reward_component") != "conclusion":
                raise ValueError("invalid GRPO conclusion must be unjudged and score -1")
            buckets["conclusion"].append(-1.0)
            conclusion_format_errors += 1
            invalid_turns += 1
            continue
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not isfinite(score)
            or not 0 <= score <= 1
        ):
            raise ValueError("GRPO turn scores must be finite in [0, 1]")
        if route is None:
            # Invalid declarations are zero observations, not missing turns.
            # Pure consultation uses the ASK component for unscorable turns.
            if score != 0:
                raise ValueError("an unscorable GRPO turn must have zero reward")
            component = "ask" if scene == "consult" else "chat"
            invalid_turns += 1
        else:
            component = ROUTE_COMPONENTS.get(route)
            if component not in buckets:
                raise ValueError(f"unsupported GRPO route: {route}")
        buckets[component].append(float(score))

    missing_conclusion = (
        config.require_conclusion and had_consultation and not buckets["conclusion"]
    )
    if config.k_coverage_weight > 0 and k_coverage_score is None:
        raise ValueError("enabled GRPO K coverage is missing its trajectory assessment")
    if k_coverage_score is not None:
        if (
            type(k_coverage_score) not in (int, float)
            or not isfinite(k_coverage_score)
            or not 0 <= k_coverage_score <= 1
        ):
            raise ValueError("GRPO K coverage must be finite in [0, 1]")
        buckets["k_coverage"].append(float(k_coverage_score))
    components = {}
    for name, scores in buckets.items():
        missing_required = name == "conclusion" and missing_conclusion
        retain_zero = name == "ask" or (
            name == "conclusion" and config.require_conclusion
        )
        components[name] = {
            "count": len(scores),
            "mean_score": fsum(scores) / len(scores) if scores else None,
            "score": fsum(scores) / len(scores) if scores else 0.0,
            "active": bool(scores) or retain_zero,
            "status": "observed"
            if scores
            else (
                "missing_required"
                if missing_required
                else "zero_unobserved"
                if retain_zero
                else "not_observed"
            ),
            "weight": weights[name],
        }
        if name == "conclusion" and conclusion_format_errors:
            # A later valid declaration must not dilute an earlier format error.
            components[name]["score"] = -1.0
            components[name]["status"] = "format_error"
    active = [item for item in components.values() if item["active"]]
    weight_sum = fsum(item["weight"] for item in active)
    score = (
        fsum(item["weight"] * item["score"] for item in active) / weight_sum
        if weight_sum
        else 0.0
    )
    return {
        "method": AGGREGATION,
        "score": score,
        "components": components,
        "active_weight_sum": weight_sum,
        "require_conclusion": config.require_conclusion,
        "had_consultation": had_consultation,
        "missing_conclusion": bool(missing_conclusion),
        "invalid_turn_count": invalid_turns,
        "conclusion_format_error_count": conclusion_format_errors,
    }


async def _score_sample(args, sample, config: GRPORewardConfig, *, version: str):
    started = perf_counter()
    protocol = (
        sample.metadata.get("toolcall_trajectory", {})
        .get("interaction", {})
        .get("protocol")
    )
    if protocol is not None and (
        {"scene_action_draft": SCENE_ACTION}.get(protocol, protocol) != current_protocol()
    ):
        raise ValueError("GRPO reward protocol does not match the generation entry")
    # Reuse judging only, not PPO token alignment, scalar summation or GAE.
    await score_sample_turns(sample, version=version, response_protocol=current_protocol())
    record = sample.metadata[REWARD_METADATA_KEY]
    coverage = (
        await grpo_coverage.evaluate(sample) if config.k_coverage_weight > 0 else None
    )
    summary = aggregate_turns(
        record["turns"],
        config,
        k_coverage_score=coverage.score if coverage is not None else None,
    )
    summary["k_coverage_assessment"] = (
        asdict(coverage) if coverage is not None else None
    )
    record["reward_mode"] = "grpo"
    record["response_protocol"] = current_protocol()
    record["aggregation"] = AGGREGATION
    record["trajectory_reward"] = summary
    record["reward_config"]["grpo"] = {
        "weights": config.weights,
        "require_conclusion": config.require_conclusion,
        "response_protocol": current_protocol(),
        "protocol_guidance_sha256": guidance_sha256(),
        "k_coverage_prompt_sha256": grpo_coverage.prompt_sha256()
        if coverage is not None
        else None,
    }
    record["rm_duration_seconds"] = perf_counter() - started
    score = summary["score"]
    log_reward_sample(sample, {"score": score})
    # Native reward_key optionally selects a scalar from a dictionary.
    # Neither form contains token_rewards or needs response token ranges.
    reward_key = getattr(args, "reward_key", None)
    return {reward_key: score} if reward_key else score


async def run_grpo_reward(args, sample, *, response_protocol, version, pure_consultation=False):
    """Run the shared scalar reward path with the selected turn strategy."""
    if args.advantage_estimator != "grpo":
        raise ValueError(f"{version.upper()} scalar GRPO reward requires --advantage-estimator grpo")
    config = GRPORewardConfig.from_args(args, pure_consultation=pure_consultation)
    with using_protocol(response_protocol, grpo=True):
        if isinstance(sample, list):
            return list(
                await _gather(_score_sample(args, item, config, version=version) for item in sample)
            )
        return await _score_sample(args, sample, config, version=version)

"""Prepare turns, evaluate the consultation reward and record aligned scores."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, replace
from importlib import import_module
from time import perf_counter
from typing import Any

from previsit.reward.llm_config import get_reward_llm_config

from .judge import JudgeResult
from .routing import (
    REWARD_METADATA_KEY,
    RewardRoute,
    TurnRewardInput,
    build_turn_reward_inputs,
)

Evaluator = Callable[[TurnRewardInput], Awaitable[JudgeResult]]


async def _gather(coroutines):
    """Finish cancellation before propagating a failed evaluator or batch item."""
    tasks = [asyncio.create_task(coro) for coro in coroutines]
    try:
        return await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _evaluate_turn(
    turn: TurnRewardInput, evaluate: Evaluator
) -> JudgeResult | None:
    if turn.route is None:
        return None
    started = perf_counter()
    result = await evaluate(turn)
    if not isinstance(result, JudgeResult):
        raise TypeError("turn evaluator must return JudgeResult")
    return replace(result, duration_seconds=perf_counter() - started)


async def _judge_and_record(sample, turns, strategy, evaluators=None) -> list[float]:
    started = perf_counter()
    configuration = strategy.configuration()
    transport = get_reward_llm_config()
    if transport is not None:
        configuration = {
            **configuration,
            "judge_model": transport.model,
            "reward_llm": transport.to_dict(),
            "reward_llm_sha256": transport.fingerprint(),
        }
    sample.metadata.pop(REWARD_METADATA_KEY, None)
    prepare_turn = getattr(strategy, "prepare_turn", None)
    if prepare_turn is not None:
        turns = [prepare_turn(turn) for turn in turns]
    if evaluators is not None:
        for turn in turns:
            if turn.route is not None and turn.route not in evaluators:
                raise NotImplementedError(f"{turn.route} evaluator is not configured")
    results = await _gather(
        _evaluate_turn(
            turn,
            strategy.evaluate
            if evaluators is None or turn.route is None
            else evaluators[turn.route],
        )
        for turn in turns
    )
    records = []
    state = {}
    for turn, result in zip(turns, results, strict=True):
        records.append(
            {
                **{
                    name: getattr(turn, name)
                    for name in (
                        "turn_index",
                        "user_scene",
                        "previous_user_scene",
                        "user_reward_info",
                        "expected_scene",
                        "declaration",
                        "previous_declaration",
                        "route",
                        "alignment_error",
                    )
                },
                "alignment_score": turn.alignment_score,
                "content_score": result.score if result is not None else None,
                **strategy.score_turn(turn, result, state),
                "judge_result": asdict(result) if result is not None else None,
            }
        )
    scores = [record["score"] for record in records]
    sample.metadata[REWARD_METADATA_KEY] = {
        "version": 4,
        "mechanism_version": strategy.MECHANISM_VERSION,
        "reward_version": strategy.NAME,
        "reward_config": configuration,
        "aggregation": strategy.AGGREGATION,
        "ask_decay": configuration.get("ask_decay"),
        "status": "scored" if turns else "no_scored_turns",
        "initial_turn": "scored_from_init_state",
        "stop_reason": sample.metadata["toolcall_trajectory"].get("stop_reason"),
        "scores": list(scores),
        "turns": records,
        "duration_seconds": perf_counter() - started,
    }
    return scores


def _version(name: str):
    if name not in {"consultation"}:
        raise ValueError(f"unknown interaction reward version: {name}")
    return import_module(f".rubrics.{name}", __package__)


async def score_sample_turns(
    sample: Any,
    *,
    evaluators: Mapping[RewardRoute, Evaluator] | None = None,
    version: str = "consultation",
    response_protocol: str = "conclusion_only",
) -> list[float]:
    strategy = _version(version)
    return await _judge_and_record(
        sample,
        build_turn_reward_inputs(sample, response_protocol=response_protocol),
        strategy,
        evaluators,
    )

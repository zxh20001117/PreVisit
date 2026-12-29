"""Independent P/F/C requests, then programmatic aggregation."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, replace
from time import perf_counter

from previsit.reward.errors import InvalidJudgeResponseError

from ...judge import DEFAULT_JUDGE_SCORE, JudgeResult
from ...output_protocol import is_grpo_judging
from . import correctness, practicality, professionalism

MAX_SCORE = 1.0
AGGREGATION = "shifted_harmonic_mean"
SCORE_OFFSET = 0.5
PFC_WEIGHTS = {"P": 4.0, "F": 4.0, "C": 2.0}
ASSESSMENTS = tuple(PFC_WEIGHTS)
CORRECTNESS_SCORES = correctness.CATEGORY_SCORES


def _pfc_score(dimensions: dict[str, dict]) -> float:
    if is_grpo_judging() and any(item["score"] is None for item in dimensions.values()):
        raise InvalidJudgeResponseError("GRPO conclusion P/F/C cannot be null")
    applicable = [
        (PFC_WEIGHTS[name], item["score"])
        for name, item in dimensions.items()
        if item["score"] is not None
    ]
    if not applicable:
        raise InvalidJudgeResponseError("assessment has no applicable dimensions")
    # Shift before reciprocation so zeros retain the other assessments' signal.
    reciprocal_sum = sum(
        weight / (score + SCORE_OFFSET) for weight, score in applicable
    )
    normalized = sum(weight for weight, _ in applicable) / reciprocal_sum - SCORE_OFFSET
    return MAX_SCORE * min(1.0, max(0.0, normalized))


def aggregate(assessments: dict[str, JudgeResult]) -> JudgeResult:
    if set(assessments) != set(ASSESSMENTS):
        raise ValueError("conclusion requires all three independent assessments")
    dimensions = {
        name: result.details["dimension"]
        for name, result in assessments.items()
        if result.judge_status == "ok"
    }
    status = next(
        (
            result.judge_status
            for result in assessments.values()
            if result.judge_status != "ok"
        ),
        "ok",
    )
    known_scores = [
        item["score"] for item in dimensions.values() if item["score"] is not None
    ]
    # A failed request must not turn a proven clinical zero into positive reward.
    score = (
        _pfc_score(dimensions)
        if status == "ok"
        else min(DEFAULT_JUDGE_SCORE, MAX_SCORE * min(known_scores, default=1.0))
    )
    return JudgeResult(
        score,
        {
            "dimensions": dimensions,
            "dimension_scale": 1,
            "pfc": {name: result.details for name, result in assessments.items()},
            "assessments": {
                name: asdict(result) for name, result in assessments.items()
            },
        },
        judge_status=status,
        attempts=sum(result.attempts for result in assessments.values()),
        raw_judge_responses=[
            text
            for result in assessments.values()
            for text in result.raw_judge_responses
        ],
    )


async def evaluate_pfc(turn, *, evaluate_correctness=None) -> JudgeResult:
    if evaluate_correctness is None:
        evaluate_correctness = correctness.evaluate
    started = perf_counter()
    results = await asyncio.gather(
        practicality.evaluate(turn),
        professionalism.evaluate(turn),
        evaluate_correctness(turn),
    )
    return replace(
        aggregate(dict(zip(("P", "F", "C"), results, strict=True))),
        duration_seconds=perf_counter() - started,
    )

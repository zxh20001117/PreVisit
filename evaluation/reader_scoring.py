"""Replay only the reader's terminal turn through the consultation reward."""

from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from dataclasses import asdict, replace
from types import SimpleNamespace

from previsit.evaluation.reader_history import History, Reference
from previsit.reward.errors import InvalidJudgeResponseError
from previsit.slime.reward.interaction.judge import JudgeResult
from previsit.slime.reward.interaction.output_protocol import CONCLUSION_ONLY, using_protocol
from previsit.slime.reward.interaction.routing import build_turn_reward_inputs
from previsit.slime.reward.interaction.rubrics import consultation
from previsit.slime.reward.interaction.rubrics.consultation import (
    _rubric, consult_result, correctness, practicality, professionalism,
)
from previsit.slime.reward.interaction.rubrics.consultation.grpo import GRPORewardConfig, aggregate_turns
from previsit.slime.user_simulator import simulator_payload


class InvalidReaderConclusion(ValueError):
    """The native terminal router rejected a reader completion."""


def terminal_sample(history: History, reference: Reference, answer: str):
    """Rebuild the visible history, without the reader's forced-conclusion instruction."""
    initial = deepcopy(reference.initialization)
    state = simulator_payload(initial["raw_response"])
    if history.pairs:
        if state["init_query"] != history.opening:
            raise ValueError("reader and simulator openings disagree")
    else:
        # A transcription replaces the opening and the entire dialogue as one message.
        initial["raw_response"] = {**state, "init_query": history.opening}
        initial["content"] = history.opening
    events = []
    for index, (question, reply) in enumerate(history.pairs):
        events.extend([
            dict(role="assistant", turn_index=index, content=question, finish_reason="stop"),
            dict(role="user", turn_index=index, content=reply, inserted=True, success=True,
                 raw_response={"reward_info": {"in_consult_mode": True}}),
        ])
    events.append(dict(role="assistant", turn_index=len(history.pairs), content=answer,
                       finish_reason="stop", tool_calls=False))
    metadata = {
        **reference.extra,
        "source_prompt": [{"role": "user", "content": history.opening}],
        "toolcall_trajectory": {
            "messages": events, "initialization": initial, "interaction": {"protocol": CONCLUSION_ONLY},
            "stop_reason": "conclusion" if "$conclusion$" in answer.lower() else "max_assistant_turns",
        },
    }
    return SimpleNamespace(metadata=metadata, label=reference.label, response=answer)


def _recover_quotes(turn, result):
    """Use the first otherwise valid F response only after strict parsing failed."""
    if result.judge_status != "invalid_response_fallback":
        return result
    parse = professionalism.response_parser(turn, flag_nonverbatim_evidence=True)
    for text in result.raw_judge_responses:
        try:
            parsed = parse(text)
        except (InvalidJudgeResponseError, json.JSONDecodeError):
            continue
        if parsed.details.get("evidence_quote_mismatches"):
            return replace(result, score=parsed.score, details=parsed.details, judge_status="ok")
    return result


async def _retry_axis(axis, turn):
    if axis == "F":
        return await _rubric.assess(
            professionalism.build_messages(turn),
            professionalism.response_parser(turn, flag_nonverbatim_evidence=True),
        )
    return await {"P": practicality, "C": correctness}[axis].evaluate(turn)


async def score(history: History, reference: Reference, answer: str, previous=None):
    """Return native subassessments. A retry reuses every successful axis."""
    sample = terminal_sample(history, reference, answer)
    with using_protocol(CONCLUSION_ONLY, grpo=True):
        inputs = build_turn_reward_inputs(sample, response_protocol=CONCLUSION_ONLY)
        turn = consultation.prepare_turn(inputs[-1])
        if turn.route != "consult_result":
            raise InvalidReaderConclusion("reader response is not a valid terminal conclusion")
        if previous is None:
            result = await consultation.evaluate(turn)
            axes = {k: JudgeResult(**v) for k, v in result.details["assessments"].items()}
            axes["F"] = _recover_quotes(turn, axes["F"])
        else:
            axes = {k: JudgeResult(**v) for k, v in previous.items()}
            missing = [k for k, v in axes.items() if v.judge_status != "ok"]
            retry = await asyncio.gather(*(_retry_axis(k, turn) for k in missing))
            axes.update(zip(missing, retry, strict=True))

        combined = consult_result.aggregate(axes)
        terminal = dict(user_scene=turn.user_scene, route=turn.route, declaration=turn.declaration,
                        **consultation.score_turn(turn, combined, {}))
        config = GRPORewardConfig(chat_weight=None, k_coverage_weight=0)
        conclusion = aggregate_turns([terminal], config)["components"]["conclusion"]
    return {"conclusion": conclusion, "assessments": {k: asdict(v) for k, v in axes.items()}}


def metrics(record):
    """Use observed component scores only. A fallback reward is never a measured F."""
    axes = record["assessments"]
    scores = {k: v["score"] if v["judge_status"] == "ok" else None for k, v in axes.items()}
    scores["Dx"] = None
    if scores["F"] is not None:
        scores["Dx"] = axes["F"]["details"]["subdimensions"]["diagnosis_reasonableness"]["score"]
    return scores

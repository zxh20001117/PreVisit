"""Consultation evidence, prompt and parsing helpers; transport remains in shared judge."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from previsit.interaction.conclusion_tool import (
    CONCLUSION_TOOL,
    parse_conclusion_tool,
)
from previsit.interaction.response_marker import visible_assistant_content
from previsit.reward.errors import InvalidJudgeResponseError

from ... import judge
from ...judge import JudgeResult, Messages
from ...output_protocol import adapt_prompt, current_protocol
from ...routing import patient_record

PROMPTS = (
    "practicality",
    "professionalism",
    "correctness",
    "consult_question",
)
CLINICAL_PROMPTS = {"professionalism", "consult_question"}


@lru_cache(maxsize=len(PROMPTS))
def prompt(name: str) -> str:
    if name not in PROMPTS:
        raise ValueError(f"unknown consultation prompt: {name}")
    folder = Path(__file__).parent / "prompts"
    body = (folder / f"{name}.md").read_text(encoding="utf-8")
    if name in CLINICAL_PROMPTS:
        body = (
            (folder / "clinical_context.md").read_text(encoding="utf-8") + "\n\n" + body
        )
    return body


def prompt_hashes(names: tuple[str, ...] = PROMPTS) -> dict[str, str]:
    return {name: sha256(prompt(name).encode("utf-8")).hexdigest() for name in names}


def messages(name: str, payload: dict, *, rubric: str | None = None) -> Messages:
    text = prompt(name) if rubric is None else rubric
    return [
        {"role": "system", "content": adapt_prompt(text, assessment=name)},
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        },
    ]


def visible_history(turn) -> list[dict]:
    """Keep historical actions, but exclude reasoning, current answer and future."""
    history = [
        {key: message[key] for key in ("role", "content", "img") if key in message}
        for message in turn.rollout.source_prompt
        if message["role"] in {"user", "assistant"}
    ]
    for event in turn.rollout.events:
        if event["turn_index"] >= turn.turn_index:
            break
        message = {"role": event["role"], "content": event["content"]}
        if event["role"] == "assistant":
            record = event["record"]
            if current_protocol() == CONCLUSION_TOOL:
                declaration = parse_conclusion_tool(record)
                message["content"] = declaration["content"]
                if declaration["action"] == "conclusion" and not declaration["error"]:
                    message["agent_declaration"] = {"action": "conclusion", "scene": "consult"}
            else:
                message["content"] = visible_assistant_content(
                    record.get("parsed_content", record["content"])
                )
        elif "img" in event:
            message["img"] = event["img"]
        history.append(message)
    return history


def payload(turn) -> dict:
    return {"history": visible_history(turn), "current_response": turn.response}


def clinical_payload(turn, *, include_response: bool = True) -> dict:
    value = {
        "history": visible_history(turn),
        "references": {"patient_record": patient_record(turn)},
    }
    if include_response:
        value["current_response"] = turn.response
    requirements = consultation_requirements(turn)
    if requirements is not None:
        value["references"]["consultation_requirements"] = requirements
    return value


def consultation_goal(turn) -> str | None:
    """Optional original chief complaint, supplied through the native private label."""
    reference = turn.rollout.label
    if reference is None:
        return None
    if not isinstance(reference, dict):
        raise TypeError("Consultation label must be an object")
    if "consultation_goal" not in reference:
        return None
    goal = reference["consultation_goal"]
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("consultation_goal must be nonempty text")
    return goal


def consultation_requirements(turn) -> list[dict] | None:
    """Read native label references; never fall back to simulator metadata."""
    field = "consultation_requirements"
    reference = turn.rollout.label
    if reference is None:
        return None
    if not isinstance(reference, dict) or field not in reference:
        raise ValueError(
            "Consultation label must be an object containing consultation_requirements"
        )
    groups = reference[field]
    if not isinstance(groups, list) or not groups:
        raise ValueError("consultation_requirements must be a nonempty list")
    ids = set()
    for group in groups:
        if not isinstance(group, dict) or set(group) != {
            "id",
            "category",
            "purpose",
            "applies_when",
            "ask_points",
        }:
            raise ValueError("invalid consultation requirement fields")
        if any(
            not isinstance(group[key], str) or not group[key].strip()
            for key in ("id", "category", "purpose", "applies_when")
        ):
            raise ValueError("consultation requirement text must be nonempty")
        if group["id"] in ids or group["category"] not in {"安全", "关键", "补充"}:
            raise ValueError(
                "duplicate consultation requirement ID or invalid category"
            )
        ids.add(group["id"])
        points = group["ask_points"]
        if (
            not isinstance(points, list)
            or not points
            or any(not isinstance(point, str) or not point.strip() for point in points)
        ):
            raise ValueError("ask_points must contain nonempty text")
        if len(set(points)) != len(points):
            raise ValueError("duplicate atomic point within one requirement")
    return deepcopy(groups)


def object_fields(text: str, keys: set[str]) -> dict:
    value = json.loads(text)
    if not isinstance(value, dict) or set(value) != keys:
        raise InvalidJudgeResponseError(f"expected fields: {sorted(keys)}")
    return value


def reason(value: dict, key: str = "reason") -> str:
    text = value.get(key)
    if not isinstance(text, str) or not text.strip():
        raise InvalidJudgeResponseError(f"a nonempty {key} is required")
    return text


def dimension(value, *, nullable: bool, scale: int = 1) -> dict:
    if not isinstance(value, dict) or set(value) != {"score", "reason"}:
        raise InvalidJudgeResponseError("dimension requires score and reason")
    score = value["score"]
    if score is None:
        if not nullable:
            raise InvalidJudgeResponseError("required dimension cannot be null")
    elif type(score) not in ((int,) if scale == 2 else (int, float)) or score not in (
        0,
        scale / 2,
        scale,
    ):
        raise InvalidJudgeResponseError(
            f"score must be 0, {scale / 2:g}, {scale} or permitted null"
        )
    reason(value)
    return value


def parse_dimensions(text: str, names: tuple[str, ...], *, nullable=()) -> dict:
    values = object_fields(text, {"dimensions"})["dimensions"]
    if not isinstance(values, dict) or set(values) != set(names):
        raise InvalidJudgeResponseError("judge dimension names do not match rubric")
    return {
        name: dimension(values[name], nullable=name in nullable, scale=2)
        for name in names
    }


def minimum(scores) -> float:
    applicable = [score for score in scores if score is not None]
    if not applicable:
        raise InvalidJudgeResponseError("assessment has no applicable dimensions")
    return min(applicable)


async def assess(request: Messages, parser) -> JudgeResult:
    started = perf_counter()
    result = await judge.judge_messages(request, parser)
    if result.duration_seconds is not None:
        return result
    return replace(result, duration_seconds=perf_counter() - started)

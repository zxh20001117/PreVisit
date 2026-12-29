"""One trajectory-level K coverage assessment, used only by GRPO."""

from __future__ import annotations

import json
from functools import lru_cache, partial
from hashlib import sha256
from math import expm1
from pathlib import Path

from previsit.interaction.conclusion_tool import (
    CONCLUSION_TOOL,
    parse_conclusion_tool,
)
from previsit.interaction.response_marker import visible_assistant_content
from previsit.reward.errors import InvalidJudgeResponseError

from ...judge import JudgeResult
from ...output_protocol import adapt_prompt, current_protocol
from ...routing import build_turn_reward_inputs, patient_record
from . import _rubric

SCORE_TRANSFORM_TAU = 0.4


@lru_cache(maxsize=1)
def prompt() -> str:
    return (Path(__file__).parent / "prompts/grpo_k_coverage.md").read_text(
        encoding="utf-8"
    )


def prompt_sha256() -> str:
    return sha256(prompt().encode("utf-8")).hexdigest()


def atomic_requirements(groups: list[dict]) -> list[dict]:
    """Keep every reference ask_point as a fixed, independently scored unit."""
    if not isinstance(groups, list) or not groups:
        raise ValueError("K coverage requires nonempty reference groups")
    atoms = []
    seen = set()
    for group in groups:
        if not isinstance(group, dict):
            raise TypeError("K reference group must be an object")
        identity = group.get("id")
        points = group.get("ask_points")
        if (
            not isinstance(identity, str) or not identity.strip() or identity in seen
            or not isinstance(points, list) or not points
            or any(not isinstance(p, str) or not p.strip() for p in points)
        ):
            raise ValueError("K groups require unique IDs and nonempty text ask_points")
        seen.add(identity)
        for index, point in enumerate(points):
            atoms.append({
                "id": f"{identity}::ask_points[{index}]",
                "parent_id": identity,
                "category": group["category"],
                "purpose": group["purpose"],
                "applies_when": group["applies_when"],
                "ask_point": point,
            })
    return atoms


def build_messages(sample):
    turns = build_turn_reward_inputs(sample, response_protocol=current_protocol())
    if not turns:
        reference = getattr(sample, "label", None)
        if (
            not isinstance(reference, dict)
            or not isinstance(reference.get("consultation_requirements"), list)
            or not reference["consultation_requirements"]
        ):
            raise ValueError("GRPO K coverage requires label K references")
        return None, tuple(
            atom["id"] for atom in atomic_requirements(reference["consultation_requirements"])
        )
    anchor = turns[-1]
    requirements = _rubric.consultation_requirements(anchor)
    goal = _rubric.consultation_goal(anchor)
    case = patient_record(anchor)
    if requirements is None or goal is None or case is None:
        raise ValueError(
            "GRPO K coverage requires label K references, chief complaint and patient record"
        )
    history = [
        {"role": m["role"], "content": m["content"], "turn_index": None}
        for m in anchor.rollout.source_prompt
        if m["role"] in {"user", "assistant"}
    ]
    for event in anchor.rollout.events:
        record = event["record"]
        content = (
            (parse_conclusion_tool(record)["content"]
             if current_protocol() == CONCLUSION_TOOL
             else visible_assistant_content(record.get("parsed_content", event["content"])))
            if event["role"] == "assistant"
            else event["content"]
        )
        history.append(
            {
                "role": event["role"],
                "content": content,
                "turn_index": event["turn_index"],
            }
        )
    atoms = atomic_requirements(requirements)
    value = {
        "patient_record": case,
        "consultation_goal": goal,
        "consultation_requirements": atoms,
        "history": history,
    }
    return [
        {"role": "system", "content": adapt_prompt(prompt())},
        {
            "role": "user",
            "content": json.dumps(value, ensure_ascii=False, separators=(",", ":")),
        },
    ], tuple(atom["id"] for atom in atoms)


def parse_response(text: str, *, expected_ids: tuple[str, ...]) -> JudgeResult:
    value = _rubric.object_fields(text, {"requirements"})
    items = value["requirements"]
    if not isinstance(items, list):
        raise InvalidJudgeResponseError("K coverage requirements must be a list")
    seen = set()
    for item in items:
        if not isinstance(item, dict) or set(item) != {
            "id",
            "covered",
            "evidence",
            "reason",
        }:
            raise InvalidJudgeResponseError("invalid K coverage item fields")
        identity = item["id"]
        if (
            not isinstance(identity, str)
            or identity not in expected_ids
            or identity in seen
        ):
            raise InvalidJudgeResponseError("unknown or duplicate K coverage ID")
        seen.add(identity)
        if type(item["covered"]) is not bool:
            raise InvalidJudgeResponseError("K covered must be boolean")
        evidence = item["evidence"]
        if not isinstance(evidence, list) or any(
            not isinstance(e, str) or not e.strip() for e in evidence
        ):
            raise InvalidJudgeResponseError("K evidence must be text excerpts")
        if item["covered"] is True and not evidence:
            raise InvalidJudgeResponseError("covered K requires dialogue evidence")
        _rubric.reason(item)
    if seen != set(expected_ids):
        raise InvalidJudgeResponseError("K coverage must assess every reference ask_point")
    total_count = len(expected_ids)
    covered_count = sum(item["covered"] is True for item in items)
    raw_coverage_rate = covered_count / total_count if total_count else 0.0
    score = expm1(-raw_coverage_rate / SCORE_TRANSFORM_TAU) / expm1(-1.0 / SCORE_TRANSFORM_TAU)
    return JudgeResult(
        score,
        {
            "score": score,
            "reason": f"{covered_count}/{total_count} reference ask_points covered",
            "coverage_unit": "ask_point",
            "raw_coverage_rate": raw_coverage_rate,
            "score_transform": "normalized_exponential",
            "score_transform_tau": SCORE_TRANSFORM_TAU,
            "total_count": total_count,
            "covered_count": covered_count,
            "requirements": items,
        },
    )


async def evaluate(sample) -> JudgeResult:
    messages, ids = build_messages(sample)
    if messages is None:
        return JudgeResult(
            0,
            {
                "score": 0,
                "reason": "empty trajectory",
                "coverage_unit": "ask_point",
                "raw_coverage_rate": 0.0,
                "score_transform": "normalized_exponential",
                "score_transform_tau": SCORE_TRANSFORM_TAU,
                "total_count": len(ids),
                "covered_count": 0,
                "requirements": [
                    {
                        "id": identity,
                        "covered": False,
                        "evidence": [],
                        "reason": "empty trajectory",
                    }
                    for identity in ids
                ],
            },
        )
    return await _rubric.assess(messages, partial(parse_response, expected_ids=ids))

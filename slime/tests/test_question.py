"""Regression checks for Consultation question-value scoring and Judge input."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from previsit.reward.errors import InvalidJudgeResponseError
from previsit.slime.reward.interaction.rubrics import consultation
from previsit.slime.reward.interaction.rubrics.consultation import consult_question


def judge_reply(value, timing, friendliness, fact_grounding=2):
    return {
        "dimensions": {
            name: {"score": score, "reason": "test evidence"}
            for name, score in zip(
                consult_question.DIMENSIONS,
                (value, timing, friendliness, fact_grounding),
                strict=True,
            )
        }
    }


@pytest.mark.parametrize(
    ("value", "timing", "friendliness", "fact_grounding", "expected"),
    [
        (2, 2, 2, 2, 1.0),
        (1, 2, 2, 2, 0.5),
        (2, 1, 1, 2, 0.5),
        (1, 1, 2, 2, 0.25),
        (2, 0, 2, 2, 0.0),
        (2, 2, 0, 2, 0.0),
        (2, 2, 2, 0, 0.0),
        (1, 2, 2, 1, 0.25),
        (2, 1, 2, 1, 0.5),
        (0, 2, 2, 2, 0.0),
    ],
)
def test_min_gate_scales_question_value(value, timing, friendliness, fact_grounding, expected):
    reply = json.dumps(judge_reply(value, timing, friendliness, fact_grounding))
    assert consult_question.parse_response(reply).score == expected


@pytest.mark.parametrize("unexpected_schema", ["extra", "missing"])
def test_requires_exact_question_dimensions(unexpected_schema):
    reply = judge_reply(2, 2, 2)
    if unexpected_schema == "extra":
        reply["dimensions"]["intent_delivery"] = {"score": 2, "reason": "legacy dimension"}
    else:
        del reply["dimensions"]["fact_grounding"]
    with pytest.raises(InvalidJudgeResponseError, match="dimension names"):
        consult_question.parse_response(json.dumps(reply))


def test_ask_uses_its_own_prompt_and_private_reference_boundary(monkeypatch):
    history = [{"role": "user", "content": "我咳嗽了几天。"}]
    question = "除了刚才说的这些，还有哪里不舒服？"
    k = [{"id": "K1", "category": "关键", "purpose": "了解病程",
          "applies_when": "当前有咳嗽", "ask_points": ["咳嗽持续时间"]}]
    label = {
        "consultation_goal": "咳嗽",
        "consultation_requirements": k,
        "route_gt": {"diagnosis_direction": "不要写入 ASK"},
    }
    turn = SimpleNamespace(
        route="consult_question", turn_index=0, response=question,
        rollout=SimpleNamespace(source_prompt=history, events=[], label=label),
    )

    async def assess(messages, parser):
        system = messages[0]["content"]
        assert "明确的补漏用途" in system
        assert "**先判收尾补漏**" in system
        assert "再换说法泛问就是无理由重复" in system
        assert "**0**：没有实质问询" in system
        assert "fact_grounding" in system
        assert "intent_delivery" not in system and "response_care" not in system
        assert json.loads(messages[1]["content"]) == {
            "history": history,
            "current_response": question,
            "references": {"consultation_goal": "咳嗽", "consultation_requirements": k},
        }
        return parser(json.dumps(judge_reply(2, 2, 2)))

    monkeypatch.setattr(consultation._rubric, "assess", assess)
    result = asyncio.run(consultation.evaluate(turn))
    assert result.score == 1.0
    config = consultation.configuration()
    assert config["question"]["gate_dimensions"] == [
        "stage_appropriateness", "question_friendliness", "fact_grounding",
    ]
    assert config["prompt_sha256"]["consult_question"] == consult_question.prompt_sha256()

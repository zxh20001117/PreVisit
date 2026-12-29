"""Fixed atomic denominators and retained ASK interaction gates; no API calls."""

import asyncio
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from previsit.reward.errors import InvalidJudgeResponseError
from previsit.slime.reward.interaction.rubrics.consultation import (
    grpo_coverage,
)


def groups():
    return [
        {"id": "K1", "category": "关键", "purpose": "用药", "applies_when": "当前用药",
         "ask_points": ["具体药名", "每次剂量", "每日频次"]},
        {"id": "K2", "category": "安全", "purpose": "风险", "applies_when": "当前症状",
         "ask_points": ["是否胸痛"]},
    ]


def test_each_small_point_counts_once_across_parent_groups():
    source = groups()
    before = deepcopy(source)
    atoms = grpo_coverage.atomic_requirements(source)
    assert source == before
    ids = tuple(a["id"] for a in atoms)
    assert ids == ("K1::ask_points[0]", "K1::ask_points[1]", "K1::ask_points[2]", "K2::ask_points[0]")
    items = [
        {"id": identity, "covered": i == 0, "evidence": ["assistant：药名？"] if i == 0 else [],
         "reason": "该小点命中" if i == 0 else "没有该小点证据"}
        for i, identity in enumerate(ids)
    ]
    result = grpo_coverage.parse_response(json.dumps({"requirements": items}), expected_ids=ids)
    assert result.score == pytest.approx(0.506298046)  # Transform 1/4, not 1/2 from parent groups.
    assert result.details["raw_coverage_rate"] == 0.25
    assert result.details["score_transform"] == "normalized_exponential"
    assert result.details["score_transform_tau"] == 0.4
    assert result.details["total_count"] == 4
    assert result.details["covered_count"] == 1
    assert result.details["coverage_unit"] == "ask_point"
    for invalid in (items[:-1], items + [items[0]], [dict(items[0], id="K1")] + items[1:]):
        with pytest.raises(InvalidJudgeResponseError):
            grpo_coverage.parse_response(json.dumps({"requirements": invalid}), expected_ids=ids)


def test_empty_trajectory_uses_all_atoms_without_a_judge(monkeypatch):
    monkeypatch.setattr(grpo_coverage, "build_turn_reward_inputs", lambda *a, **kw: [])
    sample = SimpleNamespace(label={"consultation_requirements": groups()})
    result = asyncio.run(grpo_coverage.evaluate(sample))
    assert result.score == 0
    assert result.details["total_count"] == 4
    assert len(result.details["requirements"]) == 4
    assert result.details["raw_coverage_rate"] == 0
    assert result.details["score_transform"] == "normalized_exponential"
    assert result.details["score_transform_tau"] == 0.4


@pytest.mark.parametrize("covered,total,expected", [
    (0, 4, 0), (1, 100, 0.026898011), (4, 100, 0.103672542),
    (9, 100, 0.219501567), (20, 100, 0.428655529),
    (40, 100, 0.688648249), (80, 100, 0.941987783), (4, 4, 1),
])
def test_exponential_applies_once_after_atomic_counting(covered, total, expected):
    from previsit.slime.reward.interaction.rubrics.consultation import grpo

    ids = tuple(f"K1::ask_points[{i}]" for i in range(total))
    items = [{"id": key, "covered": i < covered, "evidence": ["user：已明确"] if i < covered else [],
              "reason": "逐项核对"} for i, key in enumerate(ids)]
    result = grpo_coverage.parse_response(json.dumps({"requirements": items}), expected_ids=ids)
    assert result.score == pytest.approx(expected)
    assert result.details["raw_coverage_rate"] == covered / total
    summary = grpo.aggregate_turns([
        {"user_scene": "consult", "route": "consult_question", "score": 0.8},
        {"user_scene": "consult", "route": "consult_result", "score": 0.6},
    ], grpo.GRPORewardConfig(), k_coverage_score=result.score)
    assert summary["score"] == pytest.approx((1.5 * 0.8 + 3 * 0.6 + 1.5 * expected) / 6)


def test_judge_receives_all_atoms_with_parent_context(monkeypatch):
    sample = SimpleNamespace()
    anchor = SimpleNamespace(rollout=SimpleNamespace(source_prompt=[], events=[]))
    monkeypatch.setattr(grpo_coverage, "build_turn_reward_inputs", lambda *a, **kw: [anchor])
    monkeypatch.setattr(grpo_coverage._rubric, "consultation_requirements", lambda _: groups())
    monkeypatch.setattr(grpo_coverage._rubric, "consultation_goal", lambda _: "症状")
    monkeypatch.setattr(grpo_coverage, "patient_record", lambda _: {"病历": "私有参考"})
    messages, ids = grpo_coverage.build_messages(sample)
    sent = json.loads(messages[1]["content"])["consultation_requirements"]
    assert len(sent) == len(ids) == 4
    assert [a["ask_point"] for a in sent] == ["具体药名", "每次剂量", "每日频次", "是否胸痛"]
    assert sent[1]["parent_id"] == "K1" and sent[1]["purpose"] == "用药"

"""Consultation conclusion format penalties reach the scalar without charging ASK."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from previsit.interaction.conclusion_marker import parse_conclusion_marker
from previsit.slime.reward.interaction.output_protocol import using_protocol
from previsit.slime.reward.interaction.routing import TurnRewardInput
from previsit.slime.reward.interaction.rubrics import consultation
from previsit.slime.reward.interaction.rubrics.consultation import grpo


def turn(text):
    declaration = parse_conclusion_marker(text)
    return TurnRewardInput(
        turn_index=0, user_scene="consult", previous_user_scene=None,
        expected_scene="consult", declaration=declaration,
        route=None if declaration["error"] else "consult_question",
        alignment_error=declaration["error"], history=[], response=declaration["content"],
        record={"content": text}, extra_info={}, rollout=SimpleNamespace(), user_reward_info={},
    )


@pytest.mark.parametrize("text", [
    "前言$conclusion$总结", "$conclusion$总结$conclusion$重复", "$conclusion$",
    "$conclusion$总结$CHAT$正文", "$conclusion 总结", "$concluson$总结",
    "$CONCLUSION 正文", "$CONSULT,CONCLUSION$总结", "<conclusion>总结</conclusion>",
])
def test_format_errors_are_negative_conclusion_without_touching_raw_text(text):
    original = turn(text)
    before = deepcopy(original.record)
    with using_protocol("conclusion_only", grpo=True):
        prepared = consultation.prepare_turn(original)
        assert prepared.route is None  # No Judge is scheduled for this turn.
        penalty = consultation.score_turn(prepared, None, {})
        assert penalty["score"] == -1
        summary = grpo.aggregate_turns(
            [{"user_scene": "consult", "route": prepared.route, **penalty}],
            grpo.GRPORewardConfig(), k_coverage_score=0.4,
        )
    assert original.record == before
    assert summary["components"]["conclusion"]["score"] == -1
    assert summary["components"]["ask"]["count"] == 0
    assert summary["score"] == pytest.approx((-3 + 1.5 * 0.4) / 6)


@pytest.mark.parametrize("text", ["请问目前有什么症状？", "建议及时就诊。", "价格约$50。"])
def test_plain_ask_is_not_inferred_to_be_a_bad_conclusion(text):
    with using_protocol("conclusion_only", grpo=True):
        prepared = consultation.prepare_turn(turn(text))
        assert prepared.route == "consult_question"


def test_later_valid_conclusion_cannot_average_away_a_format_failure():
    bad = {"user_scene": "consult", "route": None, "score": -1.0,
           "reward_component": "conclusion", "conclusion_format_error": "late_marker"}
    good = {"user_scene": "consult", "route": "consult_result", "score": 1.0}
    result = grpo.aggregate_turns([bad, good], grpo.GRPORewardConfig(), k_coverage_score=1)
    assert result["components"]["conclusion"]["score"] == -1
    assert result["conclusion_format_error_count"] == 1

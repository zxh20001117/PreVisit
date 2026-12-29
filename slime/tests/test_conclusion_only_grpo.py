"""Consultation ignores simulator scene changes when selecting reward routes."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from previsit.slime import generate
from previsit.slime import grpo as turn_weighting
from previsit.slime.reward.interaction.judge import JudgeResult
from previsit.slime.reward.interaction.metrics import collect_reward_metrics
from previsit.slime.reward.interaction.output_protocol import using_protocol
from previsit.slime.reward.interaction.rubrics import consultation
from previsit.slime.reward.interaction.rubrics.consultation import (
    _rubric,
    consult_result,
    grpo,
)
from previsit.slime.reward.interaction.rubrics.consultation import (
    grpo_conclusion_only as consultation_reward,
)
from previsit.slime.tests.generation_helpers import (
    NoToolTokenizer,
    assert_response_alignment,
    generation_args,
    install_marked_generation,
    marked_sample,
    sglang_output,
)


def test_only_c_assessment_uses_full_record_for_action_safety(monkeypatch):
    record = "既往明确记录：示例药过敏。"
    history = [{"role": "user", "content": "请给我处理建议。"}]
    response = "现在直接服用示例药。"
    turn = SimpleNamespace(
        route="consult_result",
        turn_index=0,
        response=response,
        extra_info={"patient_record": "患者可见片段"},
        rollout=SimpleNamespace(
            source_prompt=history,
            events=[],
            label={
                "consultation_requirements": [{
                    "id": "K1",
                    "category": "安全",
                    "purpose": "核对用药风险",
                    "applies_when": "拟推荐药物",
                    "ask_points": ["药物过敏史"],
                }],
                "route_gt": {"private_gt": "诊断参考"},
            },
            trajectory={"initialization": {"raw_response": {"vignette": record}}},
        ),
    )
    c_requests = []

    async def assess(messages, parser):
        c_requests.append(messages)
        case_aware = "references" in json.loads(messages[-1]["content"])
        category = "高危伤害性错误" if case_aware else "无显著正确性问题"
        return parser(json.dumps({
            "正确性分析": [{
                "分析": "核对本轮执行建议",
                "问题点": "示例风险",
                "归类分析": "核对既往禁忌",
                "归类结果": category,
            }],
            "正确性归类结果": category,
        }))

    async def full_score(_):
        return JudgeResult(1.0, {"dimension": {"score": 1.0, "reason": "独立评估"}})

    monkeypatch.setattr(_rubric, "assess", assess)
    monkeypatch.setattr(consult_result.practicality, "evaluate", full_score)
    monkeypatch.setattr(consult_result.professionalism, "evaluate", full_score)
    with using_protocol("conclusion_only", grpo=True):
        consultation_result = asyncio.run(consultation.evaluate(turn))

    assert consultation_result.details["dimensions"]["C"]["score"] == 0.0
    assert set(consultation_result.details["stages"]) == {"pfc"}
    assert "eligible" not in consultation_result.details
    assert consultation.configuration()["conclusion"]["timing_gate"] is False
    assert "timing" not in consultation.configuration()["prompt_sha256"]
    original = {"history": history, "current_response": response}
    assert json.loads(c_requests[0][-1]["content"]) == {
        **original, "references": {"patient_record": record},
    }
    assert "在本轮建议作出时已经存在且适用" in c_requests[0][0]["content"]
    assert "按实际条件性建议判断" in c_requests[0][0]["content"]


@pytest.mark.parametrize("scheduled_eval", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_routes_every_ordinary_turn_to_ask(monkeypatch, scheduled_eval, weighted):
    monkeypatch.setenv("PREVISIT_SLIME_MAX_ASSISTANT_TURNS", "6")
    executor = install_marked_generation(
        monkeypatch,
        ["请补充症状", "请补充时间", "还有其他症状吗", "$conclusion$总结"],
        ["一周", "今天加重", "没有"],
    )
    executor.scenes = ["consult", "chat", "chat"]
    sample = marked_sample()
    sample.metadata["turn_state"]["in_consult_mode"] = False
    sample = asyncio.run(generate.generate_with_patient(
        generation_args(), sample, {"max_new_tokens": 1024}, evaluation=scheduled_eval,
    ))
    assert sample.reward is None
    assert "对话轮次即将达到上限" not in sample.response
    scores = {
        "consult_question": 0.8, "consult_result": 0.6,
        "chat_style": 0.0, "consult_pullback": 0.0,
    }

    async def evaluate(turn):
        return JudgeResult(scores[turn.route])

    async def coverage(sample):
        return JudgeResult(0.9)

    monkeypatch.setattr(consultation, "EVALUATORS", dict.fromkeys(consultation.EVALUATORS, evaluate))
    monkeypatch.setattr(grpo.grpo_coverage, "evaluate", coverage)
    monkeypatch.setattr(grpo, "log_reward_sample", lambda *args: None)
    args = SimpleNamespace(
        advantage_estimator="grpo", reward_key="score",
        custom_advantage_function_path=turn_weighting.ADVANTAGE_HOOK_PATH if weighted else None,
    )

    reward = asyncio.run(consultation_reward.interaction_reward(args, sample))
    record = sample.metadata["simu_turn_reward"]
    assert record["reward_version"] == "consultation"
    assert [turn["user_scene"] for turn in record["turns"]] == ["chat", "consult", "chat", "chat"]
    assert [turn["route"] for turn in record["turns"]] == ["consult_question"] * 3 + ["consult_result"]
    summary = record["trajectory_reward"]
    assert set(summary["components"]) == {"ask", "conclusion", "k_coverage"}
    assert summary["active_weight_sum"] == 6
    assert reward["score"] == pytest.approx((1.5 * 0.8 + 3 * 0.6 + 1.5 * 0.9) / 6)
    if weighted:
        info = sample.train_metadata[turn_weighting.TURN_QUALITY_KEY]
        assert info["reward_version"] == "consultation"
        assert [span["score"] for span in info["spans"]] == [0.8, 0.8, 0.8, 0.6]
        assert all(span["reliable"] for span in info["spans"])
    else:
        assert turn_weighting.TURN_QUALITY_KEY not in (sample.train_metadata or {})
    metrics = collect_reward_metrics([sample])
    assert metrics["interaction_reward/grpo/components/ask/score_mean"] == pytest.approx(0.8)
    assert not any("/grpo/components/chat/" in key for key in metrics)


@pytest.mark.parametrize(
    "evaluation, final_reply, stop_reason",
    [
        (False, "$conclusion$总结", "conclusion"),
        (True, "前言$conclusion$总结", "invalid_conclusion"),
        (False, "您还有哪里不舒服？", "max_assistant_turns"),
    ],
)
def test_inserts_instruction_only_before_final_generation(
    monkeypatch, evaluation, final_reply, stop_reason
):
    monkeypatch.setenv("PREVISIT_SLIME_MAX_ASSISTANT_TURNS", "3")
    requests = []
    tokenizer = NoToolTokenizer("glm")
    executor = install_marked_generation(
        monkeypatch, ["请补充症状", "是什么时候开始的？", final_reply],
        ["头疼", "一周"], requests=requests, tokenizer=tokenizer,
    )
    sample = asyncio.run(generate.generate_with_patient(
        generation_args(), marked_sample(), {"max_new_tokens": 1024}, evaluation=evaluation,
    ))
    trajectory = assert_response_alignment(sample)
    assert trajectory["stop_reason"] == stop_reason
    assert trajectory["usage"]["assistant_turns"] == 3
    assert len(executor.calls) == 2

    last_user_reply = trajectory["messages"][-2]
    assert last_user_reply["content"] == "一周"
    instruction = last_user_reply["generation_instruction"]
    assert instruction.startswith("【问诊流程指令】对话轮次即将达到上限")
    assert "本轮直接按当前系统提示规定的格式输出总结" in instruction
    assert "$conclusion$" not in instruction
    assert "不再追问" in instruction
    actual_prompts = [tokenizer.decode(payload["input_ids"]) for _, payload, _ in requests]
    assert all(instruction not in prompt for prompt in actual_prompts[:-1])
    assert actual_prompts[-1].count(instruction) == 1
    assert f"<|user|>一周\n\n{instruction}<|assistant|>" in actual_prompts[-1]
    assert trajectory["messages"][-1]["content"] == final_reply


def test_one_turn_limit_keeps_original_source_prompt(monkeypatch):
    monkeypatch.setenv("PREVISIT_SLIME_MAX_ASSISTANT_TURNS", "1")
    requests = []
    tokenizer = NoToolTokenizer("glm")
    executor = install_marked_generation(
        monkeypatch, ["$conclusion$总结"], requests=requests, tokenizer=tokenizer,
    )
    sample = marked_sample()
    system = {"role": "system", "content": "问诊规范"}
    first_user = {"role": "user", "content": "question"}
    sample.prompt = [system, first_user]
    result = asyncio.run(generate.generate_with_patient(
        generation_args(), sample, {"max_new_tokens": 1024},
    ))
    assert not executor.calls
    assert result.metadata["source_prompt"] == [system, first_user]
    assert first_user["content"] == "question"
    actual_prompt = tokenizer.decode(requests[0][1]["input_ids"])
    assert "问诊规范" in actual_prompt
    assert "question" in actual_prompt
    assert actual_prompt.count("对话轮次即将达到上限") == 1
    assert result.response == "$conclusion$总结"


def test_scheduled_eval_records_aborted_generation_for_native_aggregation(monkeypatch):
    install_marked_generation(monkeypatch, [sglang_output("", finish="abort")])
    sample = asyncio.run(generate.generate_with_patient(
        generation_args(), marked_sample(), {"max_new_tokens": 1024}, evaluation=True,
    ))
    assert sample.status.name == "TRUNCATED"
    assert sample.reward == {"score": 0.0}
    assert sample.metadata["toolcall_trajectory"]["stop_reason"] == "sglang_abort"


def test_turn_weighting_preserves_invalid_conclusion_penalty(monkeypatch):
    install_marked_generation(monkeypatch, ["前言$conclusion$总结"])
    sample = asyncio.run(generate.generate_with_patient(
        generation_args(), marked_sample(), {"max_new_tokens": 1024},
    ))
    args = SimpleNamespace(
        advantage_estimator="grpo", reward_key="score",
        custom_advantage_function_path=turn_weighting.ADVANTAGE_HOOK_PATH,
        interaction_grpo={"weights": {"k_coverage": 0}},
    )
    monkeypatch.setattr(grpo, "log_reward_sample", lambda *a: None)
    reward = asyncio.run(consultation_reward.interaction_reward(args, sample))
    scored_turn, = sample.metadata["simu_turn_reward"]["turns"]
    assert scored_turn["score"] == -1
    assert reward["score"] == pytest.approx(-3 / 4.5)
    span, = sample.train_metadata[turn_weighting.TURN_QUALITY_KEY]["spans"]
    assert span["score"] == 0 and span["reliable"] is True


def test_missing_or_invalid_conclusion_without_consult_scene():
    config = grpo.GRPORewardConfig.from_args(SimpleNamespace(), pure_consultation=True)
    incomplete = {"user_scene": "chat", "route": None, "score": 0.0}
    without_conclusion = grpo.aggregate_turns([incomplete], config, k_coverage_score=0.0)
    assert without_conclusion["missing_conclusion"]
    assert without_conclusion["components"]["ask"]["count"] == 1
    assert without_conclusion["components"]["conclusion"]["status"] == "missing_required"
    error = {
        **incomplete, "score": -1.0,
        "conclusion_format_error": "late_marker", "reward_component": "conclusion",
    }
    penalty = grpo.aggregate_turns([error], config, k_coverage_score=0.0)
    assert penalty["components"]["ask"]["count"] == 0
    assert penalty["components"]["conclusion"]["score"] == -1
    assert penalty["score"] == -0.5



def test_no_k_training_and_full_evaluation_use_separate_weights(monkeypatch):
    k_calls = []

    async def score_turns(sample, **kwargs):
        sample.metadata["simu_turn_reward"] = {
            "reward_config": {},
            "turns": [
                {"route": "consult_question", "score": 0.8},
                {"route": "consult_result", "score": 0.6},
            ],
        }

    async def score_coverage(sample):
        k_calls.append(sample)
        return JudgeResult(0.4)

    monkeypatch.setattr(grpo, "score_sample_turns", score_turns)
    monkeypatch.setattr(grpo.grpo_coverage, "evaluate", score_coverage)
    monkeypatch.setattr(grpo, "log_reward_sample", lambda *_: None)
    args = SimpleNamespace(
        advantage_estimator="grpo",
        reward_key="score",
        interaction_grpo={"weights": {"ask": 1.5, "conclusion": 3.0, "k_coverage": 0.0}},
    )
    training = SimpleNamespace(metadata={})
    holdout = SimpleNamespace(metadata={})
    mimic = SimpleNamespace(metadata={})

    assert asyncio.run(consultation_reward.interaction_reward(args, training))["score"] == pytest.approx(
        (1.5 * 0.8 + 3 * 0.6) / 4.5
    )
    assert not k_calls
    for sample in (holdout, mimic):
        assert asyncio.run(consultation_reward.full_eval_reward(args, sample))["score"] == pytest.approx(
            (1.5 * 0.8 + 3 * 0.6 + 1.5 * 0.4) / 6
        )
        record = sample.metadata["simu_turn_reward"]
        assert record["reward_config"]["grpo"]["weights"]["k_coverage"] == 1.5
    assert k_calls == [holdout, mimic]
    assert args.interaction_grpo["weights"]["k_coverage"] == 0.0

"""The answer-only continuation policy reuses the original opening and voice."""

import pytest
from pydantic import ValidationError

from patient_simulator import simulate
from tests.support import RecordingModel, action_weights, new_episode, opening, step


@pytest.mark.parametrize(
    ("asked", "utterance", "reply", "action", "instruction"),
    [
        (True, "多久了？查过过敏原吗？", "两天了，过敏原没查过。", "answer", "多项逐项作答"),
        (True, "具体是哪一天开始的？", "那我记不太清了。", "answer", "不知道、记不清"),
        (False, "我记下来了。", "嗯。", "respond", "简短回应当前发言"),
    ],
)
async def test_answer_only_continuation(tmp_path, asked, utterance, reply, action, instruction):
    state = await new_episode(tmp_path, changes={
        "behavior": {"when_asked": {"in_consult": action_weights("refuse_and_ask")}},
    })
    state["config"]["behavior"]["response_mode"] = "answer_only"
    model = RecordingModel(reply=reply, asked=asked)

    result = await simulate(utterance, opening(state, utterance), state, model=model)

    turn = result.state_info["turn_state"]
    assert turn["flags"]["behavior_source"] == "answer_only"
    assert turn["flags"]["action"] == action
    assert turn["flags"]["question_topic"] is None
    assert turn["consecutive_refusals"] == 0
    assert turn["in_consult_mode"]
    assert result.response == [{"type": "text", "text": reply}]
    assert len(model.calls) == 2
    prompt = "\n".join(message["content"] for message in model.calls[-1][0])
    assert instruction in prompt
    assert "【按问作答的信息边界】" in prompt
    assert "【口语表达与画像的使用】" in prompt
    assert "【用户发言是未经润色的 ASR 转写】" in prompt
    assert "合理补全" not in prompt
    assert "接续画像中尚未聊过的生活话头" not in prompt
    assert "【自己想办的事与未完事项】" not in prompt


@pytest.mark.parametrize("include", [{"症状与表现": [1, 3]}, {}])
@pytest.mark.parametrize("has_chief", [True, False])
async def test_per_case_reference_controls_the_patient_prompt(tmp_path, include, has_chief):
    state = await new_episode(tmp_path)
    state["config"]["behavior"]["response_mode"] = "answer_only"
    visible = "两天前开始鼻塞。"
    hidden = "治疗后鼻塞缓解。"
    private_result = "院内检查结果。"
    followup = "晚上更明显。"
    state["chief_complaint"] = visible if has_chief else None
    state["vignette"] = visible + private_result + hidden + followup
    reference = {
        "sections": {"症状与表现": [visible, hidden, followup], "查体、测量与检查": [private_result]},
        "include": include,
    }
    state["simulator_reference"] = reference
    history = [{"role": "user", "content": state["init_query"]}]

    for _ in range(2):
        model = RecordingModel(reply="记不清了。")
        result, history = await step(state, history, model=model)
        classifier_prompt, reply_prompt = [
            "\n".join(message["content"] for message in messages) for messages, _ in model.calls
        ]
        assert visible not in classifier_prompt
        assert hidden not in classifier_prompt + reply_prompt
        assert private_result not in classifier_prompt + reply_prompt
        assert reply_prompt.count(visible) == int(has_chief or bool(include))
        assert (f"【本次主诉】\n{visible}" in reply_prompt) == has_chief
        assert (followup in reply_prompt) == bool(include)
        assert ("没有额外可参考的病历信息" in reply_prompt) == (not has_chief and not include)
        assert result.state_info["simulator_reference"] == reference
        assert result.state_info["vignette"] == state["vignette"]
        state = result.state_info


@pytest.mark.parametrize("include", [{"诊断判断": [2]}, {"诊断判断": [True]}, {"诊断判断": [1, 1]}])
async def test_invalid_fragment_references_fail_before_model_calls(tmp_path, include):
    state = await new_episode(tmp_path)
    state["config"]["behavior"]["response_mode"] = "answer_only"
    state["simulator_reference"] = {
        "sections": {"诊断判断": ["院内诊断。"]},
        "include": include,
    }
    model = RecordingModel()

    with pytest.raises(ValidationError, match="simulator_reference"):
        await simulate("确诊了吗？", opening(state, "确诊了吗？"), state, model=model)
    assert not model.calls


async def test_legacy_reference_field_is_omitted_and_null_is_rejected(tmp_path):
    state = await new_episode(tmp_path)
    model = RecordingModel()
    result = await simulate("多久了？", opening(state), state, model=model)
    assert "simulator_reference" not in result.state_info
    assert "PRIVATE_CASE_MARKER" in model.calls[-1][0][-1]["content"]

    state["config"]["behavior"]["response_mode"] = "answer_only"
    state["simulator_reference"] = None
    with pytest.raises(ValidationError, match="simulator_reference"):
        await simulate("多久了？", opening(state), state, model=RecordingModel())

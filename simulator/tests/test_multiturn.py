import asyncio
import json
import random
from copy import deepcopy
from unittest.mock import AsyncMock, patch

import pytest
from pydantic import ValidationError

from patient_simulator import InitializationRequest, init, simulate
from patient_simulator.llm import ModelGatewayError
from patient_simulator.schemas import SimulationRequest, SimulationResult
from patient_simulator.service import SimulationStateError
from patient_simulator.state import StateInfo, TurnState
from tests.support import RecordingModel, new_episode, opening, step, write_config


@pytest.mark.parametrize("turns", [1, 4, 18, 50])
async def test_complete_episode_roundtrip_counts_reward_and_immutable_snapshot(tmp_path, turns):
    model = RecordingModel()
    initial = await new_episode(tmp_path, model=model, changes={
        "episode": {"minimum_turn": turns, "maximum_turn": turns},
    })
    state = deepcopy(initial)
    history = [{"role": "user", "content": state["init_query"]}]
    for index in range(1, turns + 1):
        before = deepcopy((state, history))
        result, history_after = await step(state, history, model=model)
        assert (state, history) == before
        result = SimulationResult.model_validate_json(result.model_dump_json())
        state = result.state_info
        history = history_after
        assert result.reward_info == {"in_consult_mode": state["turn_state"]["in_consult_mode"]}
        assert {k: v for k, v in state.items() if k != "turn_state"} == {
            k: v for k, v in initial.items() if k != "turn_state"
        }
        assert state["turn_state"]["turn_index"] == min(index + 1, turns)
        assert result.terminate_flag == (index == turns)
        assert result.response == ([] if index == turns else [{"type": "text", "text": model.reply}])
    assert [message["role"] for message in history] == ["user", "assistant"] * turns
    assert state["turn_state"]["original_response"] is None
    assert len(model.calls) == 1 + 2 * (turns - 1)
    with pytest.raises(SimulationStateError):
        await simulate(history[-1]["content"], history, state, model=model)


@pytest.mark.parametrize("seed", [0, 42, 1994])
async def test_default_episode_limit_is_chosen_online(tmp_path, seed):
    state = await new_episode(tmp_path, changes={
        "seed": seed, "episode": {"minimum_turn": 10, "maximum_turn": 14},
    })
    history = [{"role": "user", "content": state["init_query"]}]
    while True:
        result, history = await step(state, history)
        state = result.state_info
        if result.terminate_flag:
            break
    assert 10 <= state["turn_state"]["turn_index"] <= 14
    assert len(history) == 2 * state["turn_state"]["turn_index"]


async def test_tools_filtered_before_counting_validation_and_every_llm_prompt(tmp_path):
    model = RecordingModel()
    state = await new_episode(tmp_path, model=model)
    raw = [
        {"role": "system", "content": "PRIVATE_SYSTEM"},
        {"role": "user", "content": state["init_query"]},
        {"role": "assistant", "content": "PRIVATE_TOOL_PREFACE", "tool_calls": [{"id": "one"}, {"id": "two"}]},
        {"role": "tool", "content": "PRIVATE_RESULT_ONE", "tool_call_id": "one"},
        {"role": "tool", "content": {"private": "PRIVATE_RESULT_TWO"}, "tool_call_id": "two"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "three"}]},
        {"role": "tool", "content": "PRIVATE_RESULT_THREE"},
        {"role": "assistant", "content": "多久了？", "reasoning_content": "PRIVATE_REASONING"},
    ]
    before = deepcopy((state, raw))
    result = await simulate("多久了？", raw, state, model=model)
    assert (state, raw) == before
    assert result.state_info["turn_state"]["turn_index"] == 2
    prompt = json.dumps(model.calls[1:], ensure_ascii=False)
    for token in ("PRIVATE_SYSTEM", "PRIVATE_TOOL_PREFACE", "PRIVATE_RESULT", "PRIVATE_REASONING"):
        assert token not in prompt
    assert "多久了？" in prompt
    assert len(SimulationRequest.model_validate({
        "agent_utterance": "多久了？", "dialogue_history": raw, "state_info": state,
    }).dialogue_history) == 2


async def test_visible_assistant_fragments_merge_without_changing_input(tmp_path):
    state = await new_episode(tmp_path)
    history = [
        {"role": "user", "content": state["init_query"]},
        {"role": "assistant", "content": "我看一下。"},
        {"role": "assistant", "content": None, "function_call": {"name": "lookup"}},
        {"role": "function", "content": "private result"},
        {"role": "assistant", "content": "多久了？"},
    ]
    before = deepcopy(history)
    request = SimulationRequest.model_validate({
        "agent_utterance": "多久了？", "dialogue_history": history, "state_info": state,
    })
    assert request.agent_utterance == "我看一下。\n多久了？"
    assert len(request.dialogue_history) == 2
    model = RecordingModel()
    await simulate("多久了？", history, state, model=model)
    assert json.loads(model.calls[0][0][1]["content"])["visible_dialogue"][-1]["content"] == "我看一下。\n多久了？"
    assert "我看一下。\n多久了？" in model.calls[1][0][1]["content"]
    assert history == before


@pytest.mark.parametrize("tail", [
    [{"role": "assistant", "content": None, "tool_calls": [{"id": "x"}]}],
    [{"role": "assistant", "content": None, "tool_calls": [{"id": "x"}]},
     {"role": "tool", "content": "result"}],
])
async def test_pending_tool_round_never_advances_patient(tmp_path, tail):
    model = RecordingModel()
    state = await new_episode(tmp_path)
    with pytest.raises(ValidationError, match="final visible assistant"):
        await simulate("多久了？", opening(state) + tail, state, model=model)
    assert model.calls == []


async def test_long_patient_text_survives_next_request(tmp_path):
    reply = "嗯……我再想想（具体时间不确定）。\n" * 300
    expected = "嗯。我再想想（具体时间不确定）。" * 300
    model = RecordingModel(reply)
    state = await new_episode(tmp_path, model=model)
    assert len(state["init_query"]) > 4000
    assert state["init_query"] == expected
    result, history = await step(state, [{"role": "user", "content": state["init_query"]}], model=model)
    assert result.response[0]["text"] == expected
    result2, _ = await step(result.state_info, history, model=model)
    assert result2.response[0]["text"] == expected


async def test_continuation_uses_config_snapshot_without_files_or_global_rng(tmp_path):
    path = write_config(tmp_path, {"generation": {"temperature": 0.15, "max_tokens": 3333}})
    state = await init(InitializationRequest(config_path=str(path)), model=RecordingModel())
    path.unlink()
    before = deepcopy(state)
    rng_before = random.getstate()
    with patch("builtins.open", side_effect=AssertionError("no file IO")), \
            patch("pathlib.Path.open", side_effect=AssertionError("no file IO")), \
            patch("random.SystemRandom", side_effect=AssertionError("no entropy")):
        left_model, right_model = RecordingModel(), RecordingModel()
        left, right = await asyncio.gather(
            simulate("多久了？", opening(state), state, model=left_model),
            simulate("多久了？", opening(state), state, model=right_model),
        )
    assert left == right
    assert state == before and random.getstate() == rng_before
    assert all(options["temperature"] == 0.15 and options["max_tokens"] == 3333
               for _, options in left_model.calls)


@pytest.mark.parametrize("failure", [ModelGatewayError("offline failure"), asyncio.CancelledError()])
async def test_model_failure_and_cancellation_preserve_inputs(tmp_path, failure):
    state = await new_episode(tmp_path)
    history = opening(state)
    before = deepcopy((state, history))
    model = AsyncMock()
    model.generate.side_effect = failure
    with pytest.raises(type(failure)):
        await simulate("多久了？", history, state, model=model)
    assert (state, history) == before


@pytest.mark.parametrize("reply", ["", " ", None, "<think>unfinished", "<think>reasoning</think>"])
async def test_invalid_model_response_fails_without_advancing(tmp_path, reply):
    state = await new_episode(tmp_path)
    model = RecordingModel(reply)
    before = deepcopy(state)
    with pytest.raises(ModelGatewayError):
        await simulate("多久了？", opening(state), state, model=model)
    assert state == before


async def test_generation_revision_and_trace_use_yaml_and_keep_raw_reply(tmp_path):
    model = RecordingModel("我再想想（这个我不确定）。")
    state = await new_episode(tmp_path, changes={"generation": {
        "model": "patient-model", "classifier_model": "classifier-model",
        "advanced_revise": True, "max_tokens": 999, "temperature": 0.2,
    }})
    result = await simulate("多久了？", opening(state), state, model=model, trace_id="t", rpc_id="r")
    assert [options["model"] for _, options in model.calls] == [
        "classifier-model", "patient-model",
    ]
    assert all(options["trace_id"] == "t" and options["rpc_id"] == "r"
               and options["max_tokens"] == 999 for _, options in model.calls)
    for messages, _ in model.calls[1:3]:
        prompt = json.dumps(messages, ensure_ascii=False)
        assert "嗯  我再想想啊" not in prompt
        assert "PRIVATE_CASE_MARKER" in prompt
    assert model.calls[0][1]["thinking"] is False
    assert model.calls[1][1]["thinking"] is True
    assert len(model.calls) == 2
    assert result.response[0]["text"] == model.reply
    assert result.state_info["turn_state"]["original_response"] == model.reply


@pytest.mark.parametrize(
    "field", [name for name, field in StateInfo.model_fields.items() if field.is_required()],
)
async def test_every_state_field_required_before_model_call(tmp_path, field):
    state = await new_episode(tmp_path)
    history = opening(state)
    del state[field]
    model = RecordingModel()
    with pytest.raises(ValidationError):
        await simulate("多久了？", history, state, model=model)
    assert not model.calls


@pytest.mark.parametrize("field", list(TurnState.model_fields))
async def test_every_runtime_field_required_before_model_call(tmp_path, field):
    state = await new_episode(tmp_path)
    del state["turn_state"][field]
    model = RecordingModel()
    with pytest.raises(ValidationError):
        await simulate("多久了？", opening(state), state, model=model)
    assert not model.calls


@pytest.mark.parametrize("edit", [
    lambda s: s.update(version=7),
    lambda s: s["turn_state"].update(in_consult_mode=False),
    lambda s: s["turn_state"].update(turn_index=2),
    lambda s: s["turn_state"].update(consecutive_refusals=1),
    lambda s: s["turn_state"].update(has_completed_consult=True),
    lambda s: s["turn_state"].update(is_initial=False),
    lambda s: s["initial_rng_state"]["values"].pop(),
    lambda s: s["initial_flags"].update(action="answer"),
])
async def test_inconsistent_initial_state_is_rejected(tmp_path, edit):
    state = await new_episode(tmp_path)
    edit(state)
    model = RecordingModel()
    with pytest.raises(ValidationError):
        await simulate("多久了？", opening(state), state, model=model)
    assert not model.calls


async def test_mutated_pydantic_input_is_revalidated(tmp_path):
    state = StateInfo.model_validate(await new_episode(tmp_path))
    state.turn_state.in_consult_mode = False
    model = RecordingModel()
    with pytest.raises(ValidationError):
        await simulate("多久了？", opening(state.model_dump()), state, model=model)
    assert not model.calls


@pytest.mark.parametrize("history", [None, (), ["bad"], [{"role": "user", "content": ""}]])
async def test_invalid_history_shape_is_rejected(tmp_path, history):
    state = await new_episode(tmp_path)
    with pytest.raises(ValidationError):
        await simulate("多久了？", history, state, model=RecordingModel())


@pytest.mark.parametrize("kind", ["first", "last", "odd", "roles", "extra_pair"])
async def test_visible_history_contract(tmp_path, kind):
    state = await new_episode(tmp_path)
    history = opening(state)
    if kind == "first":
        history[0]["content"] = "wrong opening"
    elif kind == "last":
        history[-1]["content"] = "different"
    elif kind == "odd":
        history.append({"role": "user", "content": "extra"})
    elif kind == "roles":
        history[0]["role"] = "assistant"
    else:
        history += opening(state)
    with pytest.raises(ValidationError):
        await simulate("多久了？", history, state, model=RecordingModel())


async def test_result_rejects_ambiguous_rewards_or_response(tmp_path):
    state = await new_episode(tmp_path)
    result = await simulate("多久了？", opening(state), state, model=RecordingModel())
    payload = result.model_dump()
    for updates in (
        {"reward_info": {"in_consult_mode": False}},
        {"reward_info": {"dialogue_type": "consult"}},
        {"response": []},
        {"response": [{"type": "text", "text": " "}]},
        {"response": [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]},
        {"terminate_flag": True},
    ):
        with pytest.raises(ValidationError):
            SimulationResult.model_validate({**payload, **updates})

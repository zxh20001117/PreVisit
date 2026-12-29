import asyncio
import json
import random
from copy import deepcopy
from unittest.mock import AsyncMock, patch

import pytest
from pydantic import ValidationError

from patient_simulator import InitializationRequest, init
from patient_simulator.initialization import sample_record
from patient_simulator.llm import ModelGatewayError
from patient_simulator.state import StateInfo
from tests.support import RecordingModel, new_episode, write_config


@pytest.mark.parametrize("mode", [False, True])
async def test_both_openings_use_llm_and_same_patient_style_context(tmp_path, mode):
    model = RecordingModel("嗯，这两天鼻子堵着，还有点咳。")
    state = await new_episode(tmp_path, model=model, changes={"consult": {"initial_probability": float(mode)}})
    assert len(model.calls) == 1
    assert state["version"] == 8
    assert state["init_query"] == model.reply
    assert state["turn_state"]["in_consult_mode"] is mode
    assert state["turn_state"]["turn_index"] == 1
    assert state["turn_state"]["is_initial"]
    assert not state["turn_state"]["terminated"]
    assert state["initial_flags"]["action"] == "ask"
    assert state["initial_flags"]["sampled_action"] == "ask"
    assert "dialogue_type" not in json.dumps(state)
    assert "init_scene" not in state
    messages, options = model.calls[0]
    assert [m["role"] for m in messages] == ["system", "user"]
    prompt = "\n".join(m["content"] for m in messages)
    assert "真实对话用户口语" in prompt
    assert "嗯  我再想想啊" not in prompt
    assert "嗯  我再想想啊\n" in state["dialogue_sample"]["patient_messages"]
    assert "PRIVATE_SAMPLE_DOCTOR" not in prompt
    assert "PRIVATE_CASE_MARKER" in prompt
    assert "一到两个主要不适" in prompt if mode else "日常与非医学" in prompt
    assert options["max_tokens"] == 2048
    StateInfo.model_validate_json(json.dumps(state))


@pytest.mark.parametrize("length", [101, 501, 4501])
async def test_opening_has_no_character_limit_or_destructive_cleanup(tmp_path, length):
    reply = "嗯，" + "有点不舒服" * length + "（具体时间记不清）\n我再想想啊。"
    state = await new_episode(tmp_path, model=RecordingModel(reply))
    assert state["init_query"] == reply.replace("\n", "")
    assert "max_chars" not in json.dumps(state)


async def test_full_record_not_only_first_complaint_reaches_opening(tmp_path):
    model = RecordingModel()
    state = await new_episode(tmp_path, model=model)
    prompt = model.calls[0][0][1]["content"]
    assert "鼻塞两天，偶尔咳嗽" in prompt
    assert state["chief_complaint"] == "鼻塞两天，偶尔咳嗽"
    assert "不完整汇报病历" in model.calls[0][0][0]["content"]


async def test_vignette_only_or_followup_case_does_not_need_string_extracted_symptom(tmp_path):
    records = tmp_path / "records.jsonl"
    records.write_text('{"vignette":"【就诊目的】复查之前的检查结果"}\n', encoding="utf-8")
    state = await new_episode(tmp_path, model=RecordingModel("我想复查一下之前那个结果。"))
    assert state["chief_complaint"] is None
    assert state["init_query"] == "我想复查一下之前那个结果。"


async def test_same_seed_and_stub_replay_without_global_random_side_effects(tmp_path):
    before = random.getstate()
    config = write_config(tmp_path)
    request = InitializationRequest(config_path=str(config))
    snapshot = request.model_dump()
    first = await init(request, model=RecordingModel())
    second = await init(request, model=RecordingModel())
    assert first == second
    assert request.model_dump() == snapshot
    assert random.getstate() == before
    first["patient_profile"]["verbosity"] = "changed"
    assert second["patient_profile"]["verbosity"] != "changed"


async def test_seed_can_be_sampled_or_set_in_yaml(tmp_path):
    with patch("patient_simulator.initialization._new_seed", return_value=908):
        sampled = await new_episode(tmp_path, changes={"seed": None})
    assert sampled["seed"] == 908
    with patch("patient_simulator.initialization._new_seed", side_effect=AssertionError):
        fixed = await new_episode(tmp_path, changes={"seed": 12})
    assert fixed["seed"] == 12


async def test_model_failure_and_cancellation_do_not_modify_request(tmp_path):
    request = InitializationRequest(config_path=str(write_config(tmp_path)))
    before = deepcopy(request)
    for failure in (ModelGatewayError("offline failure"), asyncio.CancelledError()):
        model = AsyncMock()
        model.generate.side_effect = failure
        with pytest.raises(type(failure)):
            await init(request, model=model)
        assert request == before
        assert model.generate.await_count == (1 if isinstance(failure, asyncio.CancelledError) else 3)


async def test_init_trace_model_and_generation_settings(tmp_path):
    path = write_config(tmp_path, {"generation": {
        "model": "patient-test", "max_tokens": 1234, "temperature": 0.25,
        "advanced_revise": True,
    }})
    model = RecordingModel()
    await init(InitializationRequest(config_path=str(path)), model=model, trace_id="trace", rpc_id="rpc")
    assert len(model.calls) == 1
    assert all(options == {
        "model": "patient-test", "max_tokens": 1234, "temperature": 0.25,
        "trace_id": "trace", "rpc_id": "rpc", "thinking": True,
    } for _, options in model.calls)
    assert all("嗯  我再想想啊" not in messages[1]["content"] for messages, _ in model.calls)


@pytest.mark.parametrize("field,value", [
    ("config_path", ""), ("record_path", " "), ("dialogue_samples_path", 5),
])
def test_init_rejects_invalid_paths(field, value):
    with pytest.raises(ValidationError):
        InitializationRequest(**{field: value})


@pytest.mark.parametrize("field", ["seed", "opening_max_chars", "reply_max_chars", "config", "patient_profile"])
def test_init_configuration_is_supplied_through_yaml(field):
    with pytest.raises(ValidationError):
        InitializationRequest(**{field: 123})


async def test_invalid_data_fails_before_llm_and_mutated_request_is_revalidated(tmp_path):
    path = write_config(tmp_path, {"data": {"records": str(tmp_path / "missing.jsonl")}})
    model = RecordingModel()
    with pytest.raises(ValueError, match="Cannot read the patient records"):
        await init(InitializationRequest(config_path=str(path)), model=model)
    assert model.calls == []
    request = InitializationRequest(config_path=str(path))
    request.record_path = ""
    with pytest.raises(ValueError):
        await init(request, model=model)
    assert model.calls == []


def test_record_reservoir_samples_cases_uniformly_and_tracks_line(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text('\n{"vignette":"first","id":1}\n\n{"主诉":"second","现病史":"details","id":"b"}\n', encoding="utf-8")
    class PickLast:
        def __init__(self):
            self.counts = []
        def randrange(self, count):
            self.counts.append(count)
            return 0
    rng = PickLast()
    vignette, case_id, line, complaint = sample_record(path, rng)
    assert rng.counts == [1, 2]
    assert (case_id, line, complaint) == ("b", 4, "second")
    assert "【主诉】\nsecond" in vignette and "details" in vignette


@pytest.mark.parametrize("body", [
    "", "\n", "PRIVATE_INVALID_JSON", "[]", "{}", '{"vignette":""}',
    '{"主诉":5}', '{"主诉":"private","id":true}', '{"vignette":"valid","主诉":false}',
    '{"主诉":"valid"}\n{"现病史":[]}',
])
def test_bad_record_anywhere_fails_without_echoing_source(tmp_path, body):
    path = tmp_path / "records.jsonl"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError) as error:
        sample_record(path, random.Random(1))
    assert "PRIVATE" not in str(error.value) and "private" not in str(error.value)


async def test_dialogue_reference_is_fixed_and_independent_of_clinical_case(tmp_path):
    config = write_config(tmp_path)
    first = await init(InitializationRequest(config_path=str(config)), model=RecordingModel())
    (tmp_path / "records.jsonl").write_text('{"主诉":"另一个虚构症状"}\n', encoding="utf-8")
    second = await init(InitializationRequest(config_path=str(config)), model=RecordingModel())
    assert first["vignette"] != second["vignette"]
    for field in ("dialogue_sample", "initial_flags", "initial_rng_state", "patient_profile"):
        assert first[field] == second[field]

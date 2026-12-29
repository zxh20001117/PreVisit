import json

import pytest
from fastapi.testclient import TestClient

from patient_simulator.api import create_app
from patient_simulator.config import Settings
from tests.support import RecordingModel, action_weights, write_config


def test_health_and_current_routes():
    model = RecordingModel()
    with TestClient(create_app(settings=Settings(_env_file=None), model=model)) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        specification = client.get("/openapi.json").json()
        assert set(specification["paths"]) == {"/healthz", "/init", "/initialize", "/simulate"}
        models = specification["components"]["schemas"]
        response_schema = models["SimulationResponse"]["properties"]["response"]
        assert response_schema["type"] == "array" and response_schema["maxItems"] == 1
        assert "in_consult_mode" in models["RewardInfo"]["properties"]
        assert client.post("/simulate/legacy", json={}).status_code == 404
    assert not model.calls


@pytest.mark.parametrize("limit", [1, 6])
def test_http_structured_conclusion_and_termination_are_independent(tmp_path, limit):
    path = write_config(tmp_path, {"episode": {"minimum_turn": limit, "maximum_turn": limit}})
    model = RecordingModel(asked=False)
    with TestClient(create_app(settings=Settings(_env_file=None), model=model)) as client:
        state = client.post("/init", json={"config_path": str(path)}).json()
        calls_before = len(model.calls)
        body = {
            "agent_utterance": "这是阶段性结论。",
            "agent_declaration": {"scene": "consult", "action": "conclusion"},
            "dialogue_history": [{"role": "user", "content": state["init_query"]},
                                 {"role": "assistant", "content": "这是阶段性结论。"}],
            "state_info": state,
        }
        response = client.post("/simulate", json=body)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["state_info"]["turn_state"]["has_completed_consult"]
    assert result["reward_info"] == {"in_consult_mode": False}
    assert result["terminate_flag"] is (limit == 1)
    assert bool(result["response"]) is (limit > 1)
    if limit == 1:
        assert len(model.calls) == calls_before


@pytest.mark.parametrize("declaration", [
    {}, {"scene": "chat", "action": "ask"},
    {"scene": "consult", "action": "reply"},
    {"scene": "CONSULT", "action": "CONCLUSION"},
    {"scene": "consult", "action": "conclusion", "score": 1},
    "$consult,conclusion$",
])
def test_http_rejects_invalid_agent_declaration_before_llm(tmp_path, declaration):
    path = write_config(tmp_path)
    model = RecordingModel()
    with TestClient(create_app(settings=Settings(_env_file=None), model=model)) as client:
        state = client.post("/init", json={"config_path": str(path)}).json()
        calls_before = len(model.calls)
        response = client.post("/simulate", json={
            "agent_utterance": "问题", "state_info": state,
            "agent_declaration": declaration,
            "dialogue_history": [{"role": "user", "content": state["init_query"]},
                                 {"role": "assistant", "content": "问题"}],
        })
    assert response.status_code == 422
    assert len(model.calls) == calls_before


@pytest.mark.parametrize("route", ["/init", "/initialize"])
@pytest.mark.parametrize("body", [{}, None])
def test_http_init_uses_selected_yaml_and_calls_model(tmp_path, monkeypatch, route, body):
    path = write_config(tmp_path)
    monkeypatch.setenv("PATIENT_SIMULATOR_CONFIG", str(path))
    model = RecordingModel()
    with TestClient(create_app(settings=Settings(_env_file=None), model=model)) as client:
        response = client.post(route, **({"json": body} if body is not None else {}))
    assert response.status_code == 200, response.text
    state = response.json()
    assert state["version"] == 8 and state["init_query"] == model.reply
    assert state["dialogue_sample"]["patient_messages"] == ["嗯  我再想想啊\n", "对了，还有一点"]
    assert len(model.calls) == 1


def test_http_raw_tools_two_refusals_and_reward_contract(tmp_path):
    path = write_config(tmp_path, {"behavior": {
        "when_asked": {"in_consult": action_weights("refuse_and_ask")},
    }})
    model = RecordingModel("这个我不想回答。能先说说注意事项吗？", action="refuse_and_ask")
    with TestClient(create_app(settings=Settings(_env_file=None), model=model)) as client:
        initialized = client.post("/init", json={"config_path": str(path)},
                                  headers={"X-Trace-Id": "init-trace"})
        assert initialized.status_code == 200
        state = initialized.json()
        history = [{"role": "user", "content": state["init_query"]}]
        for index in (1, 2):
            history.extend([
                {"role": "assistant", "content": None, "tool_calls": [{"id": str(index)}]},
                {"role": "tool", "content": "PRIVATE_TOOL_DATA", "tool_call_id": str(index)},
                {"role": "assistant", "content": "多久了？"},
            ])
            response = client.post("/simulate", json={
                "agent_utterance": "多久了？", "dialogue_history": history, "state_info": state,
            }, headers={"X-Trace-Id": "step-trace", "X-Request-Id": "rpc"})
            assert response.status_code == 200, response.text
            result = response.json()
            assert result["reward_info"] == {"in_consult_mode": index == 1}
            state = result["state_info"]
            history.append({"role": "user", "content": result["response"][0]["text"]})
    assert model.calls[0][1]["trace_id"] == "init-trace"
    assert all(options["trace_id"] == "step-trace" for _, options in model.calls[1:])
    assert "PRIVATE_TOOL_DATA" not in json.dumps(model.calls)


@pytest.mark.parametrize("reply", ["", "<think>incomplete", None])
def test_init_model_failures_return_502(tmp_path, reply):
    path = write_config(tmp_path)
    with TestClient(create_app(settings=Settings(_env_file=None), model=RecordingModel(reply))) as client:
        response = client.post("/init", json={"config_path": str(path)})
    assert response.status_code == 502
    assert isinstance(response.json()["detail"], str)


def test_invalid_yaml_or_history_return_422_before_model(tmp_path):
    path = write_config(tmp_path)
    model = RecordingModel()
    with TestClient(create_app(settings=Settings(_env_file=None), model=model)) as client:
        response = client.post("/init", json={"config_path": str(tmp_path / "missing.yaml")})
        assert response.status_code == 422 and not model.calls
        state = client.post("/init", json={"config_path": str(path)}).json()
        count = len(model.calls)
        response = client.post("/simulate", json={
            "agent_utterance": "wrong", "dialogue_history": [
                {"role": "user", "content": state["init_query"]},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "x"}]},
            ], "state_info": state,
        })
        assert response.status_code == 422 and len(model.calls) == count


@pytest.mark.parametrize("role", [[], {}, None, 3, "unexpected"])
def test_malformed_role_returns_422_without_model_call(tmp_path, role):
    path = write_config(tmp_path)
    model = RecordingModel()
    with TestClient(create_app(settings=Settings(_env_file=None), model=model)) as client:
        state = client.post("/init", json={"config_path": str(path)}).json()
        count = len(model.calls)
        response = client.post("/simulate", json={
            "agent_utterance": "多久了？", "dialogue_history": [
                {"role": "user", "content": state["init_query"]},
                {"role": role, "content": "not a valid message"},
                {"role": "assistant", "content": "多久了？"},
            ], "state_info": state,
        })
    assert response.status_code == 422
    assert len(model.calls) == count

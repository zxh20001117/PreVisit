import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from patient_simulator.behavior import compat
from patient_simulator.behavior.decision import asking_question_flag
from patient_simulator.config import Settings
from patient_simulator.configuration import GenerationConfig
from patient_simulator.llm import (
    EpisodeModel,
    ModelGatewayError,
    OpenAICompatibleChatModel,
)


@pytest.mark.parametrize("status,retryable", [
    (400, False), (401, False), (403, False), (404, False), (422, False),
    (408, True), (425, True), (429, True), (500, True), (503, True),
])
async def test_upstream_status_controls_retries_without_exposing_body(status, retryable):
    gateway = OpenAICompatibleChatModel(
        Settings(_env_file=None, llm_api_key="fixture-key"),
        transport=httpx.MockTransport(lambda request: httpx.Response(
            status, json={"error": "private-patient-text fixture-key"},
        )),
    )
    with pytest.raises(ModelGatewayError) as caught:
        await gateway.generate([])
    assert caught.value.retryable is retryable
    assert caught.value.status_code == status
    assert "private-patient-text" not in str(caught.value)
    assert "fixture-key" not in str(caught.value)


async def test_parameter_error_is_not_retried_and_retains_safe_reason():
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(400, json={"error": {
            "message": "temperature must be in [0, 2]. fixture-key private-patient-text",
        }})
    gateway = OpenAICompatibleChatModel(
        Settings(_env_file=None, llm_api_key="fixture-key"), transport=httpx.MockTransport(handler),
    )
    client = EpisodeModel(gateway, GenerationConfig(retry_attempts=3, retry_delay_seconds=0))
    with pytest.raises(ModelGatewayError) as caught:
        await asking_question_flag(client, "default", [{"role": "assistant", "content": "多久了？"}])
    assert len(calls) == 1
    assert not caught.value.retryable
    for field in ["reason=invalid_request_parameter", "parameters=temperature", "min_value=0", "max_value=2"]:
        assert field in str(caught.value)
    assert "private-patient-text" not in str(caught.value)


async def test_classifier_transport_and_format_share_three_attempts():
    calls = []
    responses = [
        httpx.Response(503),
        httpx.Response(200, json={"choices": [{"message": {"content": "invalid label"}}]}),
        httpx.Response(503),
    ]
    def handler(request):
        calls.append(request)
        return responses[len(calls) - 1]
    gateway = OpenAICompatibleChatModel(
        Settings(_env_file=None, llm_api_key="fixture-key"), transport=httpx.MockTransport(handler),
    )
    client = EpisodeModel(gateway, GenerationConfig(retry_attempts=3, retry_delay_seconds=0))
    with pytest.raises(ModelGatewayError, match="after 3 attempts") as caught:
        await asking_question_flag(client, "default", [{"role": "assistant", "content": "多久了？"}])
    assert len(calls) == 3
    assert not caught.value.retryable


async def test_retry_after_is_respected_with_short_jitter_and_cap(monkeypatch):
    monkeypatch.setattr(compat, "_RETRY_RANDOM", SimpleNamespace(uniform=lambda low, high: high))
    sleep = AsyncMock()
    monkeypatch.setattr(compat.asyncio, "sleep", sleep)
    errors = [
        ModelGatewayError("busy", status_code=503, retry_after_seconds=2),
        ModelGatewayError("busy", status_code=503),
        ModelGatewayError("busy", status_code=503),
        "ok",
    ]
    invoke = AsyncMock(side_effect=errors)
    result = await compat.retry_n_times(invoke, [], n_times=4, delay_seconds=1, max_delay_seconds=1.5)
    assert result == "ok"
    assert [call.args[0] for call in sleep.await_args_list] == [2.5, 1.5, 1.5]


async def test_retry_after_larger_than_remaining_budget_stops_without_early_retry(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr(compat.asyncio, "sleep", sleep)
    invoke = AsyncMock(side_effect=ModelGatewayError(
        "HTTP 503; reason=request_queue_full", status_code=503, retry_after_seconds=60,
    ))
    with pytest.raises(ModelGatewayError, match="time budget exhausted") as caught:
        await compat.retry_n_times(invoke, [], deadline=time.monotonic() + 1)
    assert invoke.await_count == 1
    sleep.assert_not_awaited()
    assert not caught.value.retryable
    assert "reason=request_queue_full" in str(caught.value)


async def test_shared_round_deadline_cancels_generation_after_classifier_used_budget():
    class Model:
        retry_total_timeout_seconds = 0.1
        retry_max_delay_seconds = 5
        def __init__(self):
            self.calls = []
            self.cancelled = False
        async def generate(self, messages, *, thinking=False, **kwargs):
            self.calls.append(thinking)
            if not thinking:
                await asyncio.sleep(0.03)
                return "YES"
            try:
                await asyncio.Event().wait()
            finally:
                self.cancelled = True
    model = Model()
    client = EpisodeModel(model, GenerationConfig(retry_attempts=3, retry_delay_seconds=0))
    assert await asking_question_flag(client, "default", [{"role": "assistant", "content": "多久了？"}])
    deadline = client.retry_deadline
    with pytest.raises(ModelGatewayError, match="time budget exhausted") as caught:
        await compat.call_llm_with_retry(client, [], "default", thinking=True)
    assert client.retry_deadline == deadline
    assert model.calls == [False, True]
    assert model.cancelled and not caught.value.retryable

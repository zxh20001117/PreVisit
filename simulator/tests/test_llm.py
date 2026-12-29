import json

import httpx
import pytest

from patient_simulator.config import Settings
from patient_simulator.llm import ModelGatewayError, OpenAICompatibleChatModel


async def test_chat_completions_request_contract_and_trace_headers() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "http://127.0.0.1:8001/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer mock-key"
        assert request.headers["Content-Type"] == "application/json"
        assert request.headers["X-Trace-Id"] == "trace-123"
        assert request.headers["X-Request-Id"] == "rpc-456"

        payload = json.loads(request.content)
        assert payload == {
            "model": "judge-model",
            "messages": [{"role": "user", "content": "你好"}],
            "temperature": 0.8,
            "max_tokens": 160,
            "stream": False,
        }
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": "有点疼。"}}
                ]
            },
        )

    # This is a fixed request-contract test, independent of the local .env.
    settings = Settings(
        llm_api_key="mock-key",
        llm_base_url="http://127.0.0.1:8001/v1",
        llm_model="judge-model",
        llm_temperature=0.8,
        llm_max_tokens=160,
    )
    model = OpenAICompatibleChatModel(
        settings=settings,
        transport=httpx.MockTransport(handler),
    )

    reply = await model.generate(
        [{"role": "user", "content": "你好"}],
        trace_id="trace-123",
        rpc_id="rpc-456",
    )

    assert reply == "有点疼。"


async def test_chat_completions_omits_optional_trace_headers() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "X-Trace-Id" not in request.headers
        assert "X-Request-Id" not in request.headers
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "不记得了。"}}]},
        )

    model = OpenAICompatibleChatModel(
        settings=Settings(llm_api_key="mock-key"),
        transport=httpx.MockTransport(handler),
    )

    reply = await model.generate([{"role": "user", "content": "多久了？"}])

    assert reply == "不记得了。"


async def test_model_and_token_overrides_preserve_trace_headers() -> None:
    payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["X-Trace-Id"] == "behavior-trace"
        assert request.headers["X-Request-Id"] == "behavior-rpc"
        payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "生成的回复"}}]},
        )

    model = OpenAICompatibleChatModel(
        settings=Settings(
            _env_file=None,
            llm_api_key="mock-key",
            llm_model="configured-model",
            llm_temperature=0.8,
            llm_max_tokens=160,
        ),
        transport=httpx.MockTransport(handler),
    )
    messages = [{"role": "user", "content": "检查这条回复"}]

    await model.generate(
        messages,
        model="thinking-model",
        max_tokens=2048,
        trace_id="behavior-trace",
        rpc_id="behavior-rpc",
    )
    await model.generate(
        messages,
        trace_id="behavior-trace",
        rpc_id="behavior-rpc",
    )

    assert payloads == [
        {
            "model": "thinking-model",
            "messages": messages,
            "temperature": 0.8,
            "max_tokens": 2048,
            "stream": False,
        },
        {
            "model": "configured-model",
            "messages": messages,
            "temperature": 0.8,
            "max_tokens": 160,
            "stream": False,
        },
    ]


@pytest.mark.parametrize("model_name", [None, "default"])
async def test_default_model_alias_uses_configured_model(model_name: str | None) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["model"] == "configured-model"
        assert payload["max_tokens"] == 160
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "患者回复"}}]},
        )

    model = OpenAICompatibleChatModel(
        settings=Settings(
            _env_file=None,
            llm_api_key="mock-key",
            llm_model="configured-model",
            llm_max_tokens=160,
        ),
        transport=httpx.MockTransport(handler),
    )

    assert await model.generate([], model=model_name) == "患者回复"


async def test_missing_key_fails_before_sending_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        pytest.fail("A request must not be sent without LLM_API_KEY")

    model = OpenAICompatibleChatModel(
        settings=Settings(_env_file=None, llm_api_key=""),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(ModelGatewayError, match="LLM_API_KEY is not configured"):
        await model.generate([], model="thinking-model", max_tokens=2048)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(503, json={"error": "unavailable"}),
        httpx.Response(200, content="invalid JSON"),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"choices": [{"message": {}}]}),
        httpx.Response(200, json={"choices": None}),
    ],
)
async def test_gateway_wraps_invalid_responses(response: httpx.Response) -> None:
    model = OpenAICompatibleChatModel(
        settings=Settings(_env_file=None, llm_api_key="mock-key"),
        transport=httpx.MockTransport(lambda request: response),
    )

    with pytest.raises(ModelGatewayError, match="model API request failed") as error:
        await model.generate([], model="thinking-model", max_tokens=2048)

    assert error.value.__cause__ is not None


async def test_gateway_wraps_transport_failure() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    model = OpenAICompatibleChatModel(
        settings=Settings(_env_file=None, llm_api_key="mock-key"),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(ModelGatewayError, match="model API request failed") as error:
        await model.generate([], model="thinking-model", max_tokens=2048)

    assert isinstance(error.value.__cause__, httpx.ReadTimeout)
    assert "ReadTimeout" in str(error.value)
    assert "LLM_TIMEOUT_SECONDS=" in str(error.value)


@pytest.mark.parametrize("status", [400, 401, 403, 404, 429, 500, 503])
async def test_gateway_reports_upstream_status_without_echoing_response_or_credentials(status):
    model = OpenAICompatibleChatModel(
        settings=Settings(_env_file=None, llm_api_key="mock-key"),
        transport=httpx.MockTransport(lambda request: httpx.Response(
            status, json={"error": "mock-key private-patient-text"},
        )),
    )
    with pytest.raises(ModelGatewayError, match=f"HTTP {status}") as error:
        await model.generate([])
    assert "mock-key" not in str(error.value)
    assert "private-patient-text" not in str(error.value)


async def test_gateway_reports_connection_failure_without_echoing_exception_text():
    def handler(request):
        raise httpx.ConnectError("mock-key private-patient-text", request=request)

    model = OpenAICompatibleChatModel(
        settings=Settings(_env_file=None, llm_api_key="mock-key"),
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(ModelGatewayError, match="ConnectError") as error:
        await model.generate([])
    assert "mock-key" not in str(error.value)
    assert "private-patient-text" not in str(error.value)


async def test_gateway_exposes_context_budget_numbers_without_patient_text():
    message = (
        "Requested token count exceeds the model's maximum context length of 24576 tokens. "
        "You requested a total of 25384 tokens: 9000 tokens from the input messages "
        "and 16384 tokens for the completion. mock-key private-patient-text"
    )
    model = OpenAICompatibleChatModel(
        settings=Settings(_env_file=None, llm_api_key="mock-key"),
        transport=httpx.MockTransport(lambda request: httpx.Response(
            400, json={"error": {"message": message, "type": "BadRequestError"}},
        )),
    )
    with pytest.raises(ModelGatewayError) as error:
        await model.generate([], max_tokens=2048, thinking=True)
    diagnostic = str(error.value)
    for field in (
        "HTTP 400", "reason=context_length_exceeded", "context_limit=24576",
        "requested_tokens=25384", "input_tokens=9000", "completion_tokens=16384",
        "request_max_tokens=8192", "thinking=True", "upstream_error_id=",
    ):
        assert field in diagnostic
    assert "mock-key" not in diagnostic
    assert "private-patient-text" not in diagnostic


@pytest.mark.parametrize("as_json", [False, True])
async def test_gateway_identifies_queue_rejection_even_when_upstream_uses_400(as_json):
    message = "The request queue is full. mock-key private-patient-text"
    response = httpx.Response(400, **(
        {"json": {"detail": message}} if as_json else {"text": message}
    ))
    model = OpenAICompatibleChatModel(
        settings=Settings(_env_file=None, llm_api_key="mock-key"),
        transport=httpx.MockTransport(lambda request: response),
    )
    with pytest.raises(ModelGatewayError, match="reason=request_queue_full") as error:
        await model.generate([], max_tokens=2048, thinking=False)
    assert "request_max_tokens=2048" in str(error.value)
    assert "mock-key" not in str(error.value)
    assert "private-patient-text" not in str(error.value)


async def test_gateway_exposes_input_only_length_rejection_without_body_text():
    model = OpenAICompatibleChatModel(
        settings=Settings(_env_file=None, llm_api_key="mock-key"),
        transport=httpx.MockTransport(lambda request: httpx.Response(400, json={
            "error": {"message": "The input (25000 tokens) is longer than the model's "
                      "context length (24576 tokens). mock-key private-patient-text"},
        })),
    )
    with pytest.raises(ModelGatewayError, match="reason=input_length_exceeded") as error:
        await model.generate([], max_tokens=2048)
    assert "input_tokens=25000" in str(error.value)
    assert "context_limit=24576" in str(error.value)
    assert "mock-key" not in str(error.value)
    assert "private-patient-text" not in str(error.value)


async def test_gateway_explains_empty_reply_at_token_limit():
    model = OpenAICompatibleChatModel(
        settings=Settings(_env_file=None, llm_api_key="mock-key"),
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"choices": [{
            "finish_reason": "length", "message": {"content": "", "reasoning_content": "private reasoning"},
        }]})),
    )
    with pytest.raises(ModelGatewayError, match="token limit reached") as error:
        await model.generate([])
    assert "private reasoning" not in str(error.value)


@pytest.mark.parametrize("content", ["", "   ", None, 12, []])
async def test_gateway_rejects_empty_or_non_text_content(content: object) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    model = OpenAICompatibleChatModel(
        settings=Settings(_env_file=None, llm_api_key="mock-key"),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(ModelGatewayError, match="model API returned an empty reply"):
        await model.generate([], model="thinking-model", max_tokens=2048)

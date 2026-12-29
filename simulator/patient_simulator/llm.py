import hashlib
import math
import re
import time
from datetime import UTC
from email.utils import parsedate_to_datetime
from typing import Protocol

import httpx

from patient_simulator.config import Settings


class ModelGatewayError(RuntimeError):
    def __init__(self, message, *, retryable=True, status_code=None, retry_after_seconds=None):
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds


def _retry_after_seconds(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After")
    if value is None:
        return None
    try:
        delay = float(value)
    except ValueError:
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                date = date.replace(tzinfo=UTC)
            delay = date.timestamp() - time.time()
        except (ValueError, TypeError, OverflowError):
            return None
    return max(0.0, delay) if math.isfinite(delay) else None


def _safe_upstream_error(response: httpx.Response) -> tuple[str, str]:
    """Expose known failure categories/numbers, never arbitrary upstream text."""
    message = ""
    try:
        data = response.json()
    except ValueError:
        data = None
    if isinstance(data, dict):
        error = data.get("error", data)
        if isinstance(error, dict):
            message = error.get("message", data.get("detail", ""))
        elif isinstance(error, str):
            message = error
    if not isinstance(message, str):
        message = ""
    # Some gateways return plain-text errors. Only the fixed categories and
    # numeric fields below may leave this function, regardless of body format.
    text = (message or response.text[:65536]).lower()
    fields = []
    if "maximum context length" in text or "context_length_exceeded" in text:
        reason = "context_length_exceeded"
        patterns = {
            "context_limit": r"maximum context length(?:\s+of|\s+is)?\s*[:=]?\s*([\d,]{1,16})",
            "requested_tokens": r"requested a total of\s+([\d,]{1,16})\s+tokens",
            "input_tokens": r"([\d,]{1,16})\s+tokens\s+from the input",
            "completion_tokens": r"([\d,]{1,16})\s+tokens\s+for the completion",
        }
        for name, pattern in patterns.items():
            match = re.search(pattern, text)
            if match and match[1].replace(",", "").isdigit():
                fields.append(f"{name}={int(match[1].replace(',', ''))}")
    elif "is longer than the model's context length" in text:
        reason = "input_length_exceeded"
        for name, pattern in {
            "input_tokens": r"the input\s*\(([\d,]{1,16})\s+tokens\)",
            "context_limit": r"context length\s*\(([\d,]{1,16})\s+tokens\)",
        }.items():
            match = re.search(pattern, text)
            if match and match[1].replace(",", "").isdigit():
                fields.append(f"{name}={int(match[1].replace(',', ''))}")
    elif "request queue is full" in text:
        reason = "request_queue_full"
    elif "too many requests" in text or "rate limit" in text:
        reason = "rate_limited"
    elif "out of memory" in text:
        reason = "upstream_out_of_memory"
    else:
        reason = "unclassified"
        parameters = [
            name for name in (
                "max_tokens", "max_new_tokens", "max_completion_tokens", "temperature",
                "top_p", "top_k", "model", "messages", "thinking", "enable_thinking",
                "chat_template_kwargs", "stream",
            ) if re.search(rf"\b{name}\b", text)
        ]
        if parameters and any(word in text for word in (
            "unsupported", "unrecognized", "not supported", "extra inputs are not permitted",
        )):
            reason = "unsupported_request_parameter"
        elif parameters and any(word in text for word in (
            "must be", "should be", "must satisfy", "invalid value", "out of range",
        )):
            reason = "invalid_request_parameter"
        if reason != "unclassified":
            fields.append("parameters=" + ",".join(parameters))
            bounds = re.search(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", text)
            if bounds:
                fields.extend([f"min_value={bounds[1]}", f"max_value={bounds[2]}"])
    fingerprint = hashlib.sha256(response.content).hexdigest()[:12]
    return reason, "; ".join([f"reason={reason}", *fields, f"upstream_error_id={fingerprint}"])


class ChatModel(Protocol):
    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        trace_id: str | None = None,
        rpc_id: str | None = None,
        thinking: bool | None = None,
    ) -> str: ...


class OpenAICompatibleChatModel:
    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._settings = settings
        self._transport = transport
        self.retry_total_timeout_seconds = settings.llm_retry_total_timeout_seconds
        self.retry_max_delay_seconds = settings.llm_retry_max_delay_seconds

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        trace_id: str | None = None,
        rpc_id: str | None = None,
        thinking: bool | None = None,
    ) -> str:
        if not self._settings.llm_api_key:
            raise ModelGatewayError("LLM_API_KEY is not configured", retryable=False)

        url = f"{self._settings.llm_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._settings.llm_api_key}",
            "Content-Type": "application/json",
        }
        if trace_id:
            headers["X-Trace-Id"] = trace_id
        if rpc_id:
            headers["X-Request-Id"] = rpc_id
        payload = {
            "model": self._settings.llm_model if model in (None, "default") else model,
            "messages": messages,
            "temperature": self._settings.llm_temperature if temperature is None else temperature,
            "max_tokens": (
                self._settings.llm_max_tokens if max_tokens is None else max_tokens
            ),
            "stream": False,
        }
        if thinking is not None:
            payload["thinking"] = {"type": "enabled" if thinking else "disabled"}
            payload["chat_template_kwargs"] = {"thinking": thinking, "enable_thinking": thinking}
            if thinking:
                payload["max_tokens"] = max(payload["max_tokens"], 8192)

        try:
            async with httpx.AsyncClient(
                timeout=self._settings.llm_timeout_seconds,
                transport=self._transport,
            ) as client:
                response = await client.post(url, headers=headers, json=payload)
                response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            hint = {
                400: "check model request parameters",
                401: "check LLM_API_KEY",
                403: "check LLM_API_KEY and model access permissions",
                404: "check LLM_BASE_URL and LLM_MODEL",
                429: "upstream rate limit or quota exceeded",
            }.get(status, "upstream server error" if status >= 500 else "upstream rejected the request")
            reason, diagnostic = _safe_upstream_error(exc.response)
            temporary_400 = status == 400 and reason in {
                "request_queue_full", "rate_limited", "upstream_out_of_memory",
            }
            retryable = status in {408, 425, 429} or status >= 500 or temporary_400
            if reason in {
                "context_length_exceeded", "input_length_exceeded",
                "unsupported_request_parameter", "invalid_request_parameter",
            }:
                retryable = False
            retry_after = _retry_after_seconds(exc.response)
            raise ModelGatewayError(
                f"model API request failed: HTTP {status} ({hint}); {diagnostic}; "
                f"request_max_tokens={payload['max_tokens']}; thinking={thinking}",
                retryable=retryable, status_code=status, retry_after_seconds=retry_after,
            ) from exc
        except httpx.TimeoutException as exc:
            raise ModelGatewayError(
                f"model API request failed: {type(exc).__name__} "
                f"(LLM_TIMEOUT_SECONDS={self._settings.llm_timeout_seconds:g})"
            ) from exc
        except httpx.HTTPError as exc:
            raise ModelGatewayError(
                f"model API request failed: {type(exc).__name__} (check network, proxy and TLS settings)"
            ) from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise ModelGatewayError("model API request failed: response is not valid JSON") from exc
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelGatewayError(
                "model API request failed: response is missing valid choices[0].message.content"
            ) from exc

        if not isinstance(content, str) or not content.strip():
            if data["choices"][0].get("finish_reason") == "length":
                raise ModelGatewayError("model API returned an empty reply: token limit reached (finish_reason=length)")
            raise ModelGatewayError("model API returned an empty reply")
        return content


class EpisodeModel:
    """Forward the episode's generation settings and per-request tracing."""

    def __init__(self, model, generation, trace_id=None, rpc_id=None):
        self.model = model
        self.generation = generation
        self.trace_id, self.rpc_id = trace_id, rpc_id
        self.retry_attempts = generation.retry_attempts
        self.retry_delay_seconds = generation.retry_delay_seconds
        # Operational limits apply to existing snapshots without changing data.
        timeout_s = getattr(model, "retry_total_timeout_seconds", 600.0)
        max_delay_s = getattr(model, "retry_max_delay_seconds", 5.0)
        # Custom ChatModel implementations only promise generate(), not policy attributes.
        self.retry_deadline = time.monotonic() + (
            timeout_s if isinstance(timeout_s, (int, float)) else 600.0
        )
        self.retry_max_delay_seconds = (
            max_delay_s if isinstance(max_delay_s, (int, float)) else 5.0
        )

    async def generate(self, messages, *, model=None, thinking=False):
        return await self.model.generate(
            messages, model=model, max_tokens=self.generation.max_tokens,
            temperature=self.generation.temperature, trace_id=self.trace_id, rpc_id=self.rpc_id,
            thinking=thinking,
        )

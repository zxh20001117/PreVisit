"""Chat providers for the standalone evaluation runner."""

from __future__ import annotations

import os
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass
from importlib import import_module



@dataclass(frozen=True)
class ChatOptions:
    model: str
    base_url: str | None
    api_key_env: str | None
    sampling: dict
    extra_body: dict | None
    require_no_reasoning: bool = False


def _builtin_credentials(provider: str, options: ChatOptions) -> tuple[str, str]:
    if not options.base_url:
        raise ValueError("--base-url is required for the openai chat provider")
    base_url = options.base_url
    key_env = options.api_key_env or "OPENAI_API_KEY"

    api_key = os.environ.get(key_env)
    if not api_key:
        raise ValueError(f"set the API key environment variable {key_env}")
    return base_url, api_key


class UnexpectedReasoningError(RuntimeError):
    """The gateway returned evidence of thinking for a non-thinking evaluation."""


def _reported_reasoning_tokens(usage):
    if not isinstance(usage, dict):
        return False
    return any(
        (type(value) is int and value > 0 and re.search(r"(reasoning|thinking|thought).*token", key, re.IGNORECASE))
        or _reported_reasoning_tokens(value)
        for key, value in usage.items()
    )


def _assert_no_reasoning(result, model):
    payload = result.model_dump()
    message = payload["choices"][0].get("message") or {}
    content = message.get("content")
    has_reasoning_fields = any(
        value and re.search(r"reasoning|thinking|thought", key, re.IGNORECASE)
        for key, value in message.items()
    )
    has_thinking_tag = isinstance(content, str) and re.search(
        r"<(?:think|thinking|reasoning)(?:\s|>)", content, re.IGNORECASE
    )
    has_reasoning_tokens = any(
        _reported_reasoning_tokens(payload.get(key))
        for key in ("usage", "usageMetadata", "usage_metadata")
    )
    if has_reasoning_fields or has_thinking_tag or has_reasoning_tokens:
        raise UnexpectedReasoningError(f"Unexpected reasoning returned by {model}")


async def _complete_openai(client, options: ChatOptions, messages):
    result = await client.chat.completions.create(
        model=options.model,
        messages=messages,
        extra_body=options.extra_body,
        **options.sampling,
    )
    if options.require_no_reasoning:
        _assert_no_reasoning(result, options.model)
    choice = result.choices[0]
    message = choice.message
    if getattr(message, "tool_calls", None) or getattr(message, "function_call", None):
        return "", "tool_calls"
    return message.content or "", choice.finish_reason


@asynccontextmanager
async def open_model_chat(provider: str, options: ChatOptions):
    """Open a provider and yield its asynchronous text completion callable."""
    if options.require_no_reasoning and provider != "openai":
        raise ValueError("require_no_reasoning needs the openai chat provider")
    if provider not in {"openai"}:
        module_name, _, factory_name = provider.rpartition(".")
        if not module_name or not factory_name:
            raise ValueError("chat provider must be openai or a dotted factory")
        factory = getattr(import_module(module_name), factory_name, None)
        if not callable(factory):
            raise TypeError("chat provider factory is not callable")
        async with factory(options) as complete:
            if not callable(complete):
                raise TypeError(
                    "chat provider factory must yield a completion callable"
                )
            yield complete
        return

    from openai import AsyncOpenAI

    base_url, api_key = _builtin_credentials(provider, options)
    async with AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=120.0) as client:
        async def complete(messages):
            return await _complete_openai(client, options, messages)

        yield complete

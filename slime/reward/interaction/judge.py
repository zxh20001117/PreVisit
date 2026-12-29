"""Judge contract and fallback policy for this interaction reward only."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Awaitable, Callable, MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from numbers import Real
from time import perf_counter
from typing import Any, Literal

from previsit.reward.errors import (
    InvalidJudgeResponseError,
    LLMTimeoutError,
    TransientLLMError,
)
from previsit.reward.llm_config import get_reward_llm_config
import os

JUDGE_BASE_URL = "http://127.0.0.1:8001/v1"
JUDGE_MODEL = "judge-model"
JUDGE_TIMEOUT_SECONDS = 600
DEFAULT_JUDGE_SCORE = 0.5
FORMAT_REQUEST_ATTEMPTS = 3

JudgeStatus = Literal[
    "ok", "timeout_fallback", "transient_fallback", "invalid_response_fallback"
]
Messages = list[dict[str, Any]]
JudgeSender = Callable[[Messages], Awaitable[str]]


@dataclass(frozen=True)
class JudgeResult:
    """One route's aggregate score, with route-specific dimensions in details.

    attempts counts judge submissions, not the API controller's HTTP retries.
    Scoring records end-to-end evaluator duration, including queueing and retries.
    """

    score: float
    details: dict[str, Any] = field(default_factory=dict)
    judge_status: JudgeStatus = "ok"
    raw_judge_responses: list[str] = field(default_factory=list)
    attempts: int = 0
    duration_seconds: float | None = None

    def __post_init__(self):
        if isinstance(self.score, bool) or not isinstance(self.score, Real):
            raise TypeError("judge score must be a real number")
        if not math.isfinite(self.score):
            raise ValueError("judge score must be finite")
        object.__setattr__(self, "score", float(self.score))
        if not isinstance(self.details, dict):
            raise TypeError("judge details must be an object")
        if self.judge_status not in {
            "ok",
            "timeout_fallback",
            "transient_fallback",
            "invalid_response_fallback",
        }:
            raise ValueError("unknown judge status")
        if type(self.attempts) is not int or self.attempts < 0:
            raise ValueError("judge attempts must be a nonnegative integer")
        if self.duration_seconds is not None and (
            isinstance(self.duration_seconds, bool)
            or not isinstance(self.duration_seconds, Real)
            or not math.isfinite(self.duration_seconds)
            or self.duration_seconds < 0
        ):
            raise ValueError("judge duration must be finite and nonnegative")
        if not isinstance(self.raw_judge_responses, list) or any(
            not isinstance(response, str) for response in self.raw_judge_responses
        ):
            raise TypeError("raw judge responses must be a list of strings")


JudgeParser = Callable[[str], JudgeResult]


async def _send_llm(messages: Messages) -> str:
    from previsit.reward.llm_client import call_llm_with_retry_async

    config = get_reward_llm_config()
    if config is None:
        target = {
            "base_url": JUDGE_BASE_URL,
            "llm_name": JUDGE_MODEL,
            "api_key": os.environ.get("JUDGE_API_KEY", "unused"),
            "timeout": JUDGE_TIMEOUT_SECONDS,
        }
    else:
        # OpenAI SDK requires a nonempty key even for unauthenticated services.
        key = (
            os.environ[config.key_name or "JUDGE_API_KEY"] if config.auth == "env" else "unused"
        )
        target = {
            "base_url": config.base_url,
            "llm_name": config.model,
            "api_key": key,
            "timeout": config.request_timeout_s,
        }
    response, _, _ = await call_llm_with_retry_async(
        **target,
        messages=messages,
        thinking_flag=True,
        tools=None,
        temperature=0,
        is_json=False,
    )
    return response


_checkpoint = ContextVar("judge_checkpoint", default=None)


@contextmanager
def checkpoint_judge_results(results: MutableMapping[str, JudgeResult]):
    token = _checkpoint.set((results, Counter()))
    try:
        yield
    finally:
        _checkpoint.reset(token)


async def judge_messages(
    messages: Messages,
    parse_response: JudgeParser,
    *,
    send: JudgeSender | None = None,
    fallback_score: float = DEFAULT_JUDGE_SCORE,
) -> JudgeResult:
    checkpoint = _checkpoint.get()
    if checkpoint is None:
        return await _judge_messages(
            messages, parse_response, send=send, fallback_score=fallback_score
        )
    results, occurrences = checkpoint
    identity = [
        messages, fallback_score, FORMAT_REQUEST_ATTEMPTS,
        getattr(parse_response, "__module__", ""),
        getattr(parse_response, "__qualname__", ""),
    ]
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    key = f"{digest}:{occurrences[digest]}"
    occurrences[digest] += 1
    if key in results:
        return results[key]
    started = perf_counter()
    result = await _judge_messages(
        messages, parse_response, send=send, fallback_score=fallback_score
    )
    result = replace(result, duration_seconds=perf_counter() - started)
    results[key] = result
    return result


async def _judge_messages(
    messages: Messages,
    parse_response: JudgeParser,
    *,
    send: JudgeSender | None = None,
    fallback_score: float = DEFAULT_JUDGE_SCORE,
) -> JudgeResult:
    """Retry malformed content; default only for temporary request failures.

    A parser must raise InvalidJudgeResponseError for invalid scoring fields;
    JSONDecodeError is also a response error. Other exceptions propagate. API
    handles network retries; exhausted temporary failures return a marked default
    score without another retry loop. Credentials, parameters and code errors
    still propagate. Parser exceptions never enter request-failure fallback.
    """
    if (
        not isinstance(messages, list)
        or not messages
        or any(
            not isinstance(message, dict)
            or "role" not in message
            or "content" not in message
            for message in messages
        )
    ):
        raise TypeError("judge messages must be a nonempty message list")
    if type(FORMAT_REQUEST_ATTEMPTS) is not int or FORMAT_REQUEST_ATTEMPTS < 1:
        raise ValueError("format request attempts must be a positive integer")
    fallback = JudgeResult(score=fallback_score)
    sender = send if send is not None else _send_llm
    responses: list[str] = []
    format_errors: list[str] = []
    for attempt in range(1, FORMAT_REQUEST_ATTEMPTS + 1):
        try:
            response = await sender(messages)
        except (TransientLLMError, TimeoutError) as exc:
            return JudgeResult(
                score=fallback.score,
                judge_status=(
                    "timeout_fallback"
                    if isinstance(exc, (LLMTimeoutError, TimeoutError))
                    else "transient_fallback"
                ),
                attempts=attempt,
                raw_judge_responses=responses,
                details={
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "network_attempts": getattr(exc, "attempts", None),
                    "format_errors": format_errors,
                },
            )
        try:
            if not isinstance(response, str):
                responses.append(repr(response))
                raise InvalidJudgeResponseError("judge response must be text")
            responses.append(response)
            result = parse_response(response)
        except (InvalidJudgeResponseError, json.JSONDecodeError) as exc:
            format_errors.append(str(exc))
            continue
        if not isinstance(result, JudgeResult):
            raise TypeError("judge parser must return JudgeResult")
        return JudgeResult(
            score=result.score,
            details=result.details,
            raw_judge_responses=responses,
            attempts=attempt,
        )
    return JudgeResult(
        score=fallback.score,
        judge_status="invalid_response_fallback",
        attempts=FORMAT_REQUEST_ATTEMPTS,
        raw_judge_responses=responses,
        details={"format_errors": format_errors},
    )

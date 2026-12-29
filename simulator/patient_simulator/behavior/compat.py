"""Async model adapter and pure helpers for the patient behavior simulator."""

import asyncio
import json
import logging
import math
import random
import re
import time
from dataclasses import dataclass

from patient_simulator.llm import ModelGatewayError

_RETRY_RANDOM = random.SystemRandom()
_LOGGER = logging.getLogger(__name__)


@dataclass
class Message:
    role: str
    content: str | None = None

    def model_dump(self):
        return {"role": self.role, "content": self.content}


async def retry_n_times(
    func, argument_list, n_times=3, delay_seconds=1.0, *,
    deadline=None, max_delay_seconds=5.0,
):
    if not isinstance(n_times, int) or n_times < 1:
        raise ValueError("n_times must be a positive integer")
    if not math.isfinite(delay_seconds) or delay_seconds < 0:
        raise ValueError("delay_seconds must be finite and nonnegative")
    if not math.isfinite(max_delay_seconds) or max_delay_seconds <= 0:
        raise ValueError("max_delay_seconds must be finite and positive")
    deadline = time.monotonic() + 600.0 if deadline is None else deadline
    last_error = None
    attempts = 0

    def budget_error():
        suffix = f": {last_error}" if last_error is not None else ""
        return ModelGatewayError(
            f"LLM retry time budget exhausted after {attempts} attempts{suffix}",
            retryable=False, status_code=getattr(last_error, "status_code", None),
        )

    for attempt in range(n_times):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise budget_error() from last_error
        timeout = asyncio.timeout(remaining)
        try:
            attempts += 1
            async with timeout:
                return await func(*argument_list)
        except Exception as exc:
            if timeout.expired():
                raise budget_error() from exc
            if getattr(exc, "retryable", True) is False:
                raise
            last_error = exc
            if attempt + 1 < n_times:
                upper = min(max_delay_seconds, delay_seconds * 2 ** min(attempt, 30))
                wait = _RETRY_RANDOM.uniform(upper / 2, upper) if upper else 0.0
                retry_after = getattr(exc, "retry_after_seconds", None)
                if retry_after is not None:
                    # Respect the server's minimum, then spread simultaneous retries.
                    wait = max(wait, retry_after) + (
                        _RETRY_RANDOM.uniform(0, min(upper, 0.5)) if upper else 0.0
                    )
                remaining = deadline - time.monotonic()
                if wait >= remaining:
                    raise budget_error() from exc
                _LOGGER.warning(
                    "Retrying simulator model request: attempt=%s/%s status=%s "
                    "delay_s=%.3f remaining_s=%.3f",
                    attempt + 1, n_times, getattr(exc, "status_code", None), wait, remaining,
                )
                try:
                    async with asyncio.timeout(remaining):
                        await asyncio.sleep(wait)
                except TimeoutError:
                    raise budget_error() from exc
    if isinstance(last_error, ModelGatewayError):
        raise ModelGatewayError(
            f"LLM request failed after {attempts} attempts: {last_error}",
            retryable=False, status_code=last_error.status_code,
        ) from last_error
    raise RuntimeError(f"LLM request failed after {n_times} attempts") from last_error


async def call_llm_with_retry(client, messages, llm_name, *, thinking=None, retry=True):
    """Call the shared async text gateway and separate embedded model reasoning.

    Transport timeouts and authentication belong to the gateway. The behavior
    layer supplies the model for each classifier, generation, or revision call.
    """
    async def invoke():
        payload = [message.model_dump() if isinstance(message, Message) else message for message in messages]
        options = {} if thinking is None else {"thinking": thinking}
        original = await client.generate(payload, model=llm_name, **options)
        if not isinstance(original, str):
            raise ModelGatewayError("LLM returned non-text content")
        try:
            response, reasoning = _split_reasoning(original)
        except ValueError as exc:
            raise ModelGatewayError(str(exc)) from exc
        if not response.strip():
            raise ModelGatewayError("LLM returned empty content")
        return response, reasoning

    if not retry:
        # Classifiers own the single retry loop covering HTTP and output parsing.
        return await invoke()
    return await retry_n_times(
        invoke, [], n_times=getattr(client, "retry_attempts", 3),
        delay_seconds=getattr(client, "retry_delay_seconds", 1.0),
        deadline=getattr(client, "retry_deadline", None),
        max_delay_seconds=getattr(client, "retry_max_delay_seconds", 5.0),
    )


def _split_reasoning(original):
    """Only accept final text after complete, unnested reasoning blocks.

    Reject malformed or truncated blocks before HTML cleanup could turn their
    reasoning into apparent patient speech. Model errors are retried upstream.
    """
    markers = list(re.finditer(r"</?think\b[^>]*(?:>|$)", original, flags=re.IGNORECASE))
    if not markers:
        return original, ""
    opened_at = None
    thinking = []
    for marker in markers:
        tag = marker.group().lower()
        if tag == "<think>" and opened_at is None:
            opened_at = marker.start()
        elif tag == "</think>" and opened_at is not None:
            thinking.append(original[opened_at:marker.end()])
            opened_at = None
        else:
            raise ValueError("LLM returned malformed thinking tags without a clear final reply")
    if opened_at is not None:
        raise ValueError("LLM returned an incomplete thinking block without a final reply")
    return original[markers[-1].end():], "".join(thinking)


def parse_content_to_json(content):
    start_index = content.find('{')
    end_index = content.rfind('}')
    if start_index < 0 or end_index < start_index:
        raise ValueError("LLM response does not contain a JSON object")
    content_filtered = content[start_index:end_index+1]
    content_json = json.loads(content_filtered)
    if not isinstance(content_json, dict):
        raise ValueError("LLM response must contain a JSON object")
    return content_json

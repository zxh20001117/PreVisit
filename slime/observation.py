from __future__ import annotations

import json
from dataclasses import dataclass
from collections.abc import Callable
from typing import Any


class ObservationBudgetError(ValueError):
    pass


@dataclass(frozen=True)
class RenderedObservation:
    observation: dict[str, Any]
    json_text: str
    suffix_text: str
    token_ids: list[int]
    truncated: bool


def _safe_json(value: dict[str, Any]) -> str:
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _encode(tokenizer, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def _compact(value: Any, *, string_limit: int, list_limit: int) -> Any:
    if isinstance(value, str):
        if len(value) <= string_limit:
            return value
        return (
            value[:string_limit] + f"... [truncated {len(value) - string_limit} chars]"
        )
    if isinstance(value, list):
        items = [
            _compact(item, string_limit=string_limit, list_limit=list_limit)
            for item in value[:list_limit]
        ]
        if len(value) > list_limit:
            items.append({"truncated_items": len(value) - list_limit})
        return items
    if isinstance(value, dict):
        return {
            str(key): _compact(item, string_limit=string_limit, list_limit=list_limit)
            for key, item in value.items()
        }
    return value


def render_observation(
    observation: dict[str, Any],
    tokenizer,
    max_tokens: int,
    suffix_builder: Callable[[str], str],
) -> RenderedObservation:
    if max_tokens <= 0:
        raise ObservationBudgetError("observation token budget is exhausted")

    candidates: list[tuple[dict[str, Any], bool]] = [(observation, False)]
    for string_limit, list_limit in ((1024, 8), (512, 5), (256, 3), (128, 2), (64, 1)):
        candidates.append(
            (
                _compact(observation, string_limit=string_limit, list_limit=list_limit),
                True,
            )
        )
    candidates.append(
        (
            {
                "tool_name": observation.get("tool_name", ""),
                "success": bool(observation.get("success")),
                "error": "observation truncated to fit token budget",
            },
            True,
        )
    )

    seen: set[str] = set()
    for candidate, truncated in candidates:
        json_text = _safe_json(candidate)
        if json_text in seen:
            continue
        seen.add(json_text)
        suffix_text = suffix_builder(json_text)
        token_ids = _encode(tokenizer, suffix_text)
        if len(token_ids) <= max_tokens:
            return RenderedObservation(
                observation=candidate,
                json_text=json_text,
                suffix_text=suffix_text,
                token_ids=token_ids,
                truncated=truncated,
            )
    raise ObservationBudgetError(
        f"the minimal observation wrapper exceeds the {max_tokens}-token budget"
    )

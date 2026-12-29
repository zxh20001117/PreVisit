"""Parse the provisional scene/action prefix without modifying sampled text."""

from __future__ import annotations

import re
from typing import Any

_PREFIX = re.compile(
    r"\$([A-Za-z_]+),([A-Za-z_]+)\$|\$(chat)\$", re.IGNORECASE | re.ASCII
)
_ACTIONS = {"consult": {"ask", "conclusion"}, "chat": {"reply"}}


def visible_assistant_content(content: Any) -> str:
    """Read the visible body without changing sampled text or tokens."""
    if not isinstance(content, str):
        return ""
    return content.rsplit("</think>", 1)[-1].strip()


def strip_response_markers(text: str) -> str:
    """Remove recognizable tags from an interaction view, not sampled output.

    This does not repair or validate a declaration. Unrecognizable malformed
    text stays intact; known tags anywhere are removed to prevent a legacy
    simulator from treating an invalid turn as a conclusion.
    """
    # Removing a tag can expose another one inside malformed nested fragments.
    while True:
        cleaned = _PREFIX.sub("", text)
        if cleaned == text:
            return cleaned.strip()
        text = cleaned


def parse_response_marker(text: str) -> dict[str, str | None]:
    """Normalize scene/action only; preserve the raw marker, body and failed input."""
    if not isinstance(text, str):
        raise TypeError("response marker input must be a string")
    result = {
        "marker": None,
        "scene": None,
        "action": None,
        "content": text,
        "error": None,
    }
    match = _PREFIX.match(text.lstrip())
    if match is None:
        result["error"] = (
            "malformed_marker" if text.lstrip().startswith("$") else "missing_marker"
        )
        return result

    scene, action, chat_alias = match.groups()
    scene = (scene or chat_alias).lower()
    action = action.lower() if action is not None else "reply"
    result.update(marker=match.group(), scene=scene, action=action)
    body = text.lstrip()[match.end() :]
    if scene not in _ACTIONS:
        result["error"] = "invalid_scene"
    elif action not in _ACTIONS[scene]:
        result["error"] = "invalid_action"
    elif _PREFIX.search(body):
        result["error"] = "repeated_marker"
    else:
        result["content"] = body
    return result

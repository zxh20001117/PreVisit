"""Opt-in conclusion-only declaration parser; sampled output is never rewritten."""

from __future__ import annotations

import re

from .response_marker import strip_response_markers

SCENE_ACTION = "scene_action"
CONCLUSION_ONLY = "conclusion_only"

_CONCLUSION = re.compile(r"\$CONCLUSION\$", re.IGNORECASE | re.ASCII)
_OLD = re.compile(
    r"\$(?:CONSULT,[A-Za-z_]+|CHAT(?:,[A-Za-z_]+)?|ASK|REPLY)\$",
    re.IGNORECASE | re.ASCII,
)
_BROKEN = re.compile(r"\$\s*CONCLUSION\b", re.IGNORECASE | re.ASCII)


def strip_conclusion_markers(text: str) -> str:
    return strip_response_markers(_CONCLUSION.sub("", text))


def parse_conclusion_marker(text: str) -> dict[str, str | None]:
    if not isinstance(text, str):
        raise TypeError("conclusion marker input must be text")
    result = {
        "marker": None,
        "scene": None,
        "action": None,
        "content": text,
        "error": None,
    }
    match = _CONCLUSION.match(text.lstrip())
    if match is not None:
        result.update(marker=match.group(), scene="consult", action="conclusion")
        body = text.lstrip()[match.end() :]
        if _CONCLUSION.search(body):
            result["error"] = "repeated_marker"
        elif _OLD.search(body):
            result["error"] = "unexpected_marker"
        elif _BROKEN.search(body):
            result["error"] = "malformed_marker"
        elif not body.strip():
            result["error"] = "empty_conclusion"
        else:
            result["content"] = body
    elif _CONCLUSION.search(text):
        result["error"] = "late_marker"
    elif _OLD.search(text):
        result["error"] = "unexpected_marker"
    elif _BROKEN.search(text):
        result["error"] = "malformed_marker"
    return result

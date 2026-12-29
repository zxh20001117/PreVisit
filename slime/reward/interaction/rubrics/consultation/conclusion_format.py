"""Recognition of invalid declarations; never repair sampled output."""

import re

from ...output_protocol import CONCLUSION_ONLY, current_protocol

_TAG_LIKE = re.compile(r"\$[A-Za-z_][A-Za-z_, \t-]{0,63}\$", re.ASCII)
_OPEN_TAG = re.compile(r"^\s*\$[A-Za-z_]+(?:\s|$)", re.ASCII)
_XML_TAG = re.compile(r"</?conclusion\b[^>]*>", re.IGNORECASE | re.ASCII)


def error(turn) -> str | None:
    if current_protocol() != CONCLUSION_ONLY:
        return None
    if turn.declaration["error"] is not None:
        return turn.declaration["error"]
    # In this protocol ordinary ASK/CHAT have no tag. Recognize explicit tag-like
    # output, not an untagged medical summary inferred from its prose.
    text = turn.response
    if turn.declaration["action"] == "conclusion":
        # A legal parsed conclusion has already had its one valid tag removed.
        return "malformed_marker" if _TAG_LIKE.search(text) or _XML_TAG.search(text) else None
    if _TAG_LIKE.search(text) or _OPEN_TAG.search(text) or _XML_TAG.search(text):
        return "malformed_marker"
    return None

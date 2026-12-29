"""Minimal presentation cleanup; never truncate patient speech."""

import re

_SPEAKER_PREFIX = re.compile(r"^(?:患者|病人)\s*[：:]\s*")
_ELLIPSIS = re.compile(r"(?:\.{3,}|…+|⋯+|．{3,})+")
_LINE_BREAKS = re.compile(r"[\r\n\u0085\u2028\u2029]+")


def normalize_reply(raw_reply: str) -> str:
    if not isinstance(raw_reply, str):
        raise ValueError("Patient reply must be text")  # noqa: TRY004 -- keep the output-validation contract
    reply = raw_reply.strip()
    if len(reply) >= 2 and (reply[0], reply[-1]) in {(chr(34), chr(34)), ("“", "”")}:
        reply = reply[1:-1].strip()
    reply = _SPEAKER_PREFIX.sub("", reply)
    reply = _LINE_BREAKS.sub("", reply)
    return _ELLIPSIS.sub("。", reply).strip()

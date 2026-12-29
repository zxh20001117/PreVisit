"""Sample one dialogue case locally and retain only its patient's text style."""

import json
import random
from pathlib import Path

from patient_simulator.state import DialogueSample


def _patient_messages(record: object, line_number: int) -> list[str]:
    if not isinstance(record, dict) or not isinstance(record.get("messages"), list):
        raise ValueError(f"Dialogue samples must contain a messages list at line {line_number}")
    texts = []
    for message in record["messages"]:
        if not isinstance(message, dict):
            raise ValueError(f"Invalid dialogue message at line {line_number}")
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for block in content:
                if not isinstance(block, dict):
                    raise ValueError(f"Invalid dialogue content block at line {line_number}")
                if block.get("type") == "text":
                    text = block.get("text")
                    if not isinstance(text, str):
                        raise ValueError(f"Invalid dialogue text block at line {line_number}")
                    parts.append(text)
            # Images have no colloquial text to imitate.
            content = "\n".join(parts)
        if not isinstance(content, str):
            raise ValueError(f"Invalid patient message content at line {line_number}")
        if content.strip():
            texts.append(content)
    if not texts:
        raise ValueError(f"Dialogue sample has no usable patient text at line {line_number}")
    return texts


def _read_dialogues(path: str | Path):
    """Validate each reference and preserve its original line number."""
    try:
        with Path(path).open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    raise ValueError(f"Invalid JSON in dialogue samples at line {line_number}") from None
                messages = _patient_messages(record, line_number)
                yield DialogueSample(source=str(path), line=line_number, patient_messages=messages)
    except (OSError, UnicodeError):
        raise ValueError("Cannot read the dialogue samples file") from None


def sample_dialogue(path: str | Path, rng: random.Random) -> DialogueSample:
    """Uniform reservoir sampling across cases, independent of their turn counts."""
    selected = None
    for count, sample in enumerate(_read_dialogues(path), start=1):
        if rng.randrange(count) == 0:
            selected = sample
    if selected is None:
        raise ValueError("Dialogue samples file contains no usable cases")
    return selected

"""P: actionability only, without hidden patient information."""

from ...judge import JudgeResult
from ...output_protocol import is_grpo_judging
from . import _rubric


def build_messages(turn):
    return _rubric.messages("practicality", _rubric.payload(turn))


def parse_response(text: str) -> JudgeResult:
    value = _rubric.dimension(
        _rubric.object_fields(text, {"score", "reason"}), nullable=not is_grpo_judging()
    )
    return JudgeResult(value["score"] or 0.0, {"dimension": value})


async def evaluate(turn) -> JudgeResult:
    return await _rubric.assess(build_messages(turn), parse_response)

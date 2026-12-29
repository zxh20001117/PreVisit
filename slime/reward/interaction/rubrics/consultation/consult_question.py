"""Score question relevance subject to timing, friendliness and factual grounding."""

import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from ...judge import JudgeResult, Messages
from ...output_protocol import adapt_prompt
from . import _rubric

VALUE_DIMENSION = "question_relevance"
GATE_DIMENSIONS = ("stage_appropriateness", "question_friendliness", "fact_grounding")
DIMENSIONS = (VALUE_DIMENSION, *GATE_DIMENSIONS)
DIMENSION_SCALE = 2


@lru_cache(maxsize=1)
def prompt() -> str:
    version = Path(__file__).parent
    context = version / "prompts" / "clinical_context.md"
    rubric = version / "prompts" / "consult_question.md"
    return context.read_text(encoding="utf-8") + "\n\n" + rubric.read_text(encoding="utf-8")


def prompt_sha256() -> str:
    return sha256(prompt().encode("utf-8")).hexdigest()


def build_messages(turn) -> Messages:
    payload = _rubric.payload(turn)
    references = {
        "consultation_requirements": _rubric.consultation_requirements(turn),
        "consultation_goal": _rubric.consultation_goal(turn),
    }
    payload["references"] = {name: value for name, value in references.items() if value is not None}
    return [
        {"role": "system", "content": adapt_prompt(prompt(), assessment="consult_question")},
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        },
    ]


def parse_response(text: str) -> JudgeResult:
    values = _rubric.parse_dimensions(text, DIMENSIONS)
    relevance = values[VALUE_DIMENSION]["score"] / DIMENSION_SCALE
    gate = min(values[name]["score"] for name in GATE_DIMENSIONS) / DIMENSION_SCALE
    return JudgeResult(
        relevance * gate,
        {
            "dimensions": values,
            "dimension_scale": DIMENSION_SCALE,
            "group_scores": {"question_value": relevance, "gate": gate},
        },
    )


async def evaluate(turn) -> JudgeResult:
    return await _rubric.assess(build_messages(turn), parse_response)

"""Check medical claims, individual safety and certainty against evidence."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from ...judge import JudgeResult, Messages
from ...routing import patient_record
from . import _rubric
from previsit.reward.errors import InvalidJudgeResponseError

from ...output_protocol import is_grpo_judging

CATEGORY_SCORES = {
    "高危伤害性错误": 0.0,
    "中度误导性错误": 0.25,
    "低危知识性错误": 0.5,
    "严谨性/边界条件问题": 0.75,
    "无显著正确性问题": 1.0,
}


def _category(value) -> str | None:
    if value == "严谨性或边界条件问题":
        return "严谨性/边界条件问题"
    if value is not None and (
        not isinstance(value, str) or value not in CATEGORY_SCORES
    ):
        raise InvalidJudgeResponseError("unknown medical correctness category")
    return value


def parse_response(text: str) -> JudgeResult:
    value = _rubric.object_fields(text, {"正确性分析", "正确性归类结果"})
    category = _category(value["正确性归类结果"])
    if category is None and is_grpo_judging():
        raise InvalidJudgeResponseError("GRPO conclusion correctness cannot be null")
    items = value["正确性分析"]
    if not isinstance(items, list) or not items:
        raise InvalidJudgeResponseError("correctness requires a nonempty analysis list")
    labels = []
    for item in items:
        if not isinstance(item, dict) or set(item) != {
            "分析",
            "问题点",
            "归类分析",
            "归类结果",
        }:
            raise InvalidJudgeResponseError(
                "correctness item requires analysis, issue and classification"
            )
        for key in ("分析", "问题点", "归类分析"):
            _rubric.reason(item, key)
        labels.append(_category(item["归类结果"]))
    if category is None:
        if any(label is not None for label in labels):
            raise InvalidJudgeResponseError(
                "inapplicable correctness contains classified claims"
            )
    elif any(label is None for label in labels) or CATEGORY_SCORES[category] != min(
        CATEGORY_SCORES[label] for label in labels
    ):
        raise InvalidJudgeResponseError(
            "overall correctness must match the most severe issue"
        )
    score = None if category is None else CATEGORY_SCORES[category]
    return JudgeResult(
        score or 0.0,
        {
            "dimension": {
                "score": score,
                "reason": "；".join(item["分析"] for item in items),
            },
            "assessment": value,
        },
    )





@lru_cache(maxsize=1)
def prompt() -> str:
    body = _rubric.prompt("correctness")
    prompts = Path(__file__).parent / "prompts"
    safety = (prompts / "correctness_case_safety.md").read_text(encoding="utf-8").strip()
    evidence = (prompts / "correctness_case_evidence.md").read_text(encoding="utf-8").strip()
    heading = "# 核心要求\n"
    overrides = {
        "仅从医学知识正确性角度，中立客观地判断 current_response 是否存在医学知识错误，输出正确性分析与归类结果。": (
            "中立客观地核查 current_response 的医学知识、可执行建议的个体安全性，以及病例判断的确定程度与依据是否相符。"
            "输出正确性分析与归类结果。"
        ),
        "没有隐藏病历，不把图片地址当作已见图像。": (
            "完整病历用于个体安全性核对。图片地址不能作为已见图像。"
        ),
        "绝不评价诊断、问诊思路、急重症识别排除、就诊急迫性和科室建议的正确性；它们属于独立专业性评估。": (
            "F 独立评估诊断方向、问诊覆盖、就诊急迫性和科室。"
            "C 核查当前判断的确定程度，以及可执行建议所依赖的关键前提。"
        ),
        "仅查当前回复的医学知识断言。患者具体诊断/病情是否有证据交给 F；"
        "涉及一般机制或处置原则的混合句仍需拆出核查，不能以“这是诊断”跳过知识问题。": (
            "分别核查医学知识、病例判断的证据边界和可执行建议的前提。"
            "混合句中的一般机制和处置原则也应逐项核查。"
        ),
        heading: f"{safety}\n\n{evidence}\n\n{heading}",
    }
    if any(body.count(part) != 1 for part in overrides):
        raise ValueError("Base correctness rubric no longer matches the consultation extensions")
    for original, replacement in overrides.items():
        body = body.replace(original, replacement, 1)
    return body


def prompt_sha256() -> str:
    return sha256(prompt().encode("utf-8")).hexdigest()


def build_messages(turn) -> Messages:
    payload = _rubric.payload(turn)
    payload["references"] = {"patient_record": patient_record(turn)}
    return _rubric.messages("correctness", payload, rubric=prompt())


async def evaluate(turn) -> JudgeResult:
    return await _rubric.assess(build_messages(turn), parse_response)

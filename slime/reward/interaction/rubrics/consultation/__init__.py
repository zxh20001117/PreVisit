"""Score the entire interview as one consultation."""

from dataclasses import asdict, replace

from ...output_protocol import CONCLUSION_ONLY, current_protocol, is_grpo_judging
from ...judge import DEFAULT_JUDGE_SCORE, JUDGE_MODEL
from . import _rubric, conclusion_format, consult_result
from . import consult_question, correctness

NAME = "consultation"
MECHANISM_VERSION = 1
AGGREGATION = "route_specific"


async def _evaluate_conclusion(turn):
    result = await consult_result.evaluate_pfc(
        turn, evaluate_correctness=correctness.evaluate
    )
    return replace(
        result, details={**result.details, "stages": {"pfc": asdict(result)}}
    )


EVALUATORS = {
    "consult_question": consult_question.evaluate,
    "consult_result": _evaluate_conclusion,
}


async def evaluate(turn):
    return await EVALUATORS[turn.route](turn)


def prepare_turn(turn):
    if current_protocol() != CONCLUSION_ONLY or not is_grpo_judging():
        raise ValueError("Consultation requires conclusion-only GRPO")
    if (error := conclusion_format.error(turn)) is not None:
        return replace(turn, route=None, declaration={**turn.declaration, "error": error})
    if turn.alignment_error is not None:
        return replace(turn, route=None)
    route = "consult_result" if turn.declaration["action"] == "conclusion" else "consult_question"
    return replace(turn, route=route)


def score_turn(turn, result, state) -> dict:
    # State belongs to older strategies. Errors keep their evidence, not penalties.
    del state
    if is_grpo_judging() and conclusion_format.error(turn) is not None:
        return {
            "base_score": -1.0,
            "score": -1.0,
            "reward_weight": 1.0,
            "reward_component": "conclusion",
            "conclusion_format_error": turn.declaration["error"],
        }
    mismatch = turn.alignment_error == "scene_mismatch"
    scorable = (
        turn.declaration["error"] is None
        and turn.route is not None
        and (turn.alignment_error is None or mismatch)
    )
    base = result.score if result is not None and scorable else 0.0
    return {"base_score": base, "score": base, "reward_weight": 1.0}


def configuration() -> dict:
    config = {
        "routing": "pure_consultation",
        "judge_model": JUDGE_MODEL,
        "judge_fallback_score": DEFAULT_JUDGE_SCORE,
        "tag_error_score": 0.0,
        "conclusion_format_error_score": -1.0,
        "conclusion_routing": "valid_declaration_priority",
        "ask_decay": None,
        "prompt_sha256": _rubric.prompt_hashes(),
        "conclusion": {
            "diagnosis_reference": "private_route_gt",
            "department_scoring": "any_main_diagnosis_gt_match_or_half_for_escalation",
            "triage_level_gt": False,
            "assessment_requests": "independent_parallel",
            "aggregation": consult_result.AGGREGATION,
            "score_offset": consult_result.SCORE_OFFSET,
            "weights": dict(consult_result.PFC_WEIGHTS),
            "professionalism_aggregation": "shifted_harmonic_mean",
            "professionalism_dimensions": list(consult_result.professionalism.F_WEIGHTS),
            "professionalism_weights": dict(consult_result.professionalism.F_WEIGHTS),
            "professionalism_score_offset": consult_result.professionalism.SCORE_OFFSET,
            "correctness_scores": dict(consult_result.CORRECTNESS_SCORES),
            "max_score": consult_result.MAX_SCORE,
            "timing_gate": False,
            "fallback_policy": "default_capped_by_known_applicable_minimum",
        },
    }


    config["prompt_sha256"]["consult_question"] = consult_question.prompt_sha256()
    config["prompt_sha256"]["correctness"] = correctness.prompt_sha256()
    config["question"] = {
        "aggregation": "question_value_times_min_gate",
        "value_dimension": consult_question.VALUE_DIMENSION,
        "gate_dimensions": list(consult_question.GATE_DIMENSIONS),
        "dimension_scale": consult_question.DIMENSION_SCALE,
    }
    return config

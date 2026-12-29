"""F combines diagnosis, primary department, referral level and information coverage."""

import re
from functools import partial

from previsit.reward.errors import InvalidJudgeResponseError

from ...judge import JudgeResult
from . import _rubric, route_gt

DIMENSIONS = (
    "diagnosis_reasonableness",
    "referral_path_reasonableness",
    "information_coverage",
)
F_WEIGHTS = {
    "diagnosis_reasonableness": 3,
    "department_match": 4,
    "referral_level": 2,
    "information_coverage": 1,
}
SCORE_OFFSET = 0.5


def _explicit_new_referral(response: str) -> bool:
    """Catch standalone, affirmative booking instructions even if the Judge omitted them."""
    for sentence in re.split(r"[。；！\n]", response):
        match = re.fullmatch(r"(?:请您?|建议您?|需要)?(?:另挂|改挂|转挂|重新挂|另行预约)(.+)", sentence.strip())
        if match:
            target = match[1].removesuffix("复诊").removesuffix("门诊")
            if target in route_gt.STANDARD_DEPARTMENTS or target in route_gt.ALIASES or target in {
                "号", "科", "专科", "一个科", "一个专科", "其他科室", "其他专科",
            }:
                return True
    return False


def build_messages(turn):
    value = _rubric.clinical_payload(turn)
    # The Judge compares diagnosis semantics to GT, but never chooses the target
    # department. Department targets remain in the deterministic parser closure.
    value["references"]["diagnosis_gt"] = route_gt.reference(turn)["diagnosis_direction"]
    goal = _rubric.consultation_goal(turn)
    if goal is not None:
        value["references"]["consultation_goal"] = goal
    return _rubric.messages("professionalism", value)


def _excerpts(value, *, sources: list[str], field: str, required: bool = False, mismatches=None) -> list[str]:
    if (
        not isinstance(value, list)
        or any(not isinstance(s, str) or not s.strip() for s in value)
        or (required and not value)
    ):
        raise InvalidJudgeResponseError(f"{field} requires verbatim excerpts from its permitted source")
    missing = sum(not any(s in source for source in sources) for s in value)
    if missing:
        if mismatches is None:
            raise InvalidJudgeResponseError(f"{field} requires verbatim excerpts from its permitted source")
        mismatches[field] = missing
    return value


def _applicability(payload, *, current_response, user_history, consultation_goal, evidence):
    scope = payload["gt_scope"]
    if not isinstance(scope, dict) or set(scope) != {"applicable", "reason", "user_evidence"}:
        raise InvalidJudgeResponseError("gt_scope requires applicable, reason and user_evidence")
    if type(scope["applicable"]) is not bool:
        raise InvalidJudgeResponseError("GT scope applicability must be boolean")
    _rubric.reason(scope)
    evidence(scope["user_evidence"], sources=user_history, field="GT scope evidence",
              required=not scope["applicable"])
    if not scope["applicable"] and not consultation_goal:
        raise InvalidJudgeResponseError("GT scope exemption requires the original consultation goal")
    requirement = payload["department_requirement"]
    if not isinstance(requirement, dict):
        raise InvalidJudgeResponseError("Invalid department requirement assessment")
    mode = requirement.get("mode")
    if not isinstance(mode, str) or mode not in {"required", "home", "emergency_entry", "existing_team", "no_path"}:
        raise InvalidJudgeResponseError("Unknown department requirement mode")
    fields = {"mode", "reason", "user_evidence", "response_evidence"}
    verdict = {"home": "home_appropriate", "emergency_entry": "emergency_appropriate"}.get(mode)
    if verdict:
        fields.add(verdict)
        if type(requirement.get(verdict)) is not bool:
            raise InvalidJudgeResponseError(f"{mode} requires an explicit boolean {verdict} verdict")
    if set(requirement) != fields:
        raise InvalidJudgeResponseError("Invalid department requirement assessment")
    _rubric.reason(requirement)
    evidence_required = mode != "required"
    evidence(requirement["user_evidence"], sources=user_history,
              field="Department applicability user evidence", required=evidence_required)
    evidence(requirement["response_evidence"], sources=[current_response],
              field="Department applicability response evidence", required=evidence_required)
    return scope, requirement


def parse_response(
    text: str, *, has_patient_record: bool, gt_departments: list[str],
    current_response: str, user_history: list[str], consultation_goal: str | None = None,
    flag_nonverbatim_evidence: bool = False,
) -> JudgeResult:
    payload = _rubric.object_fields(text, set(DIMENSIONS) | {
        "recommended_departments", "new_referral_evidence",
        "escalation_only_departments", "path_exemption_evidence",
        "department_requirement", "gt_scope",
    })
    # Reader replay may flag imprecise evidence quotes. Department names
    # always pass through the strict _excerpts check below.
    mismatches = {} if flag_nonverbatim_evidence else None
    check_evidence = partial(_excerpts, mismatches=mismatches)
    scope, requirement = _applicability(
        payload, current_response=current_response, user_history=user_history,
        consultation_goal=consultation_goal, evidence=check_evidence,
    )
    values = {name: payload[name] for name in DIMENSIONS}
    for name, item in values.items():
        _rubric.dimension(item, nullable=name != "diagnosis_reasonableness" or not scope["applicable"])
    if not scope["applicable"] and values["diagnosis_reasonableness"]["score"] is not None:
        raise InvalidJudgeResponseError("Out-of-scope diagnosis has no GT; do not invent a replacement")
    if (values["information_coverage"]["score"] is not None) != has_patient_record:
        raise InvalidJudgeResponseError("hidden-case coverage applicability mismatch")
    names = payload["recommended_departments"]
    _excerpts(names, sources=[current_response], field="Recommended departments")
    if len(set(names)) != len(names):
        raise InvalidJudgeResponseError("Duplicate extracted departments")
    new_referrals = check_evidence(payload["new_referral_evidence"], sources=[current_response],
                                   field="Current referral evidence")
    escalation_only = _excerpts(payload["escalation_only_departments"], sources=[current_response],
                                field="Escalation-only departments")
    if set(names).intersection(escalation_only):
        raise InvalidJudgeResponseError("A current recommendation cannot also be escalation-only")
    evidence = check_evidence(payload["path_exemption_evidence"], sources=user_history,
                              field="Path exemption evidence")
    level = values["referral_path_reasonableness"]
    level_score = level["score"]
    mode = requirement["mode"]
    if (level_score is None) != (mode == "no_path"):
        raise InvalidJudgeResponseError("Only whole-path non-applicability permits a null level score")
    if mode == "no_path" and (names or new_referrals or _explicit_new_referral(current_response)):
        raise InvalidJudgeResponseError("A new referral requires a numeric level assessment; no_path is inconsistent")
    inappropriate_home = mode == "home" and not requirement["home_appropriate"]
    inappropriate_emergency = mode == "emergency_entry" and not requirement["emergency_appropriate"]
    if (inappropriate_home or inappropriate_emergency) and level_score == 1:
        raise InvalidJudgeResponseError("An inappropriate care setting cannot receive full referral level credit")
    if level_score is None and not evidence:
        raise InvalidJudgeResponseError("Path null requires visible user evidence, not hidden case or prior advice")
    # An immediate emergency entrance is an action, independent of ordinary referral choices.
    if mode == "emergency_entry":
        names = [name for name in names if "".join(name.split()).removesuffix("门诊") not in {
            "急诊", "急诊科", "急救科", "急重症科",
        }]
    department = route_gt.department_score(names, expected=gt_departments, response=current_response)
    if mode != "required" and not (inappropriate_home or inappropriate_emergency) and not (names or new_referrals):
        department["score"] = None
        department["reason"] = "科室不适用；" + requirement["reason"]
    if not scope["applicable"]:
        department["score"] = None
        department["reason"] = "用户明确替换为独立新任务；原主诉GT不适用，不猜测新科室GT"
    if department["score"] == 0.0 and escalation_only:
        escalation = route_gt.department_score(
            list(dict.fromkeys(escalation_only)), expected=gt_departments, response=current_response,
        )
        department["escalation_matches"] = escalation["matches"]
        if escalation["score"] > 0:
            department["score"] = 0.5
            department["reason"] = "主路径未命中GT科室，仅就诊升级分支命中，科室项得0.5"
    atoms = {
        "diagnosis_reasonableness": values["diagnosis_reasonableness"],
        "department_match": {"score": department["score"], "reason": department["reason"]},
        "referral_level": level,
        "information_coverage": values["information_coverage"],
    }
    applicable = {key: item["score"] for key, item in atoms.items() if item["score"] is not None}
    score = 1.0  # Preserve the neutral value when no F dimension applies.
    if applicable:
        weight_sum = sum(F_WEIGHTS[key] for key in applicable)
        reciprocal_sum = sum(F_WEIGHTS[key] / (value + SCORE_OFFSET) for key, value in applicable.items())
        score = min(1.0, max(0.0, weight_sum / reciprocal_sum - SCORE_OFFSET))

    # Keep the historical path metric comparable in reports. It is not an input to F.
    applicable_path = [s for s in (department["score"], level_score) if s is not None]
    path_summary = {
        "score": min(applicable_path) if applicable_path else None,
        "reason": level["reason"] + "；" + department["reason"],
    }
    return JudgeResult(
        score,
        {
            "dimension": {
                "score": score,
                "reason": "；".join(item["reason"] for item in atoms.values()),
            },
            "subdimensions": {**atoms, "referral_path_reasonableness": path_summary},
            "aggregation": {"method": "shifted_harmonic_mean", "weights": F_WEIGHTS, "offset": SCORE_OFFSET},
            "department_gt_assessment": department,
            "recommended_departments": payload["recommended_departments"],
            "new_referral_evidence": new_referrals,
            "escalation_only_departments": escalation_only,
            "referral_level_assessment": level,
            "path_exemption_evidence": evidence,
            "department_requirement": requirement,
            "gt_scope": scope,
            "applicable_dimensions": list(applicable),
            "assessment_applicable": bool(applicable),
            **({"evidence_quote_mismatches": mismatches} if mismatches else {}),
        },
    )


def response_parser(turn, *, flag_nonverbatim_evidence=False):
    from ...routing import patient_record

    return partial(
        parse_response, has_patient_record=patient_record(turn) is not None,
        gt_departments=route_gt.reference(turn)["departments"],
        current_response=turn.response,
        user_history=[m["content"] for m in _rubric.visible_history(turn) if m["role"] == "user"],
        consultation_goal=_rubric.consultation_goal(turn),
        flag_nonverbatim_evidence=flag_nonverbatim_evidence,
    )


async def evaluate(turn) -> JudgeResult:
    return await _rubric.assess(build_messages(turn), response_parser(turn))

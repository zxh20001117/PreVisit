"""Private GT contract and deterministic department matching for the consultation F score."""

import json
from copy import deepcopy
from pathlib import Path

from previsit.reward.errors import InvalidJudgeResponseError

STANDARD_DEPARTMENTS = frozenset(json.loads(
    (Path(__file__).parent / "department_names.json").read_text(encoding="utf-8")
))
# Only unambiguous aliases. No fuzzy matching or clinically plausible substitution.
ALIASES = {
    "心内科": "心血管内科", "心内": "心血管内科", "心外科": "心血管外科",
    "消化科": "消化内科", "呼吸科": "呼吸内科", "呼吸与危重症医学科": "呼吸内科",
    "神内科": "神经内科", "神内": "神经内科", "神外科": "神经外科",
    "肾科": "肾内科", "肾病科": "肾内科", "内分泌代谢科": "内分泌科",
    "耳鼻喉科": "耳鼻喉头颈外科", "皮肤科": "皮肤性病科",
    "急诊科": "急重症科", "急诊": "急重症科", "急救科": "急重症科",
    "普通外科": "普外科", "血液科": "血液内科", "肾脏内科": "肾内科",
    "内分泌与代谢病科": "内分泌科", "耳鼻咽喉科": "耳鼻喉头颈外科",
    "儿童内科": "小儿内科", "儿内科": "小儿内科", "儿童外科": "小儿外科",
    "儿外科": "小儿外科", "儿童眼科": "小儿眼科", "儿童皮肤科": "小儿皮肤科",
    "儿童耳鼻喉科": "小儿耳鼻喉科", "儿童骨科": "小儿骨科",
    "小儿口腔科": "儿童口腔科", "精神科": "精神心理科", "心理科": "精神心理科",
    "整形外科": "整形美容外科", "中西医结合科": "中医与西医结合临床科",
}


def reference(turn) -> dict:
    label = turn.rollout.label
    if not isinstance(label, dict) or "route_gt" not in label:
        raise ValueError("Consultation GT conclusion reward requires private label.route_gt; no guessed fallback")
    value = label["route_gt"]
    if not isinstance(value, dict) or set(value) != {"diagnosis_direction", "departments"}:
        raise ValueError("route_gt allows diagnosis_direction and departments only; no triage level")
    direction = value["diagnosis_direction"]
    if not isinstance(direction, dict) or set(direction) != {"primary_diagnosis", "differential_diagnosis"}:
        raise ValueError("Invalid diagnosis_direction GT fields")
    if not isinstance(direction["primary_diagnosis"], str) or not direction["primary_diagnosis"].strip():
        raise ValueError("GT primary diagnosis must be nonempty")
    differential = direction["differential_diagnosis"]
    if not isinstance(differential, list) or any(not isinstance(v, str) or not v.strip() for v in differential):
        raise ValueError("GT differentials must be a list of names")
    names = value["departments"]
    if not isinstance(names, list) or not names or len(set(names)) != len(names):
        raise ValueError("GT departments must be unique nonempty names")
    if any(name not in STANDARD_DEPARTMENTS for name in names):
        raise ValueError("GT departments must use the validated standard enumeration")
    return deepcopy(value)


def department_score(names: list[str], *, expected: list[str], response: str) -> dict:
    if not isinstance(names, list) or any(not isinstance(name, str) or not name.strip() for name in names):
        raise InvalidJudgeResponseError("recommended_departments must be raw department-name strings")
    if len(set(names)) != len(names):
        raise InvalidJudgeResponseError("Duplicate extracted departments")
    if any(name not in response for name in names):
        raise InvalidJudgeResponseError("Extracted department must occur verbatim in current_response")
    matches = []
    for raw in names:
        name = raw.strip()
        if name.endswith("门诊"):
            candidate = name[:-2].strip()
            if candidate in STANDARD_DEPARTMENTS or candidate in ALIASES:
                name = candidate  # Context suffix, not a nonstandard department alias.
        compact = "".join(name.split())
        normalized = compact if compact in STANDARD_DEPARTMENTS else ALIASES.get(compact)
        matches.append({"raw": raw, "normalized": normalized, "matches_gt": normalized in expected,
                        "standard_exact": name in STANDARD_DEPARTMENTS})
    score = max(
        (1.0 if item["standard_exact"] else 0.5 for item in matches if item["matches_gt"]),
        default=0.0,
    )
    return {"score": score, "expected": expected, "matches": matches,
            "reason": "针对本次主要诊断推荐的科室中，任一标准名命中GT得1，仅白名单别名命中得0.5；均未命中时核对升级分支"}

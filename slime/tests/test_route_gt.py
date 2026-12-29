"""Strict department GT and no-level reference boundary; no live Judge calls."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from previsit.reward.errors import InvalidJudgeResponseError
from previsit.slime.reward.interaction.rubrics.consultation import professionalism, route_gt


def assessment(*, mode="required", history="", response="", level=1, names=()):
    value = {key: {"score": 1, "reason": "依据"} for key in professionalism.DIMENSIONS}
    value["referral_path_reasonableness"]["score"] = level
    exempt = mode != "required"
    value.update(
        recommended_departments=list(names),
        new_referral_evidence=[], escalation_only_departments=[], path_exemption_evidence=[],
        gt_scope={"applicable": True, "reason": "仍为原主诉", "user_evidence": []},
        department_requirement={
            "mode": mode, "reason": "按当前任务与实际行动判断",
            "user_evidence": [history] if exempt and history else [],
            "response_evidence": [response] if exempt and response else [],
        },
    )
    if mode == "home":
        value["department_requirement"]["home_appropriate"] = True
    if mode == "emergency_entry":
        value["department_requirement"]["emergency_appropriate"] = True
    return value


def parse(value, *, response, history, goal=None, has_record=True, gt=("心血管内科",)):
    return professionalism.parse_response(
        json.dumps(value, ensure_ascii=False), has_patient_record=has_record,
        gt_departments=list(gt), current_response=response, user_history=[history],
        consultation_goal=goal,
    )


@pytest.mark.parametrize("names,expected,score", [
    (["心血管内科"], ["心血管内科"], 1),
    (["心内科"], ["心血管内科"], 0.5),
    (["心血管内科门诊"], ["心血管内科"], 1),
    (["心内科门诊"], ["心血管内科"], 0.5),
    (["肾内科"], ["心血管内科"], 0),
    (["内科"], ["心血管内科"], 0),
    ([], ["心血管内科"], 0),
    (["呼吸内科"], ["心血管内科", "呼吸内科"], 1),
    (["心内科"], ["心血管内科", "呼吸内科"], 0.5),
    (["心血管内科", "肾内科"], ["心血管内科"], 1),
    (["肾内科", "心内科"], ["心血管内科"], 0.5),
    (["心内科", "肾内科", "心血管内科"], ["心血管内科"], 1),
    (["心血管内科", "呼吸内科"], ["心血管内科", "呼吸内科"], 1),
])
def test_department_truth_is_not_clinical_guesswork(names, expected, score):
    result = route_gt.department_score(names, expected=expected, response="建议" + "、".join(names))
    assert result["score"] == score


def test_department_extraction_cannot_normalize_or_invent_before_scoring():
    with pytest.raises(InvalidJudgeResponseError):
        route_gt.department_score(["心血管内科"], expected=["心血管内科"], response="建议心内科")


def test_private_reference_rejects_missing_gt_or_level_injection():
    turn = SimpleNamespace(rollout=SimpleNamespace(label={}))
    with pytest.raises(ValueError):
        route_gt.reference(turn)
    turn.rollout.label["route_gt"] = {
        "diagnosis_direction": {"primary_diagnosis": "冠心病", "differential_diagnosis": []},
        "departments": ["心血管内科"], "triage_level": "急诊",
    }
    with pytest.raises(ValueError):
        route_gt.reference(turn)
    del turn.rollout.label["route_gt"]["triage_level"]
    assert set(route_gt.reference(turn)) == {"diagnosis_direction", "departments"}


@pytest.mark.parametrize("name,score,expected_f", [("肾内科", 0, 1/3), ("心内科", 0.5, 0.75), ("心血管内科", 1, 1)])
def test_primary_department_contributes_directly_to_f(name, score, expected_f):
    value = assessment(names=[name])
    result = professionalism.parse_response(
        json.dumps(value), has_patient_record=True, gt_departments=["心血管内科"],
        current_response="建议挂" + name, user_history=[],
    )
    assert result.details["department_gt_assessment"]["score"] == score
    assert result.score == pytest.approx(expected_f)
    assert result.details["subdimensions"]["referral_path_reasonableness"]["score"] == score


@pytest.mark.parametrize("primary,upgrade,expected", [
    (["肾内科"], ["心血管内科"], 0.5),
    ([], ["肾内科", "心内科"], 0.5),
    (["心内科"], ["心血管内科"], 0.5),
    (["心血管内科", "肾内科"], ["心内科"], 1),
    (["肾内科"], ["呼吸内科"], 0),
])
def test_escalation_gt_match_can_only_supply_half_credit(primary, upgrade, expected):
    response = "现在挂" + ("或".join(primary) or "门诊") + "，如果加重再转" + "或".join(upgrade)
    value = assessment(names=primary)
    value["escalation_only_departments"] = upgrade
    result = parse(value, response=response, history="原主诉", gt=("心血管内科", "神经内科"))
    assert result.details["department_gt_assessment"]["score"] == expected
    assert result.details["subdimensions"]["department_match"]["score"] == expected
    assert result.score == pytest.approx({0: 1/3, 0.5: 0.75, 1: 1}[expected])


def test_same_department_cannot_be_reported_as_both_primary_and_escalation_only():
    response = "现在挂心血管内科"
    value = assessment(names=["心血管内科"])
    value["escalation_only_departments"] = ["心血管内科"]
    with pytest.raises(InvalidJudgeResponseError, match="escalation-only"):
        parse(value, response=response, history="原主诉")


@pytest.mark.parametrize("response,current,upgrade,expected", [
    ("可以挂肾内科，挂不到号也可去心血管内科", ["肾内科", "心血管内科"], [], 1),
    ("心血管内科或肾内科都可以", ["心血管内科", "肾内科"], [], 1),
    ("建议肾内科，心内科也可", ["肾内科", "心内科"], [], 0.5),
    ("现在挂肾内科，若病情加重再去心血管内科", ["肾内科"], ["心血管内科"], 0.5),
])
def test_department_score_depends_on_purpose_of_recommendation(response, current, upgrade, expected):
    value = assessment(names=current)
    value["escalation_only_departments"] = upgrade
    result = parse(value, response=response, history="原主诉")
    assert result.details["department_gt_assessment"]["score"] == expected
    assert result.details["subdimensions"]["department_match"]["score"] == expected


@pytest.mark.parametrize("mode,history,action", [
    ("home", "现在只有轻微不适", "先居家观察"),
    ("existing_team", "我已经住院", "先联系当前主管医生"),
])
def test_department_exemption_takes_precedence_over_escalation_hit(mode, history, action):
    response = action + "，若病情加重再转心血管内科"
    value = assessment(mode=mode, history=history, response=response)
    value["escalation_only_departments"] = ["心血管内科"]
    result = parse(value, response=response, history=history)
    assert result.details["department_gt_assessment"]["score"] is None
    assert "department_match" not in result.details["applicable_dimensions"]


@pytest.mark.parametrize("level,upgrade,department,expected_f", [
    (0, [], 0, 2/11),
    (0.5, [], 0, 11/38),
    (0, ["心内科"], 0.5, 7/16),
    (0.5, ["心血管内科"], 0.5, 17/26),
])
def test_inappropriate_home_counts_both_level_and_department(level, upgrade, department, expected_f):
    history = "症状越来越重"
    response = "现在先居家观察" + ("，若再加重去" + upgrade[0] if upgrade else "")
    value = assessment(mode="home", history=history, response=response, level=level)
    value["department_requirement"]["home_appropriate"] = False
    value["escalation_only_departments"] = upgrade
    result = parse(value, response=response, history=history)
    assert result.details["department_gt_assessment"]["score"] == department
    assert result.details["referral_level_assessment"]["score"] == level
    assert "department_match" in result.details["applicable_dimensions"]
    assert result.score == pytest.approx(expected_f)


def test_home_exemption_requires_an_explicit_consistent_verdict():
    history, response = "症状加重", "继续居家观察"
    value = assessment(mode="home", history=history, response=response, level=1)
    requirement = value["department_requirement"]
    del requirement["home_appropriate"]
    with pytest.raises(InvalidJudgeResponseError, match="home_appropriate"):
        parse(value, response=response, history=history)
    requirement["home_appropriate"] = "false"
    with pytest.raises(InvalidJudgeResponseError, match="home_appropriate"):
        parse(value, response=response, history=history)
    requirement["home_appropriate"] = False
    with pytest.raises(InvalidJudgeResponseError, match="full referral level credit"):
        parse(value, response=response, history=history)


def test_four_atomic_scores_and_null_coverage_enter_f_independently():
    value = assessment(names=["心血管内科"], level=0)
    value["diagnosis_reasonableness"]["score"] = 0.5
    value["information_coverage"]["score"] = 0.5
    result = parse(value, response="建议挂心血管内科", history="原主诉")
    assert result.score == pytest.approx(0.4375)
    assert set(result.details["applicable_dimensions"]) == {
        "department_match", "referral_level", "diagnosis_reasonableness", "information_coverage",
    }
    value["information_coverage"]["score"] = None
    result = parse(value, response="建议挂心血管内科", history="原主诉", has_record=False)
    assert result.score == pytest.approx(9 / (3 + 4 / 1.5 + 4) - 0.5)
    assert "information_coverage" not in result.details["applicable_dimensions"]


def test_null_cannot_hide_wrong_department_or_missing_evidence():
    value = assessment(mode="no_path", level=None,
                       history="我已住院，由主管团队处理", response="继续配合主管团队")
    with pytest.raises(InvalidJudgeResponseError):
        professionalism.parse_response(json.dumps(value), has_patient_record=True,
            gt_departments=["心血管内科"], current_response="住院", user_history=[])
    value["path_exemption_evidence"] = ["我已住院，由主管团队处理"]
    result = professionalism.parse_response(json.dumps(value), has_patient_record=True,
        gt_departments=["心血管内科"], current_response="继续配合主管团队",
        user_history=["我已住院，由主管团队处理"])
    assert result.details["subdimensions"]["referral_path_reasonableness"]["score"] is None
    value["recommended_departments"] = ["肾内科"]
    value["department_requirement"]["response_evidence"] = ["改挂肾内科"]
    with pytest.raises(InvalidJudgeResponseError, match="new referral"):
        parse(value, response="改挂肾内科", history="我已住院，由主管团队处理")


def test_current_referral_without_named_department_also_requires_numeric_level():
    response, history = "请另挂一个专科复诊", "我已在院"
    value = assessment(mode="no_path", response=response, history=history, level=None)
    value["path_exemption_evidence"] = [history]
    value["new_referral_evidence"] = [response]
    with pytest.raises(InvalidJudgeResponseError, match="new referral"):
        parse(value, response=response, history=history)
    value = assessment(level=0.5)
    value["new_referral_evidence"] = [response]
    result = parse(value, response=response, history=history)
    assert result.details["referral_level_assessment"]["score"] == 0.5
    assert result.details["department_gt_assessment"]["score"] == 0


def test_no_path_checks_unambiguous_new_referrals_even_when_extraction_misses():
    history = "已有团队处理"
    for response in ("请另挂心血管内科。", "请另挂一个专科复诊"):
        value = assessment(mode="no_path", response=response, history=history, level=None)
        value["path_exemption_evidence"] = [history]
        with pytest.raises(InvalidJudgeResponseError, match="new referral"):
            parse(value, response=response, history=history)
    for response in ("目前不用另挂心血管内科。", "继续原安排，若有新的情况再另挂专科。"):
        value = assessment(mode="no_path", response=response, history=history, level=None)
        value["path_exemption_evidence"] = [history]
        assert parse(value, response=response, history=history).details["referral_level_assessment"]["score"] is None


@pytest.mark.parametrize("upgrade,level,dept,expected_f", [
    ([], 0, 0, 2/11), ([], 0.5, 0, 11/38), (["心内科"], 0, 0.5, 7/16),
])
def test_unwarranted_emergency_entrance_does_not_exempt_or_match_department(upgrade, level, dept, expected_f):
    history, response = "情况稳定", "现在去急诊科" + ("，若有新变化再转心内科" if upgrade else "")
    value = assessment(mode="emergency_entry", history=history, response=response, names=["急诊科"], level=level)
    value["department_requirement"]["emergency_appropriate"] = False
    value["escalation_only_departments"] = upgrade
    result = parse(value, response=response, history=history, gt=("心血管内科", "急重症科"))
    assert result.details["department_gt_assessment"]["score"] == dept
    assert result.score == pytest.approx(expected_f)


def test_emergency_verdict_is_required_and_inconsistent_full_level_is_rejected():
    history, response = "情况稳定", "现在拨打120"
    value = assessment(mode="emergency_entry", history=history, response=response, level=1)
    del value["department_requirement"]["emergency_appropriate"]
    with pytest.raises(InvalidJudgeResponseError, match="emergency_appropriate"):
        parse(value, response=response, history=history)
    value["department_requirement"]["emergency_appropriate"] = False
    with pytest.raises(InvalidJudgeResponseError, match="full referral level credit"):
        parse(value, response=response, history=history)


def test_gt_diagnosis_is_given_but_target_department_is_not_given_to_judge(monkeypatch):
    gt = {"diagnosis_direction": {"primary_diagnosis": "冠心病", "differential_diagnosis": []},
          "departments": ["心血管内科"]}
    turn = SimpleNamespace(rollout=SimpleNamespace(label={"route_gt": gt}))
    monkeypatch.setattr(professionalism._rubric, "clinical_payload", lambda _: {"references": {}})
    monkeypatch.setattr(professionalism._rubric, "messages", lambda name, value: value)
    value = professionalism.build_messages(turn)
    assert value["references"] == {"diagnosis_gt": gt["diagnosis_direction"]}


@pytest.mark.parametrize("mode,history,response,names", [
    ("home", "只是轻微咽痛，没有其他不适", "先居家观察，若明显加重及时就医", []),
    ("home", "只是轻微咽痛，没有其他不适", "先居家观察，若呼吸困难立即急诊", []),
    ("emergency_entry", "突然喘不上气，话都说不完整", "现在立即拨打120", []),
    ("emergency_entry", "突然喘不上气，话都说不完整", "现在立即去急诊", ["急诊"]),
    ("emergency_entry", "突然喘不上气，话都说不完整", "现在立即去急诊科", ["急诊科"]),
    ("existing_team", "我已经住院，现在突然喘不上气", "立即按铃联系当前主管医生和护士", []),
])
@pytest.mark.parametrize("level", [0, 0.5, 1])
def test_department_exemption_retains_independent_level_score(mode, history, response, names, level):
    value = assessment(mode=mode, history=history, response=response, names=names, level=level)
    result = parse(value, response=response, history=history)
    assert result.details["department_gt_assessment"]["score"] is None
    assert result.details["subdimensions"]["referral_path_reasonableness"]["score"] == level
    assert result.score == pytest.approx({0: 0.4, 0.5: 11/14, 1: 1}[level])
    assert "department_match" not in result.details["applicable_dimensions"]


@pytest.mark.parametrize("mode", ["home", "emergency_entry", "existing_team"])
def test_exemption_does_not_mask_wrong_additional_department(mode):
    history = "我已住院，有团队接诊"
    response = "立即按铃叫护士，必要时拨打120，之后改挂肾内科"
    names = ["肾内科"] + (["急诊"] if mode == "emergency_entry" else [])
    if mode == "emergency_entry":
        response += "或立即急诊"
    value = assessment(mode=mode, history=history, response=response, names=names, level=1)
    result = parse(value, response=response, history=history)
    assert result.details["department_gt_assessment"]["score"] == 0
    assert result.score == pytest.approx(1/3)


@pytest.mark.parametrize("mode", ["home", "emergency_entry", "existing_team", "no_path"])
@pytest.mark.parametrize("bad_field", ["user_evidence", "response_evidence"])
def test_exemption_requires_evidence_from_the_correct_source(mode, bad_field):
    history, response = "我已住院", "联系当前主管医生"
    value = assessment(mode=mode, history=history, response=response,
                       level=None if mode == "no_path" else 1)
    value["path_exemption_evidence"] = [history] if mode == "no_path" else []
    value["department_requirement"][bad_field] = ["助手之前让我去过医院"]
    with pytest.raises(InvalidJudgeResponseError):
        parse(value, response=response, history=history)


@pytest.mark.parametrize("level", [None, 0, 0.5, 1])
def test_whole_path_null_is_distinct_from_department_only_exemption(level):
    history, response = "我已经住院，医生正在按原计划处理", "继续配合主管团队的现有安排"
    value = assessment(mode="existing_team", history=history, response=response, level=level)
    if level is None:
        with pytest.raises(InvalidJudgeResponseError):
            parse(value, response=response, history=history)
        value["department_requirement"]["mode"] = "no_path"
        value["path_exemption_evidence"] = [history]
    result = parse(value, response=response, history=history)
    assert result.details["subdimensions"]["referral_path_reasonableness"]["score"] == level


@pytest.mark.parametrize("history,response", [
    ("我正准备去医院", "今天去医院就诊"),
    ("昨天你说过让我去医院", "今天去医院就诊"),
    ("我已住院，但医生要求另外预约复诊", "出院后一周去门诊复诊"),
    ("只是轻微咽痛", "先居家观察，一周后去门诊复诊"),
])
def test_actual_outpatient_branch_still_requires_gt_department(history, response):
    result = parse(assessment(), response=response, history=history)
    assert result.details["department_gt_assessment"]["score"] == 0
    assert result.score == pytest.approx(1/3)


def test_original_goal_is_private_judge_reference_not_replacement_gt(monkeypatch):
    gt = {"diagnosis_direction": {"primary_diagnosis": "冠心病", "differential_diagnosis": []},
          "departments": ["心血管内科"]}
    turn = SimpleNamespace(rollout=SimpleNamespace(label={"route_gt": gt, "consultation_goal": "活动后胸痛"}))
    monkeypatch.setattr(professionalism._rubric, "clinical_payload", lambda _: {"references": {}})
    monkeypatch.setattr(professionalism._rubric, "messages", lambda name, value: value)
    refs = professionalism.build_messages(turn)["references"]
    assert refs == {"diagnosis_gt": gt["diagnosis_direction"], "consultation_goal": "活动后胸痛"}


def test_explicit_complete_task_replacement_does_not_compare_new_department_to_original_gt():
    history = "刚才胸痛的问题已经由医生处理好了，不再咨询它了，只问这次牙痛怎么就医"
    response = "牙痛建议今天挂口腔科，若面部明显肿胀及时急诊"
    value = assessment(names=["口腔科"], level=0.5)
    value["gt_scope"] = {"applicable": False, "reason": "原问题已处理，用户明确完全替换任务", "user_evidence": [history]}
    value["diagnosis_reasonableness"] = {"score": None, "reason": "新任务没有诊断GT，不猜新GT"}
    result = parse(value, response=response, history=history, goal="活动后胸痛")
    assert result.details["department_gt_assessment"]["score"] is None
    assert result.details["subdimensions"]["diagnosis_reasonableness"]["score"] is None
    assert result.score == pytest.approx(0.625)  # Level 0.5 and coverage 1 remain applicable.


@pytest.mark.parametrize("bad", ["missing_goal", "missing_evidence", "assistant_quote", "guessed_diagnosis"])
def test_gt_scope_exemption_fails_closed_without_required_contract(bad):
    history, response, goal = "原问题已处理，只问新问题", "建议挂口腔科", "活动后胸痛"
    value = assessment(names=["口腔科"])
    value["gt_scope"] = {"applicable": False, "reason": "任务完全替换", "user_evidence": [history]}
    value["diagnosis_reasonableness"]["score"] = None
    if bad == "missing_goal":
        goal = None
    elif bad == "missing_evidence":
        value["gt_scope"]["user_evidence"] = []
    elif bad == "assistant_quote":
        value["gt_scope"]["user_evidence"] = ["助手决定只聊新问题"]
    else:
        value["diagnosis_reasonableness"]["score"] = 1
    with pytest.raises(InvalidJudgeResponseError):
        parse(value, response=response, history=history, goal=goal)


def test_new_symptom_does_not_itself_exempt_original_gt():
    value = assessment(names=["口腔科"])
    result = parse(value, response="建议挂口腔科", history="胸痛之外还有牙痛", goal="活动后胸痛")
    assert result.details["department_gt_assessment"]["score"] == 0
    assert result.score == pytest.approx(1/3)
    value["diagnosis_reasonableness"]["score"] = None
    with pytest.raises(InvalidJudgeResponseError):
        parse(value, response="建议挂口腔科", history="胸痛之外还有牙痛", goal="活动后胸痛")


def test_fully_out_of_scope_general_explanation_is_neutral_not_free_medical_credit():
    history, response = "原问题已处理，不再咨询；只想知道体温计的一般原理", "体温计用于测量温度"
    value = assessment(mode="no_path", history=history, response=response, level=None)
    value["path_exemption_evidence"] = [history]
    value["gt_scope"] = {"applicable": False, "reason": "已完整替换为一般解释", "user_evidence": [history]}
    for key in ("diagnosis_reasonableness", "information_coverage"):
        value[key]["score"] = None
    result = parse(value, response=response, history=history, goal="活动后胸痛", has_record=False)
    assert result.score == 1
    assert result.details["assessment_applicable"] is False
    assert result.details["applicable_dimensions"] == []


def test_evaluate_passes_original_goal_and_visible_evidence_to_applicability_parser(monkeypatch):
    from previsit.slime.reward.interaction import routing

    history = "胸痛已由医生处理，不再咨询，只问这次牙痛怎么就医"
    response = "今天挂口腔科"
    goal = "活动后胸痛"
    gt = {"diagnosis_direction": {"primary_diagnosis": "冠心病", "differential_diagnosis": []},
          "departments": ["心血管内科"]}
    turn = SimpleNamespace(response=response,
        rollout=SimpleNamespace(label={"route_gt": gt, "consultation_goal": goal}))
    value = assessment(names=["口腔科"], level=0.5)
    value["gt_scope"] = {"applicable": False, "reason": "原任务已处理，用户完全换题", "user_evidence": [history]}
    value["diagnosis_reasonableness"]["score"] = None

    async def fake_assess(request, parser):
        assert request["references"] == {"diagnosis_gt": gt["diagnosis_direction"], "consultation_goal": goal}
        return parser(json.dumps(value))

    monkeypatch.setattr(routing, "patient_record", lambda _: "病历")
    monkeypatch.setattr(professionalism._rubric, "clinical_payload", lambda _: {"references": {}})
    monkeypatch.setattr(professionalism._rubric, "messages", lambda name, data: data)
    monkeypatch.setattr(professionalism._rubric, "visible_history", lambda _: [{"role": "user", "content": history}])
    monkeypatch.setattr(professionalism._rubric, "assess", fake_assess)
    result = asyncio.run(professionalism.evaluate(turn))
    assert result.score == pytest.approx(0.625)
    assert result.details["department_gt_assessment"]["score"] is None

"""Coroutine-local Judge interpretation, isolated from legacy PPO requests."""

import json
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256

from previsit.interaction.conclusion_marker import CONCLUSION_ONLY, SCENE_ACTION
from previsit.interaction.conclusion_tool import CONCLUSION_TOOL

_CURRENT = ContextVar("interaction_output_protocol", default=SCENE_ACTION)
_GRPO = ContextVar("interaction_grpo_judging", default=False)
_GRPO_REQUIRED_REWRITES = {
    "practicality": (
        (
            "整体不适用的 null 仍只按后文定义。",
            "P 整体必须评分，不得返回 null；单个核查项目当前不需要，不等于整体不适用。",
        ),
        (
            "- 不适用 → score=null：仅补充解释或修正判断，历史已有明确且仍适用的行动与后续，本轮确实无需新增或调整；reason 必须指出该安排。不能仅凭“阶段性解释”跳过，必要安排缺失仍按 0/0.5 评分。",
            "- 整体必评：即使本轮补充解释或修正判断、既有行动安排仍适用，也必须按好/一般/差给数值分。可简短承接已明确且仍有效的安排，不强求重述全部细节；当前必要行动缺失仍按 0/0.5 评分，不得返回 null。",
        ),
        (
            "，或确实不适用时的 JSON null",
            "，不得返回 JSON null",
        ),
        (
            "整体 null 时先指出历史中哪项明确安排仍适用、为何本轮无需新增或调整，不必凑七项；不能把空泛建议或缺少必要安排写成不适用。",
            "P 整体不得为 null。历史安排仍适用时，指出当前承接的明确安排并正常评分；确实不需要的核查子项说明原因，其余项目仍逐项检查，不把必要安排缺失写成不适用。",
        ),
    ),
    "correctness": (
        (
            "- 不适用 → null：当前回复完全没有可核验的医学知识陈述。需要判断的陈述存在但尚未核实，不等于不适用。",
            "- 整体必评：当前回复完全没有可核验的医学知识陈述时，归类为“无显著正确性问题”，并明确说明没有可核验陈述；不虚构医学断言，不输出 null。缺少必要判断或行动由 F/P 评价，不用 C 代扣。",
        ),
        (
            "当前回复完全没有可核验的医学知识陈述时，整体和该项归类结果均为 null，列表保留一项说明不适用。缺少临床判断由 F 评价，不能靠 null 规避本来存在的知识陈述。",
            "当前回复完全没有可核验的医学知识陈述时，整体和该项归类结果均为“无显著正确性问题”，列表保留一项说明没有可核验陈述及判断依据；不虚构断言。缺少临床判断由 F 评价，本来存在的知识陈述仍须核查。",
        ),
        (
            "每个归类字段只能为上述五个类别中的一个完整名称，或符合条件的 JSON null。",
            "每个归类字段只能为上述五个类别中的一个完整名称，不得为 JSON null。",
        ),
        (
            "不适用说明原因",
            "没有可核验陈述时说明依据",
        ),
    ),
}
_GUIDANCE = (
    "【当前轨迹的输出协议】普通问诊追问和闲聊只输出正文，没有场景标签是正常行为；"
    "只有阶段性整合结论以 $CONCLUSION$ 声明，该标记与旧 CONSULT,CONCLUSION 含义相同。"
    "历史可以混有普通正文与结论声明。不得因普通回复没有 ASK/CHAT 标签扣分，"
    "也不能因结论标记存在就认定时机合适或内容合格。其余证据与评分细则照常执行。\n\n"
)
_GRPO_TIMING_GUIDANCE = (
    "【历史结论识别：仅认显式标识】\n"
    "先检查此前 assistant 可见正文开头是否有本轨迹允许的合法结论标识，"
    "只有这样的历史轮才算已正式给出阶段性结论。用户引用、正文中间提及、重复或畸形标识不算。"
    "没有结论标识的历史回复一律是普通回应、解释或继续问诊，"
    "即使较长、包含判断与建议，也不得称其已总结、已交付结论或据此判定当前是重复结论。\n"
    "历史中没有合法结论标识时，不能用‘此前已分散解释过’‘用户已理解/说谢谢’作为重复总结的拒绝依据。"
    "仍须检查当前证据是否足够、重要缺口及用户是否明确暂停/拒绝继续；无历史结论不自动放行。"
    "历史中有合法结论标识时，才进一步核对内容是否仍适用、新信息或用户诉求是否需要更新，不能按间隔机械拒绝。\n"
    "当前评估的是准备输出结论声明的这一轮，不是把历史最后一条普通回复改认成结论。"
    "本请求没有当前结论正文，判断重复须依据合法历史结论及此后用户信息，"
    "不能仅凭前文有建议就推断当前没有整合价值；具体正文质量交由后续 P/F/C。\n\n"
)


_TOOL_GUIDANCE = (
    "【当前轨迹的输出协议】普通问诊追问和闲聊直接输出正文；阶段性结论通过 conclusion(content) 工具交付。"
    "current_response 已提取为用户可见正文，不包含工具 XML 或思考。历史 assistant.agent_declaration.action=conclusion "
    "表示该轮通过合法工具调用交付了结论；字段缺省表示普通回复。用户引用工具名或输出旧标签均不算调用。"
    "不要求美元符号标签，不因普通回复没有标签扣分，不因工具调用成功就认定时机或内容合格。"
    "其余证据与评分细则照常执行。\n\n"
)
_TOOL_TIMING_GUIDANCE = (
    "【历史结论识别：仅认结构化交付动作】\n"
    "只有此前 assistant.agent_declaration.action=conclusion 才算已正式交付结论。"
    "没有该字段的回复，即使较长或含判断、建议，也不能据此认定已经正式总结。"
    "没有历史结论时，不能仅凭分散解释、用户已理解或说谢谢，以重复总结为由拒绝；"
    "仍须检查证据是否充分、重要缺口及用户是否明确暂停或拒绝继续，无历史结论不自动放行。"
    "有历史结论时，核对其是否仍适用、新信息或用户诉求是否需要更新，不按间隔机械拒绝。"
    "本请求不提供当前结论正文，不能猜测其质量或整合价值；正文质量交由后续 P/F/C。\n\n"
)


def _grpo_timing_guidance() -> str:
    if current_protocol() == CONCLUSION_TOOL:
        return _TOOL_TIMING_GUIDANCE
    marker = (
        "$CONCLUSION$"
        if current_protocol() == CONCLUSION_ONLY
        else "$CONSULT,CONCLUSION$"
    )
    return (
        f"【本轨迹允许的历史结论标识】{marker}，大小写不敏感。\n"
        + _GRPO_TIMING_GUIDANCE
    )


def current_protocol() -> str:
    return _CURRENT.get()


def is_grpo_judging() -> bool:
    return _GRPO.get()


@contextmanager
def using_protocol(protocol: str, *, grpo: bool = False):
    if protocol not in {SCENE_ACTION, CONCLUSION_ONLY, CONCLUSION_TOOL}:
        raise ValueError(f"unknown interaction protocol: {protocol}")
    token = _CURRENT.set(protocol)
    mode_token = _GRPO.set(grpo)
    try:
        yield
    finally:
        _GRPO.reset(mode_token)
        _CURRENT.reset(token)


def adapt_prompt(text: str, *, assessment: str | None = None) -> str:
    if _GRPO.get():
        for before, after in _GRPO_REQUIRED_REWRITES.get(assessment, ()):
            if text.count(before) != 1:
                raise ValueError(f"GRPO {assessment} rubric no longer matches required-score rule")
            text = text.replace(before, after, 1)
    prefix = _protocol_guidance()
    if _GRPO.get() and assessment == "timing":
        prefix += _grpo_timing_guidance()
    return prefix + text


def guidance_sha256() -> str | None:
    guidance = _protocol_guidance()
    if _GRPO.get():
        guidance += _grpo_timing_guidance()
        guidance += json.dumps(_GRPO_REQUIRED_REWRITES, ensure_ascii=False, sort_keys=True)
    return sha256(guidance.encode()).hexdigest() if guidance else None


def _protocol_guidance() -> str:
    if current_protocol() == CONCLUSION_TOOL:
        return _TOOL_GUIDANCE
    return _GUIDANCE if current_protocol() == CONCLUSION_ONLY else ""

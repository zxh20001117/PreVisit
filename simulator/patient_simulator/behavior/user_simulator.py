"""Shared LLM generation for opening and continuation patient messages."""

from patient_simulator.text import normalize_reply

from .compat import call_llm_with_retry
from .decision import ACTION_PRIORITY_RULES, sampled_behavior_instruction
from .loop_control import loop_break_instruction
from .realism import realism_instruction
from .interaction import interaction_instruction
from .agenda import agenda_instruction


class PatientReplyError(ValueError):
    """A model response has no usable patient text."""


def behavior_instruction(config, flags, *, opening=False):
    context_flags = {**flags, "action": flags["sampled_action"], "response_in_consult_mode": flags.get(
        "response_in_consult_mode", flags["consult_started"],
    )}
    if not opening and config.behavior.response_mode == "answer_only":
        action = context_flags["action"]
        if action == "answer":
            return (
                "【本轮动作】回答。只回答当前明确询问、确认或要求描述的内容，多项逐项作答。"
                "患者知道就据实说，不知道、记不清或没有检查过就如实说明。"
                "不主动补充未问的病情，不主动提问。"
            )
        return (
            "【本轮动作】简短回应。对方当前没有索取信息，按患者的自然口吻简短回应当前发言。"
            "不主动提供任何新病情或其他事实，不提问，不另起话题。"
        )
    instruction = sampled_behavior_instruction(config, context_flags, opening=opening)
    if context_flags.get("loop_break_reason") and context_flags["action"] == "ask":
        instruction += "\n" + loop_break_instruction(config, context_flags)
    return instruction


async def generate_turn_response(client, patient_context, config, flags, *, opening=False, profile=None):
    """Generate speech from the selected action and visible patient context."""
    messages = [dict(message) for message in patient_context]
    reference = flags.get("style_reference")
    include_speech = reference is None or reference["enabled"]
    instruction = behavior_instruction(config, flags, opening=opening)
    answer_only = not opening and config.behavior.response_mode == "answer_only"
    priority_rules = ACTION_PRIORITY_RULES
    if answer_only:
        priority_rules = priority_rules.replace("已经采样确定", "已经确定").replace(
            "仅当本轮动作允许回答时才补全或提供当前追问所需的信息。",
            "仅当本轮动作允许回答时才提供已知且当前追问所需的信息；未知信息如实说明。",
        )
    # Every route receives the effective action in the system message too.
    messages[0]["content"] += ("\n\n" + priority_rules
        + "\n手机 AI 健康助手的交互身份、病历事实边界、患者认知和禁止旁白的约束始终有效，行为指令不允许编造经历或改成线下交流。"
        + "\n【本轮行为指令】\n" + instruction)
    messages[1]["content"] += interaction_instruction(flags, profile, answer_only=answer_only)
    if not answer_only:
        messages[1]["content"] += agenda_instruction(flags)
    # Repeat the sampled action after long backgrounds so the role stays on task.
    speech = ("按原始 ASR 转写输出，保留这个人当场组织语言时的断续、错序、改口和可能的音近错字，不自动补全成规范句子。"
              if include_speech else "本轮不模仿原会话的语气和语病，按当前情境自然表达，不故意造错。")
    messages[1]["content"] += "\n\n【本次生成任务】\n" + instruction + f"""

【这条回复的表达】
严格执行上面的本轮有效行为，直接表达要说的意思。画像中的口头词和示例句不需要出现在本轮；不要把历史回复的开头、句尾继续接龙。
如果最近自己的回复反复以同样的称呼、感叹、笑声、迟疑或认同起头，本轮省去这个起手式，也不要仅换个近义词保留相同套话。已经确认过的建议不必又复述一遍、表示放心、道谢或告别。
{speech}简单回应允许很短；不为了避重添加新事实或改变本轮动作。
"""
    if not answer_only:
        messages[1]["content"] += (
            "若同一事项已说清而本轮仍在接话，可以按采样动作补充原任务中确实关心的部分，"
            "或接续画像中尚未聊过的生活话头；"
        )
    messages[1]["content"] += "不要反复宣布已经离开、挂断或等下次再说。只输出用户发言。"
    messages[1]["content"] += realism_instruction(flags.get("turn_realism"), include_speech=include_speech,
                                                  action=flags["sampled_action"])
    messages[1]["content"] += "\n【最终执行本轮动作】\n" + instruction
    original, _ = await call_llm_with_retry(client, messages, config.generation.model, thinking=True)
    spoken = normalize_reply(original)
    if not spoken:
        raise PatientReplyError("Patient response is empty after text cleanup")
    return original, spoken

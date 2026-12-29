"""Prompt intervention for repeated closing exchanges; never resample actions."""

import re
from difflib import SequenceMatcher

_FAREWELL = re.compile(
    r"(?:^|[，,。.!！?？；;\s])(?:[嗯啊哦好行那]{0,3}[，,\s]*)?"
    r"(?:拜拜|再见|回头见|下次再[聊说]|(?:那)?(?:我)?先(?:挂了|走了?|忙了?|去忙了?|歇了|去(?:吃饭|休息|睡觉)了?)|"
    r"(?:那)?(?:就)?(?:先)?这样(?:吧|了)?)"
    r"(?:[。!！?？，,\s]|$)"
)
_DEFERRED_FOLLOWUP = re.compile(
    r"(?:回头|等|看|选|挑|买|做|查)[^。！？!?]{0,24}"
    r"(?:发(?:给)?你|找你|跟你说|告诉你|联系你)"
)
_SHORT_ACK = re.compile(r"[嗯哦噢好行的了啊呀那就谢谢您你知道明白收到记住，,。.!！?？\s]{1,18}")
_QUOTED = re.compile(r"[“‘\"][^“”‘’\"\n]*[”’\"]")


def _is_closing(text):
    text = re.sub(r"^\$(?:CHAT|CONSULT,[^$]+)\$\s*", "", text)
    text = _QUOTED.sub("", text)
    return bool(_FAREWELL.search(text) or _DEFERRED_FOLLOWUP.search(text))


def closing_loop_reason(history):
    """Require repeated user closings, or repeated mutual farewell/ack exchanges."""
    users = [turn["content"].strip() for turn in history if turn["role"] == "user"][-3:]
    assistants = [turn["content"].strip() for turn in history if turn["role"] == "assistant"][-2:]
    if len(users) < 2:
        return None
    # Once the user has introduced new content, old farewells no longer force
    # another topic switch on the following turn.
    still_closing = _is_closing(users[-1]) or _SHORT_ACK.fullmatch(users[-1])
    if still_closing and sum(_is_closing(text) for text in users) >= 2:
        return "repeated_closing_or_deferred_followup"
    if (len(assistants) == 2 and all(_is_closing(text) for text in assistants)
            and all(_SHORT_ACK.fullmatch(text) for text in users[-2:])):
        return "repeated_farewell_acknowledgments"
    return None


def repetition_signal(history):
    """Conservative lexical hints from input history, not a semantic verdict."""
    users = [m["content"].strip() for m in history if m["role"] == "user"][-3:]
    if len(users) < 3:
        return None
    if all(_SHORT_ACK.fullmatch(text) for text in users):
        return "repeated_acknowledgments"
    normalized = [re.sub(r"[^\w]", "", text) for text in users]
    if min(map(len, normalized)) < 12:
        return None
    # Different numbers/negation may carry essential new information.
    if len({tuple(re.findall(r"\d+(?:\.\d+)?|不|没|无|有", text)) for text in normalized}) > 1:
        return None
    if all(SequenceMatcher(None, normalized[i], normalized[i + 1]).ratio() >= .78 for i in (0, 1)):
        return "lexically_repeated_content"
    return None


def loop_break_instruction(config, flags):
    """Help an already sampled ask move beyond repetitive closings."""
    in_consult = flags["response_in_consult_mode"]
    topics = [topic.topic for topic in config.behavior.profile_topics
              if topic.weight > 0 and (in_consult or not topic.requires_consultation)]
    candidates = "、".join(topics) or "画像里尚未展开的日常任务或原任务的新角度"
    boundary = (
        "可以围绕匹配病例尚未讨论的关切，或画像中的生活任务换题，保持已有事实一致。"
        if in_consult else
        "当前不在问诊，只能接续原生活任务、日常闲聊或一般知识；不新增本人或关心者的病情，不启动新的个人问诊。"
    )
    return (
        "【重复收尾循环解除】\n"
        "最近已经反复告别、确认收尾或约定以后反馈，但本次通话仍在继续。"
        "本轮必须由用户主动发起一个尚未聊过或尚未展开的新话题，可以直接提出新问题。"
        "不要再回应告别，不再复述原结论，也不要再次约定等办完再联系。"
        "本轮已经采样为ask，循环解除只帮助选择新问题，不覆盖或重新抽取动作。\n"
        f"从以下画像话题中结合历史自行选一个尚未解决的方向：{candidates}。"
        "不复问已有答案，沿用用户原有说话方式，避免每次都用同一句换题口头禅。"
        + boundary
        + "只输出用户发言。"
    )

"""Personal task memory and question content, subordinate to the sampled action."""

from copy import deepcopy
import json
import random


VERSION = "personal-agenda-v1"
QUESTION_ACTIONS = {"ask", "answer_and_ask", "refuse_and_ask", "non_answer"}


def attach_agenda(config, seed, turn_index, flags, history=(), previous_flags=None):
    previous = (previous_flags or {}).get("agenda", {})
    items = deepcopy(previous.get("items", []))
    if not items:
        items = [{"topic": t.topic, "kind": t.kind, "weight": t.weight,
                  "requires_consultation": t.requires_consultation, "status": "unseen"}
                 for t in config.behavior.profile_topics if t.weight > 0]
    interaction = flags.get("interaction", {})
    active = previous.get("active_topic") or interaction.get("active_topic") or None
    if active and interaction.get("source") == "visible_history":
        for item in items:
            if item["topic"] == active:
                # These labels describe existing history; a model answer alone
                # does not establish that the user's concern was resolved.
                item["status"] = interaction.get("topic_status", "ongoing")
    focus = flags.get("question_detail") if flags["sampled_action"] in QUESTION_ACTIONS else None
    relation = flags.get("non_answer_question", {}).get("relation")
    eligible = [item for item in items if flags["response_in_consult_mode"] or not item["requires_consultation"]]
    if relation == "unrelated":
        users = [m["content"] for m in history if m["role"] == "user"]
        candidates = [item for item in eligible if not item["requires_consultation"] and item["kind"] != "general_medical"
                      and item["topic"] != active and item["status"] == "unseen"
                      and not any(item["topic"] in text for text in users)]
        if candidates:
            rng = random.Random(f"{VERSION}:unrelated:{seed}:{turn_index}")
            selected = rng.choices(candidates, weights=[item["weight"] for item in candidates], k=1)[0]
            focus = selected["topic"]
            flags.update(question_detail=focus, question_topic=selected["kind"])
        else:
            focus = None  # Keep the sampled unrelated branch; do not fall back to the old topic.
    elif relation == "related":
        focus = active or interaction.get("active_topic") or None
    if focus:
        if active and active != focus:
            for item in items:
                if item["topic"] == active and item["status"] != "resolved":
                    item["status"] = "parked"
        active = focus
        for item in items:
            if item["topic"] == focus:
                item["status"] = "ongoing"
    elif relation == "unrelated":
        for item in items:
            if item["topic"] == active and item["status"] != "resolved":
                item["status"] = "parked"
        active = None  # A free-form new task must not inherit the old task's identity.
    flags["agenda"] = {"version": VERSION, "basis": "profile_tasks_and_pre_generation_history",
                       "active_topic": active, "question_focus": focus,
                       "items": items, "pending_concerns": list(interaction.get("pending_concerns", []))}


def agenda_instruction(flags):
    agenda = flags.get("agenda")
    if not agenda:
        return ""
    text = ("\n【自己想办的事与未完事项】\n"
            "这些是人物原有任务和生成前的进展资料，不是必须逐项完成的剧本；"
            "有过回答不等于自己理解、满意或准备执行。未解决的事可以搁置、回头接续，"
            "不必每个话题先总结、确认满意、感谢，再整齐切到下一题。"
            "在意什么就按自身理解表达什么，不能把普通用户突然写成专业知识问答的出题人。")
    text += "\n" + json.dumps({"当前事项": agenda["active_topic"],
                               "本轮问题内容候选": agenda["question_focus"],
                               "自己已表达的未解决关切": agenda["pending_concerns"],
                               "暂存或尚未确认解决的事项": [
                                   {"事项": item["topic"], "进展": item["status"]}
                                   for item in agenda["items"] if item["status"] in {"parked", "answered"}
                                   and (flags["response_in_consult_mode"] or not item["requires_consultation"])]}, ensure_ascii=False)
    action = flags["sampled_action"]
    if action not in QUESTION_ACTIONS:
        return text + "\n本轮不允许提出新问题；事项清单不能授权换题或追加提问，只帮助当前动作说得具体。"
    relation = flags.get("non_answer_question", {}).get("relation")
    if relation == "unrelated":
        text += ("\n本轮已抽中无关问题：从人物自己的另一件事直接问起，"
                 "不回答原问题、不复述旧建议、不征求换题许可。候选若实际已经聊过，改问尚未聊过的日常事项，"
                 "不能以相关追问替代。没有候选时结合人物背景提出一个新日常问题，不虚构已发生的经历或病情。")
    elif relation == "related":
        text += ("\n本轮已抽中相关新问题：围绕自己尚在意的实际条件或后果换一个角度，"
                 "不要复问已经解释清楚的同一句话，也不能透露当前被跳过追问的答案。")
    else:
        text += ("\n沿用本轮已经采样的具体主题与权重结果，选择这个事项里尚未说清的具体需要。"
                 "有历史关切时优先接续；不能把每个提问都扩写成条件齐全的书面题目。")
    text += "\n回答、拒答与提问的先后顺序严格按本轮动作；只生成此刻说出口的内容。"
    return text

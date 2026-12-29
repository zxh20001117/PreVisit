"""History-aware speech and user initiative, independent of the behavior RNG.

These are explicit generation targets, not measurements from calibration.
No text is corrupted, padded, truncated or repaired by this module.
"""

import random
from .observed_rates import profile_rates, SPEECH_FORMS

PREVIOUS_VERSION = "spoken-initiative-v2"
VERSION = "spoken-initiative-v3"
LENGTHS = {"short": (3, 18), "medium": (20, 60), "long": (65, 140)}
DISFLUENCIES = {
    "word_order": "表达侧重这个人的口语词序和回头补词，保持说出口时的顺序，不整理成规范句序",
    "restart": "表达侧重这个人半句重起的习惯，保留当场改口的过程，不只留下整理后的正确句",
    "omission": "表达侧重这个人省略、断词或搭配不规整的习惯，不自动补齐成语法完整句",
    "sound_alike": "表达可保留非关键日常词的音近转写，须发音相近且上下文可辨，不随机替字",
}


def _sample_legacy(config, seed, turn_index, flags, history=(), previous_flags=None, *, opening=False):
    if not config.realism.enabled:
        return None
    previous = previous_flags or {}
    rng = random.Random(f"spoken-initiative-v1:{seed}:{turn_index}")
    recent = [len(m["content"]) for m in history if m["role"] == "user"][-2:]
    weights = [0.25, 0.45, 0.3]
    # React to actual delivered speech, without prearranging a dialogue script.
    if len(recent) == 2 and max(recent) < 25:
        weights = [0, 0.35, 0.65]
    elif len(recent) == 2 and min(recent) > 60:
        weights = [0.65, 0.35, 0]
    length = rng.choices(list(LENGTHS), weights=weights, k=1)[0]
    noise = rng.choice(list(DISFLUENCIES)) if rng.random() < config.realism.asr_error_probability else "clean"
    if length == "short" and noise == "restart":
        noise = "omission"
    # Do not turn an explicit refusal into silent topic evasion; they have
    # different consult-exit semantics. Do not override loop recovery either.
    shift = (not opening and not flags.get("loop_break_reason")
             and not previous.get("turn_realism", {}).get("topic_shift")
             and flags["sampled_action"] not in {"refuse", "refuse_and_ask"}
             and rng.random() < config.realism.topic_shift_probability)
    return {"version": "spoken-initiative-v1", "length": length,
            "minimum_characters": LENGTHS[length][0], "maximum_characters": LENGTHS[length][1],
            "length_basis": "history_aware_generation_target", "asr": noise, "topic_shift": shift}


def sample_realism(config, seed, turn_index, flags, history=(), previous_flags=None, *, opening=False,
                   profile=None, version=None):
    if not config.realism.enabled:
        return None
    if version == "spoken-initiative-v1":
        return _sample_legacy(config, seed, turn_index, flags, history, previous_flags, opening=opening)
    version = version or VERSION
    if version not in {PREVIOUS_VERSION, VERSION}:
        raise ValueError("Unsupported spoken realism version")
    rates = profile_rates(profile)
    topic_probability = config.realism.topic_shift_probability
    topic_source = "explicit_config_override"
    if topic_probability is None:
        topic_probability = rates["topic_probability"]
        topic_source = rates["topic_source"]
    asr_probability = config.realism.asr_error_probability
    asr_source = "explicit_config_override"
    counts = rates["speech_counts"]
    if asr_probability is None:
        asr_source = rates["speech_source"]
        asr_probability = (1 - counts.get("clean", 0) / sum(counts.values())) if counts else None
    # Separate streams: changing one dimension must not change the others.
    # Keep independent random streams for length, topic and speech.
    length_rng = random.Random(f"{PREVIOUS_VERSION}:length:{seed}:{turn_index}")
    topic_rng = random.Random(f"{PREVIOUS_VERSION}:topic-coin:{seed}:{turn_index}")
    speech_rng = random.Random(f"{PREVIOUS_VERSION}:speech:{seed}:{turn_index}")
    recent = [len(m["content"]) for m in history if m["role"] == "user"][-2:]
    weights = [0.25, 0.45, 0.3]
    if len(recent) == 2 and max(recent) < 25:
        weights = [0, 0.35, 0.65]
    elif len(recent) == 2 and min(recent) > 60:
        weights = [0.65, 0.35, 0]
    length = length_rng.choices(list(LENGTHS), weights=weights, k=1)[0]
    noise = "clean"
    if speech_rng.random() < (asr_probability or 0):
        forms = list(SPEECH_FORMS[1:])
        noise_weights = [counts.get(form, 0) for form in forms] if counts else [1] * len(forms)
        if not sum(noise_weights):
            noise_weights = [1] * len(forms)  # only possible for an explicit probability override
        noise = speech_rng.choices(forms, weights=noise_weights, k=1)[0]
    shift = (not opening and not flags.get("loop_break_reason")
             and flags["sampled_action"] in {"ask", "answer_and_ask", "refuse_and_ask"}
             and topic_rng.random() < (topic_probability or 0))
    result = {"version": version, "length": length,
            "minimum_characters": LENGTHS[length][0], "maximum_characters": LENGTHS[length][1],
            "length_basis": "history_aware_generation_target", "asr": noise, "topic_shift": shift,
            "topic_shift_probability": topic_probability, "topic_probability_source": topic_source,
            "asr_error_probability": asr_probability, "asr_probability_source": asr_source}
    return result


def attach_realism(config, seed, turn_index, flags, history=(), previous_flags=None, *, opening=False,
                   profile=None, version=None):
    contract = sample_realism(config, seed, turn_index, flags, history, previous_flags, opening=opening,
                             profile=profile, version=version)
    if contract is None:
        return
    flags["turn_realism"] = contract
    used = list((previous_flags or {}).get("topic_agenda_used", []))
    if contract["topic_shift"]:
        # Change only an already permitted question's topic, never the action.
        # non_answer has its own independent 70/30 question-relation policy.
        stream_version = PREVIOUS_VERSION if contract["version"] == VERSION else contract["version"]
        rng = random.Random(f"{stream_version}:topic:{seed}:{turn_index}")
        topics = [t for t in config.behavior.profile_topics
                  if t.weight > 0 and not t.requires_consultation and t.topic not in used
                  and t.topic != flags.get("question_detail")]
        if topics:
            topic = rng.choices(topics, weights=[t.weight for t in topics], k=1)[0]
            flags.update(question_detail=topic.topic, question_topic=topic.kind)
            used.append(topic.topic)
        else:
            flags.pop("question_detail", None)
            flags["question_topic"] = "general_non_medical"
    if not opening:
        flags["topic_agenda_used"] = used


def realism_instruction(contract, *, include_speech=True, action=None):
    if not contract:
        return ""
    length = contract["length"]
    detail = {
        "short": "这次是短反应，只说核心意思，不加认可和收尾。",
        "medium": "这次正常说几句，把当前诉求或反应说具体，不压成一个关键词。",
        "long": "这次多说一段：展开在意什么、为什么犹豫或要问清的条件，可以绕回来补充。不要只留一句短答，也不要用复述建议、感谢和承诺凑长度。",
    }[length]
    if action == "non_answer":
        detail = {
            "short": "直接抛出一个简短新问题，不补当前追问的答案。",
            "medium": "围绕已采样方向提出一个新问题，允许口语化停顿，不先回答原追问。",
            "long": "新问题确有需要时可展开自己关心的条件，但不能补出原追问的任何答案；问题已说清就少说，不能为了话量加背景、复述或承诺。",
        }[length]
    text = ("\n【本轮真实说话节奏】\n"
            f"本轮话量目标约{contract['minimum_characters']}–{contract['maximum_characters']}字。{detail}"
            "这是本轮生成目标，原会话的字数和信息点只作参考，不是本轮上限。"
            "长短随轮次变化，不要求每轮都短。内容必须符合当前动作与已知事实；确实没有可展开内容时可少说，不能捏造经历或病情来凑字数。")
    if contract["topic_shift"]:
        question_order = {
            "ask": "直接提出另一件具体想问或想办的事。",
            "answer_and_ask": "先按本轮动作回答当前追问，再提出另一件具体想问或想办的事。",
            "refuse_and_ask": "先按本轮动作明确拒答当前追问，再提出另一件具体想问或想办的事。",
        }.get(action, "本轮动作中的提问部分转向另一件具体想问或想办的事，是否回答或拒答只服从已抽动作。")
        text += ("\n【本轮用户主动另起话题】\n"
                 + question_order + "不能为换题改动作。"
                 "不额外认同、不复述建议、不承诺照办、不征求换题许可，也不必用固定的‘对了’开头。"
                 "候选话题可直接展开为独立诉求；没有合适候选时，可结合人物背景提出新的日常问题。"
                 "不要把新话题又改写为上一条建议的细节追问。新诉求不等于虚构已发生的生活经历；不得创造病情或照搬原会话疾病。")
    if not include_speech:
        return text
    if contract["asr"] == "clean":
        text += "\n本轮没有额外指定语病类型；若有口语参考，仍按参考要求学习其中已有的表达瑕疵。无参考时不必刻意造错，也不必加固定语气词。"
    else:
        text += ("\n【本轮口语/ASR表面】\n" + DISFLUENCIES[contract["asr"]]
                 + "。结合多条参考体会同一个人组织语言的方式，不按每轮错误数量完成任务，"
                 "不只是添加嗯、啊或省略号；其他部分仍应可理解，不把整句写成乱码。"
                 "关键肯否、人物关系、部位、药名、剂量、数值和单位必须保持原事实。"
                 "只输出当场留下的转写，不附规范版本、不加括号说明，不在最后把口误全部纠正。")
    return text

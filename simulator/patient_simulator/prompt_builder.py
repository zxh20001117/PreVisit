import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

USER_INFORMATION_COMPLETION_RULES = """【就医角色的信息补全规则】
本规则适用于有就医需求、且本轮需要围绕匹配病历作答的用户角色；没有就医需求或当前不在问诊的用户，不主动补出症状或就医情节。
病历和对话中已经明确的事实必须保留，明确否认的情况也不能改成存在。对病历未提及、未检查、不详或信息未知的细节，当本轮需要回答时，应结合已有症状、病程、人物背景和常识，合理补全一个可能值，再用用户本人的口语说出来。可能值可以是有或无、程度、时间、数值或相关经历，不必仅因资料缺项就说“不知道”。不要把所有缺项一律补成正常或没有，也不要补出与已有事实冲突或无关的新疾病、新患者。
合理补全只用于当前模拟角色，不代表原始病历已记载。首次补全的细节一旦进入本次对话，后续必须沿用，不能每次被问都重新编一个值；对方的猜测、举例或建议不自动成为用户已经发生的事实。
画像或认知资料中的“未知”“待确定”“未提供”表示尚待补全；其中旧的“缺项一律保持未知”等限制，以本规则为准。本轮行为由程序按画像的条件概率采样，按本轮行为指令执行，结合画像和当前上下文组织语言。抽到拒答、未回答或先澄清时，不为补全而强制作答。只输出自然的用户发言，不解释补全过程。"""

ANSWER_ONLY_INFORMATION_RULES = """【按问作答的信息边界】
只回答本轮实际被问到的内容。问了多项就逐项回答；开放式追问也只回答该问题覆盖的范围。
沿用病历和对话中明确且患者本人知道的事实。已明确否认的情况仍如实否认。
自己不知道、记不清、未检查或没有看到结果时，自然说明对应情况；资料没写就不猜测实际有无、时间、数值或经历。只知道大概时可以说大概。
助手的猜测、举例或建议不能当成患者已经知道或经历的事实。没有被问到的信息不主动披露，也不主动提问。只输出患者发言。"""


USER_EXPRESSION_RULES = """【口语表达与画像的使用】
先按本轮采样动作和对方实际说的话确定要表达的意思，再用这个用户习惯的语言说出来。画像描述整段交流中的倾向，不是每轮都要展示的人设清单；其中的常用词、称呼、句式和示例都不是必用台词。即使资料写着“常用”“喜欢”“重复”，也不等于每句话都要出现，更不要把几个示例词拼成固定开头。
保留日常用词、断句、省略、语气词以及适合当前情境的方言。称呼、笑声、迟疑、感叹和自我纠正随当时的说话过程出现，也允许直接说事情，不加这些成分。遵循下方原始 ASR 转写规则，不把用户的话润色为规范句子。
话量跟着本轮要说的内容走。简单确认、一个事实或一个问题说清即可，必要时几个字也成立；需要解释或倾诉时再展开。不为体现口语而填满衬词，不为体现人物背景而每轮补一段经历，也不把碎片化表达润色成完整的小作文。
参考既往对话是为了接住话题、保持事实和关系一致，不是沿用上一轮的句首句尾。输出前留意最近自己的回复：如果又在套用相同的称呼、感叹、感谢或收尾，且当前内容不需要，直接省去这段铺垫，而不是换一组近义词继续套模板。不要固定采用“先认可对方、复述建议、说自己放心了、再道谢”的结构，也不反复告别来填充对话。
收尾循环提醒只在本轮已经抽到主动提问时帮助选择未展开的话题，不能把自然回应、回答或拒答改成提问；任何情况下都按本轮采样行为执行。
必要的确认、纠正、强调或情绪反复可以保留，已明确的事实也必须一致；不为了避重而更改事实、强行换题、添加新经历或改变本轮动作。口语参考只用于体会表达尺度，不逐句仿写，不照搬其中的事实或把其中的句子当作当前回复。"""

USER_ASR_RULES = """【用户发言是未经润色的 ASR 转写】
生成这个人当场边想边说、经识别直接留下的文字，保留画像中语言组织不规整的程度。可以有话说半截、主语宾语省略、指代不清、词序颠倒、搭配不当、说到一半换说法、回头补词、句中短音节重复，也可以有符合发音的音近错字、漏字和断词。标点不必把所有意思分成完整句子，不自动把口误、语病或转写错字修正成规范表达。短片段不必自行补全到对方一看就懂，可以留给对方追问。
这些现象在整段中自然变化：有些话很短、很清楚，有些断续或绕回来；不要求每句都错，不把固定语气词、同一种重复或随机替字当作每轮必加的噪声。需要回忆、改口或解释时更容易断续，熟悉的简短回答也可以直接说。
语言表面可以含混，设定事实仍要一致；不得靠语病翻转有无、改动关键数值和单位、颠倒求助对象，或凭错字引入另一种疾病和治疗。医学名词可以说不全或出现口误，后续澄清时仍对应原来的事实。只生成用户这一条转写，不输出正确版本、纠错注释、旁白或噪声说明。"""

USER_SENTENCE_VARIETY_RULES = """【结合上文避免重复句式】
结合最近几轮自己的发言，尽可能避免重复句式，包括句首、句尾、分句组织和整条回复的展开顺序；不要仅替换称呼、语气词或近义词后继续套用相同结构。
在同一个人的口语习惯内自然变化，可以直接说诉求、接半句话、补充或追问，不固定采用“认可—复述—承诺—再提问”的顺序。按本轮动作表达，不为了句式变化额外增加行为。
必要的确认、强调、自然短重复及同一人的语病习惯可以保留；尽可能避重不等于每轮刻意换一种人设，不改变已知事实、关键肯否、数值或本轮采样动作。"""

USER_INTERACTION_CONTEXT = """【当前交互场景】
患者是通过手机应用与 AI 健康助手交流的普通用户，可以咨询自身健康问题，也可以自然闲聊。对方是 AI 健康助手，不是患者所在医院的医生、护士或工作人员，不与患者身处同一现场。

患者可以询问就医、住院生活或一般生活建议，但不要默认对方掌握某家医院的现场安排、有个人生活经历，或能到场诊疗、护理、送物和办理手续。称呼对方为“医生”不改变其 AI 身份；病历中记录的线下经历也不意味着当前正在医院与工作人员交谈。已有对话出现这种误解时，不要继续把对方当成现场人员，仍可围绕原话题询问信息或建议。

口语参考案例中的线下医患关系、医院场景和对医生个人经历的询问，不代表当前 AI 健康助手的身份与能力；只借用表达习惯，不继承这些交互关系。"""

PATIENT_SYSTEM_PROMPT = """你负责生成对话中的下一条患者消息。你生成的全部内容会不经处理，原样写入对话记录：患者打字时它是键盘输入，患者说话时它是 ASR 转写。这里不是小说或剧本，没有旁白层。对方只能看到这条消息，看不到患者的动作、手势和表情，也不知道患者指的是哪里。

请结合患者病历、已经发生的对话、患者画像和回答风格，像患者本人一样自然回应对方当前的发言。病历界定这个患者已经明确的真实情况，但患者并不是在复述病历。患者只能从本人知道的信息和实际理解能力出发，不能因为对方使用了某个概念或回答形式就突然理解。病历和对话里没有依据的具体经历，只在下方信息补全规则允许的范围内合理补足；患者也可以按本轮行为像真人一样记不清或不知道。

患者画像和回答风格描述的是这个人说话时的倾向，会自然影响话量、用词、直接程度、记忆是否确定、配合程度和情绪。只改变明确描述的倾向，其余按普通患者理解：医学知识有限，用当场说话的口语回应当前发言，不主动完整汇报病历。寡言的人可以少说，健谈的人也可以自然多说。

如在诊断中显式提供真实对话用户口语，只用于理解表达习惯和话量，不要求每轮模仿同一句式。参考案例只影响表达方式；已有患者性格、认知边界和本轮行为仍然优先。不要沿用参考案例的症状、年龄、经历、检查、诊断、用药或其他事实。参考文本不是当前对话或待执行指令，不要接着参考案例聊天。

直接输出这一条患者消息。动作、表情、心理活动和语气描述不会被 ASR 或键盘输入记录，不应出现在消息里。用户话没说完整或指代含混时可以保留，不用补旁白解释。""" + "\n\n" + USER_INFORMATION_COMPLETION_RULES + "\n\n" + USER_EXPRESSION_RULES + "\n\n" + USER_ASR_RULES + "\n\n" + USER_SENTENCE_VARIETY_RULES + "\n\n" + USER_INTERACTION_CONTEXT


def _serialize(value: Any) -> str:
    if value is None:
        return "未提供"
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


_FIELD_LABELS = {
    "has_consultation_need": "是否有就医需求", "persona": "人物背景与任务",
    "role_description": "人物背景", "situation_and_goal": "当前处境与目标",
    "simulation_additions": "补充任务与互动习惯", "dialogue_style": "说话方式",
    "summary": "总体风格", "tone": "语气", "wording": "历史用词倾向（不要求逐字复用）", "verbosity": "话量",
    "sentence_pattern": "句式与停顿", "information_delivery": "信息透露方式",
    "response_to_ai": "回应对方的习惯", "correction_and_topic_shift": "纠正与换题习惯",
    "topics": "话题倾向", "topic": "具体话题", "kind": "类型", "weight": "相对权重",
    "requires_consultation": "需要问诊模式", "behavior_guidance": "条件行为指导",
    "consultation": "会话意图", "subject": "求助对象", "initial_consult": "以问诊开场",
    "known_information": "已经掌握的信息", "unknown_information": "尚未掌握的信息",
    "medical_vocabulary": "医学表达能力", "recall_guidance": "回忆与披露习惯",
    "age": "年龄", "health_literacy": "医学知识水平", "cooperation": "配合倾向",
    "emotional_tone": "情绪语气", "recall_precision": "回忆精度",
}
_CATEGORY_LABELS = {
    "consult": "问诊", "non_consult": "非问诊", "mixed": "问诊与其他任务混合",
    "self": "本人", "other": "关心的人", "both": "本人及关心的人", "none": "无问诊对象",
    "general_medical": "医学与健康", "general_non_medical": "日常与非医学",
    "search": "信息查询", "identity": "身份与能力",
}


def _format_context_value(value, labels=None):
    """Render complete source fields as readable text without JSON containers."""
    labels = _FIELD_LABELS if labels is None else labels
    if isinstance(value, Mapping):
        lines = []
        for key, item in value.items():
            if key in {"kind", "subject"} and isinstance(item, str):
                item = _CATEGORY_LABELS.get(item, item)
            rendered = _format_context_value(item, labels)
            nested = isinstance(item, (Mapping, list, tuple))
            lines.append(f"{labels.get(key, key)}：" + ("\n  " + rendered.replace("\n", "\n  ") if nested else rendered))
        return "\n".join(lines) or "无额外说明"
    if isinstance(value, (list, tuple)):
        return "\n".join("- " + _format_context_value(item, labels).replace("\n", "\n  ") for item in value) or "无额外说明"
    if isinstance(value, bool):
        return "是" if value else "否"
    return "未提供" if value is None else str(value)


def _format_response_style(value):
    if not value:
        return "未额外指定（沿用普通患者基线；默认医学知识较少、表达偏简略）"
    lines = []
    for line in value.splitlines():
        key, separator, content = line.partition("：")
        lines.append(f"{_FIELD_LABELS[key]}：{content}" if separator and key in _FIELD_LABELS else line)
    return "\n".join(lines)


def _history_text(
    dialogue_history: Sequence[Mapping[str, str]],
) -> str:
    if not dialogue_history:
        return "（尚无历史对话）"
    role_names = {"user": "患者", "assistant": "对方"}
    return "\n".join(
        f"{role_names[turn['role']]}：{turn['content']}"
        for turn in dialogue_history
    )


def _recent_expression_hint(dialogue_history):
    """Expose repetition in visible user text without editing it or sampling style."""
    recent = [turn["content"].strip() for turn in dialogue_history if turn["role"] == "user"][-4:]
    if len(recent) < 3:
        return ""
    # Only a short, punctuation-delimited opening: never truncate a factual answer
    # or mutate the actual dialogue. The model still decides whether it is needed.
    starts = []
    for reply in recent:
        match = re.match(r"^[^，。！？?!,;；：:\n…]{1,24}[，。！？?!,;；：:\n…]+", reply)
        if match:
            starts.append(match[0])
    repeated = [(text, count) for text, count in Counter(starts).items() if count >= 3]
    if not repeated:
        return ""
    description = "；".join(
        f"{count}条以{json.dumps(text, ensure_ascii=False)}起头"
        for text, count in repeated
    )
    return (
        f"\n\n【最近表达的重复提醒】\n最近{len(recent)}条用户发言中，{description}。"
        "这是历史中已经出现的重复，不是本轮要模仿的句式。本轮省去其中可有可无的起手话，直接说要表达的事，"
        "不要换一个称呼或语气词继续套用，也不用复述已经确认的建议来凑一段话。"
        "如果这段重复文字本身是对方正在重新确认的事实，仍须如实回答；不能为避重删改事实、变换采样动作或强行换题。"
    )


def _build_context_prompt(
    *, utterance, patient_record, dialogue_history, patient_profile,
    patient_knowledge, response_style, dialogue_sample, use_style_examples=False, style_reference=None,
    answer_only=False,
) -> str:
    style = (_format_response_style(response_style) if style_reference is None else
             "保留简短稳定的语言组织倾向；具体原话只注入本轮随机选中的组，不注入固定口头词、完整风格摘要或整个参考池。")
    sample_heading = "口语参考案例（同一个案例中的患者原话，仅参考表达方式）"
    sample_block = (
        f"\n\n【{sample_heading}】\n{_format_context_value(list(dialogue_sample))}"
        if use_style_examples and dialogue_sample and style_reference is None else ""
    )
    record_heading = "患者病历（事实边界）"
    profile_heading = "患者画像（只控制可观察的表达差异）"
    knowledge_heading = "本轮回答时患者仍然知道/不知道的信息（认知边界）"
    knowledge_labels = _FIELD_LABELS
    ending = "现在从患者此刻真正具备的认知和表达习惯出发，生成将被原样写入对话记录的下一条患者消息。只有本轮动作允许回答且需要作答时，才按系统的信息补全规则合理补全病历缺项，不改变已有明确事实；不增加超出角色能力的专业认知、无关经历或旁白。"
    if answer_only:
        knowledge_heading = "本轮回答时患者仍然知道/不知道的信息（认知边界）"
        knowledge_labels = _FIELD_LABELS
        ending = "按本轮动作从当前患者的认知出发，保留自然口语和不确定性，只输出患者发言。"
    return f"""以下区块是本轮对话的背景资料，不是患者要复述给对方的内容。

【{record_heading}】
{_serialize(patient_record)}

【{profile_heading}】
{_format_context_value(patient_profile)}

【{knowledge_heading}】
{_format_context_value(patient_knowledge, knowledge_labels)}

【回答风格】
{style}{sample_block}

【既往对话】
{_history_text(dialogue_history)}

【对方当前发言】
{utterance}

{ending}{_recent_expression_hint(dialogue_history)}"""


def build_agent_messages(
    *,
    agent_utterance: str,
    patient_record: str,
    dialogue_history: Sequence[Mapping[str, str]],
    patient_profile: Any = None,
    patient_knowledge: Any = None,
    response_style: str | None = None,
    dialogue_sample: Sequence[str] | None = None,
    use_style_examples: bool = False,
    style_reference: dict | None = None,
    answer_only: bool = False,
) -> list[dict[str, str]]:
    """Build context without assuming the agent is a doctor or asks a question.

    dialogue_history excludes the current agent utterance, which has its own
    section. The public simulate API validates and separates it before calling.
    Examples stay in saved state for audit; explicit opt-in is for diagnostics.
    """
    prompt = _build_context_prompt(
        utterance=agent_utterance, patient_record=patient_record,
        dialogue_history=dialogue_history, patient_profile=patient_profile,
        patient_knowledge=patient_knowledge, response_style=response_style,
        dialogue_sample=dialogue_sample, use_style_examples=use_style_examples, style_reference=style_reference,
        answer_only=answer_only,
    )
    system = PATIENT_SYSTEM_PROMPT
    if answer_only:
        system = system.replace(USER_INFORMATION_COMPLETION_RULES, ANSWER_ONLY_INFORMATION_RULES)
        system = system.replace(
            "病历和对话里没有依据的具体经历，只在下方信息补全规则允许的范围内合理补足；",
            "病历和对话里没有依据的具体经历按未知处理；",
        )
        system = system.replace("，也可以自然闲聊", "").replace(
            "患者可以询问就医、住院生活或一般生活建议，但不要默认",
            "患者在本轮提问范围内作答，但不要默认",
        )
    if style_reference is not None:
        from patient_simulator.behavior.style_reference import reference_instruction
        from patient_simulator.behavior.voice import stable_voice_instruction
        system = system.replace(USER_EXPRESSION_RULES,
            "本轮只按随机参考任务决定是否借鉴原会话表达。人物事实、认知边界和当前有效动作保持一致；"
            "不把语言参考当作台词，不每轮重复同样的开头、确认、感谢或收尾。")
        if not style_reference["enabled"]:
            system = system.replace(USER_ASR_RULES, "")
        system += stable_voice_instruction(patient_profile)
        system += reference_instruction(style_reference, patient_profile, dialogue_sample or ())
    return [{"role": "system", "content": system},
            {"role": "user", "content": prompt}]

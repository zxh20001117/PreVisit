"""Sample the relation of a new question without consuming the action RNG."""

import random

VERSION = "non-answer-question-v1"
RELATED_QUESTION_PROBABILITY = 0.7


def attach_non_answer_question(seed, turn_index, flags, *, related_probability=RELATED_QUESTION_PROBABILITY):
    if flags["sampled_action"] != "non_answer":
        return
    if isinstance(related_probability, bool) or not 0 <= related_probability <= 1:
        raise ValueError("Non-answer related-question probability must be within [0,1]")
    draw = random.Random(f"{VERSION}:{seed}:{turn_index}").random()
    related = draw < related_probability
    flags["non_answer_question"] = {
        "version": VERSION, "related_probability": related_probability,
        "draw": draw, "relation": "related" if related else "unrelated",
    }
    # A previously selected topic must not defeat this independent relation draw.
    flags.pop("question_detail", None)
    flags["question_topic"] = None if related else "general_non_medical"


def non_answer_question_instruction(contract):
    if not contract:
        raise ValueError("non_answer requires a sampled new-question relation")
    if contract["relation"] == "related":
        direction = (
            "本轮已随机抽中：与上下文相关的新问题。围绕已经聊到的事情，"
            "提出自己关心的另一个具体问题，改变询问角度；不提供对方所问的信息。"
        )
    elif contract["relation"] == "unrelated":
        direction = (
            "本轮已随机抽中：与上下文无关的新问题。直接提出与此前已谈话题不同的一件日常问题，"
            "不继续细化原问题、不用旧话题作过渡；没有可用画像候选时也可以问新的日常常识。"
            "不要为了换题虚构已发生的经历或新的个人病情。"
        )
    else:
        raise ValueError("Unknown non-answer question relation")
    return (
        "\n【本轮未回答后的新问题方向】\n" + direction
        + "这是程序已经确定的方向，不再自行抽样。只主动抛出新问题，"
        "不先认同、不复述建议、不承诺照办，也不先说不知道或记不清再补出答案。"
        "不能回答当前追问中的任何子问题，不把答案包进反问句；"
        "不只问‘你什么意思’或‘你刚说什么’，不征求换题许可。"
        "事实与问诊边界继续有效，语言可以口语化、断续。"
    )

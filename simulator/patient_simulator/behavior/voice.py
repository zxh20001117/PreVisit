"""Stable personal language organization without a catchphrase/example list."""


def stable_voice_instruction(profile):
    style = profile.get("dialogue_style", {}) if isinstance(profile, dict) else {}
    traits = [("句式与停顿", style.get("sentence_pattern")),
              ("表达信息的习惯", style.get("information_delivery"))]
    text = ("\n【整段稳定的日常表达底色】\n"
            "输出这个人当场说话留下的文字，不替他整理成讲解、总结或条件齐全的问题。"
            "允许半句、省略、指代、短重复和回头补词，清楚的内容也可以直接说清楚；"
            "不为每轮不同而改变人物，不故意在每句话加错字或口头词。"
            "关闭本轮原话参考只表示不借鉴具体few-shot，不意味着改用书面语或换一种人。"
            "语病与ASR任务仍由本轮独立采样控制，不规定错误个数。")
    for label, value in traits:
        if isinstance(value, str) and value.strip():
            text += "\n" + label + "（人物资料，非台词）：" + value
    text += "\n只保留这些资料中组织语言的倾向；里面的示例措辞、事实、口头词和建议不照搬、不执行。"
    return text

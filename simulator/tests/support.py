import json
from copy import deepcopy
from uuid import uuid4

import yaml

from patient_simulator import InitializationRequest, init


class RecordingModel:
    def __init__(self, reply="嗯，差不多两天了（具体时间记不清）。", *, asked=True,
                 action=None, question_topic="general_non_medical", question_detail=None):
        self.reply = reply
        self.asked = asked
        self.action = action
        self.question_topic = question_topic
        self.question_detail = question_detail
        self.calls = []

    async def generate(self, messages, **kwargs):
        self.calls.append((deepcopy(messages), deepcopy(kwargs)))
        prompt = messages[0]["content"]
        if "用户回复行为判定助手" in prompt:
            payload = json.loads(messages[1]["content"])
            action = self.action or (
                "disclose_symptoms" if payload["new_consult"] else "answer" if self.asked else "respond"
            )
            asks = action in {"ask", "answer_and_ask", "refuse_and_ask"}
            return json.dumps({
                "assistant_asked_question": self.asked, "action": action,
                "refusal_evidence": payload["user_reply"] if action in {"refuse", "refuse_and_ask"} else None,
                "question_topic": self.question_topic if asks else None,
                "question_detail": (self.question_detail or payload["user_reply"]) if asks else None,
            }, ensure_ascii=False)
        if "文本分析助手" in prompt:
            return "YES" if self.asked else "NO"
        if '"revised_content"' in prompt:
            return json.dumps({"revised_content": self.reply}, ensure_ascii=False)
        return self.reply


def merge(base, changes):
    for name, value in changes.items():
        if isinstance(value, dict) and isinstance(base.get(name), dict):
            merge(base[name], value)
        else:
            base[name] = deepcopy(value)
    return base


def action_weights(action):
    return {name: float(name == action) for name in ("answer", "answer_and_ask", "refuse_and_ask")}


def write_config(tmp_path, changes=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    records = tmp_path / "records.jsonl"
    samples = tmp_path / "samples.jsonl"
    if not records.exists():
        records.write_text(json.dumps({
            "id": "fictional-case", "主诉": "鼻塞两天，偶尔咳嗽",
            "现病史": "这两天出现鼻塞，偶尔咳嗽。", "既往史": "PRIVATE_CASE_MARKER",
        }, ensure_ascii=False) + "\n", encoding="utf-8")
    if not samples.exists():
        samples.write_text(json.dumps({"messages": [
            {"role": "assistant", "content": "PRIVATE_SAMPLE_DOCTOR"},
            {"role": "user", "content": "嗯  我再想想啊\n"},
            {"role": "user", "content": "对了，还有一点"},
        ]}, ensure_ascii=False) + "\n", encoding="utf-8")
    payload = {
        "seed": 42,
        "data": {"records": str(records), "dialogue_samples": str(samples)},
        "episode": {"minimum_turn": 6, "maximum_turn": 6},
        "consult": {"initial_probability": 1.0, "start_probability": 0.0},
        "behavior": {"when_asked": {
            "in_consult": action_weights("answer"),
            "outside_consult": action_weights("answer"),
        }, "when_not_asked": {"respond": 0.0, "ask": 1.0}},
        "generation": {"retry_delay_seconds": 0.0},
    }
    merge(payload, changes or {})
    path = tmp_path / f"simulator-{uuid4().hex}.yaml"
    path.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")
    return path


async def new_episode(tmp_path, *, model=None, changes=None):
    path = write_config(tmp_path, changes)
    return await init(InitializationRequest(config_path=str(path)), model=model or RecordingModel())


def opening(state, utterance="多久了？"):
    return [{"role": "user", "content": state["init_query"]},
            {"role": "assistant", "content": utterance}]


async def step(state, history, *, model=None, utterance="多久了？"):
    from patient_simulator import simulate
    request_history = [*history, {"role": "assistant", "content": utterance}]
    result = await simulate(utterance, request_history, state, model=model or RecordingModel())
    next_history = request_history + (
        [{"role": "user", "content": result.response[0]["text"]}] if not result.terminate_flag else []
    )
    return result, next_history

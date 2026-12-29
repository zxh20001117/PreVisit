"""Shared generation test doubles; no fixtures or test-module imports."""

import asyncio
import json
from copy import deepcopy
from types import SimpleNamespace
from typing import ClassVar

from previsit.slime import _runtime
from previsit.slime import generate as generation
from previsit.slime.execution import ToolExecution, ToolExecutor
from previsit.tooling.schema import load_tool_schemas

Sample = _runtime.Sample


DEEPSEEK_INSTRUCTION = (
    "<｜DSML｜tool_calls></｜DSML｜tool_calls>"
    "<｜DSML｜invoke></｜DSML｜invoke>"
    "<｜DSML｜parameter></｜DSML｜parameter>"
)

QWEN_INSTRUCTION = (
    "<tool_call></tool_call><function=example></function>"
    "<parameter=example></parameter>"
)

GLM_INSTRUCTION = (
    "<tool_call></tool_call><arg_key></arg_key><arg_value></arg_value><|observation|>"
)


class TemplateTokenizer:
    def __init__(self, family):
        self.family = family
        self.calls = []
        if family == "deepseek":
            self.chat_template = DEEPSEEK_INSTRUCTION + "<｜Assistant｜>"
        elif family == "qwen":
            self.chat_template = QWEN_INSTRUCTION + "<|im_start|>"
        elif family == "glm":
            self.chat_template = GLM_INSTRUCTION + "<|assistant|>"
        else:
            self.chat_template = "unknown"

    def apply_chat_template(self, messages, tools, **kwargs):
        self.calls.append((messages, tools, kwargs))
        if self.family == "deepseek":
            payload = "\n".join(
                json.dumps(tool["function"], ensure_ascii=True) for tool in tools
            )
            prefix = "<think>" if kwargs.get("enable_thinking") else "</think>"
            return (
                "## Tools\n"
                + DEEPSEEK_INSTRUCTION
                + "\n### Available Tool Schemas\n\n"
                + payload
                + "\n\nYou MUST strictly follow the above defined tool name and parameter "
                "schemas to invoke tool calls." + "<｜Assistant｜>" + prefix
            )
        if self.family == "glm":
            payload = "\n".join(
                json.dumps(tool["function"], ensure_ascii=True) for tool in tools
            )
            return (
                "[gMASK]<sop><|system|># Tools\n\n<tools>\n"
                + payload
                + "\n</tools>"
                + GLM_INSTRUCTION
                + "<|user|>question<|assistant|><think>\n\n</think>"
            )
        payload = "\n".join(json.dumps(tool, ensure_ascii=True) for tool in tools)
        prefix = (
            "<think>\n\n</think>\n\n"
            if kwargs.get("enable_thinking") is False
            else "<think>\n"
        )
        return (
            "<|im_start|>system\n<tools>\n"
            + payload
            + "\n</tools>"
            + QWEN_INSTRUCTION
            + "<|im_end|>\n<|im_start|>assistant\n"
            + prefix
        )

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text.encode("utf-8"))}


class CharTokenizer:
    chat_template = "<｜DSML｜tool_calls><｜Assistant｜>"
    eos_token = "<eos>"
    eos_token_id = ord("$")
    expected_names: ClassVar[list[str]] = []

    def apply_chat_template(
        self, messages, tools, tokenize, add_generation_prompt, **kwargs
    ):
        assert [tool["function"]["name"] for tool in tools] == self.expected_names
        functions = "\n".join(
            json.dumps(tool["function"], ensure_ascii=True) for tool in tools
        )
        return (
            "PROMPT\n### Available Tool Schemas\n\n"
            f"{functions}\n\nYou MUST strictly follow the above defined tool name "
            "and parameter schemas to invoke tool calls.\n"
            "<｜DSML｜tool_calls></｜DSML｜tool_calls>"
            "<｜DSML｜invoke></｜DSML｜invoke>"
            "<｜DSML｜parameter></｜DSML｜parameter>"
            "<｜Assistant｜></think>"
        )

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(char) for char in text]}

    def decode(self, token_ids, **kwargs):
        return "".join(chr(token) for token in token_ids)


class Parser:
    def __init__(self, results):
        self.results = list(results)

    def parse(self, text):
        return self.results.pop(0)


class Executor:
    def __init__(self):
        self.calls = []
        self.contexts = []

    async def execute(self, name, arguments, context=None):
        self.calls.append((name, arguments))
        self.contexts.append(context)
        return ToolExecution(
            model_tool_name=name,
            proxy_tool_name="mock",
            arguments=arguments,
            observation={
                "tool_name": name,
                "success": True,
                "items": [{"content": "result"}],
            },
            success=True,
            duration_ms=5,
        )


class FailedUserExecutor(Executor):
    async def simulate_user(self, assistant_content, context):
        self.calls.append(("user_simulator", assistant_content))
        return ToolExecution(
            model_tool_name="user_simulator",
            proxy_tool_name="user_simulator",
            arguments={
                "question_type": "text",
                "question_content": assistant_content,
            },
            observation=None,
            success=False,
            duration_ms=5,
            error="TimeoutError: simulator unavailable",
            continuation_role="user",
        )


def generation_args():
    return SimpleNamespace(
        partial_rollout=False,
        hf_checkpoint="mock-checkpoint",
        rollout_max_context_len=20000,
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        sglang_router_policy=None,
        sglang_speculative_algorithm=False,
    )


def generation_sample():
    return Sample(
        prompt=[{"role": "user", "content": "question"}],
        metadata={"tools": load_tool_schemas()},
    )


def messages_for_role(trajectory, role):
    return [message for message in trajectory["messages"] if message["role"] == role]


def sglang_output(text, finish="stop"):
    return {
        "text": text,
        "meta_info": {
            "finish_reason": {"type": finish},
            "output_token_logprobs": [[-0.1, ord(char)] for char in text],
        },
    }


def install_generation(
    monkeypatch,
    outputs,
    parses,
    executor=None,
    requests=None,
    tokenizer=None,
    processor=None,
):
    queue = list(outputs)

    async def fake_post(url, payload, headers=None):
        if requests is not None:
            requests.append((url, payload, headers))
        output = queue.pop(0)
        if isinstance(output, BaseException):
            raise output
        return output

    executor = executor or Executor()
    monkeypatch.setattr(
        _runtime,
        "_get_generate_state",
        lambda args: SimpleNamespace(
            tokenizer=tokenizer or CharTokenizer(), processor=processor
        ),
    )
    monkeypatch.setattr(
        generation,
        "_make_parser",
        lambda schemas, tool_format: Parser(parses),
    )
    monkeypatch.setattr(generation, "_make_executor", lambda: executor)
    monkeypatch.setattr(_runtime, "_post", fake_post)
    return executor


class ScriptedExecutor(ToolExecutor):
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.contexts = []
        self.init_calls = []
        self.initial_state = {
            "init_query": "question",
            "version": 8,
            "vignette": "initialized patient case",
            "turn_state": {"turn_index": 1, "in_consult_mode": True},
        }
        self.scenes = []
        super().__init__(client=self)

    def call(self, name, arguments, context):
        if name == "user_simulator_init":
            self.init_calls.append(deepcopy(context))
            return {"success": True, "result": deepcopy(self.initial_state)}
        assert name == "user_simulator"
        self.calls.append((name, arguments))
        self.contexts.append(json.loads(json.dumps(context)))
        reply = self.replies.pop(0)
        payload = (
            reply
            if isinstance(reply, dict)
            else {"done": True}
            if reply is None
            else {"done": False, "reply": reply}
        )
        if "state_info" in context:
            state = deepcopy(context["state_info"])
            done = payload.get("done", False)
            if not done:
                state["turn_state"]["turn_index"] += 1
            mode = (self.scenes.pop(0) if self.scenes else "consult") == "consult"
            state["turn_state"]["in_consult_mode"] = mode
            payload = {
                "response": []
                if done
                else [{"type": "text", "text": payload.get("reply", "")}],
                "terminate_flag": done,
                "state_info": state,
                "reward_info": {"in_consult_mode": mode},
                **({"img": payload["img"]} if "img" in payload else {}),
            }
        return {"success": True, "result_is_user_turn": True, "result": payload}


def marked_sample(script=("D",) * 16):
    sample = generation_sample()
    sample.metadata.update(ScriptedExecutor([]).initial_state)
    sample.metadata["agent_interaction"] = {"script": list(script)}
    return sample


class NoToolTokenizer(CharTokenizer):
    def __init__(self, family="deepseek"):
        self.family = family
        self.rendered_messages = None
        if family == "qwen":
            self.chat_template = "<|im_start|><function=example>"
            self.eos_token = "<|im_end|>"
        elif family == "glm":
            self.chat_template = "<|observation|><arg_key>"
            self.eos_token = "<|user|>"

    def apply_chat_template(self, messages, tools, **kwargs):
        assert tools is None
        self.rendered_messages = messages
        prompt = repr(messages)
        if self.family == "qwen":
            prefix = (
                "<think>\n\n</think>\n\n"
                if kwargs.get("enable_thinking") is False
                else "<think>\n"
            )
            return prompt + "<|im_start|>assistant\n" + prefix
        if self.family == "glm":
            prefix = (
                "<think>\n" if kwargs.get("enable_thinking") else "<think>\n\n</think>"
            )
            return prompt + "<|assistant|>" + prefix
        prefix = "<think>" if kwargs.get("enable_thinking") else "</think>"
        return prompt + "<｜Assistant｜>" + prefix


def install_marked_generation(monkeypatch, texts, replies=(), **kwargs):
    executor = kwargs.pop("executor", ScriptedExecutor(replies))
    tokenizer = kwargs.pop("tokenizer", NoToolTokenizer())
    install_generation(
        monkeypatch,
        [sglang_output(text) if isinstance(text, str) else text for text in texts],
        [],
        executor=executor,
        tokenizer=tokenizer,
        **kwargs,
    )

    def forbidden_parser(*args):
        raise AssertionError("marked generation must not create a tool parser")

    monkeypatch.setattr(generation, "_make_parser", forbidden_parser)
    return executor


def run_marked_generation(sample=None, args=None):
    return asyncio.run(
        generation.generate_with_patient(
            args or generation_args(),
            sample or marked_sample(),
            {"max_new_tokens": 1024},
        )
    )


def assert_response_alignment(sample):
    trajectory = sample.metadata["toolcall_trajectory"]
    prompt_length = len(sample.tokens) - sample.response_length
    assert (
        len(sample.loss_mask) == len(sample.rollout_log_probs) == sample.response_length
    )
    for message in trajectory["messages"]:
        if message.get("inserted") is False:
            continue
        start, end = message["token_start"], message["token_end"]
        token_ids = sample.tokens[prompt_length + start : prompt_length + end]
        if message["role"] == "assistant":
            assert token_ids == [ord(char) for char in message["content"]]
            assert sample.loss_mask[start:end] == [1] * (end - start)
            assert sample.rollout_log_probs[start:end] == [-0.1] * (end - start)
        else:
            assert sample.loss_mask[start:end] == [0] * (end - start)
            assert sample.rollout_log_probs[start:end] == [0.0] * (end - start)
    return trajectory

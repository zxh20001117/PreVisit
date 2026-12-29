import asyncio
import json
import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest
from previsit.evaluation import api_evaluation
from previsit.evaluation.api_evaluation import evaluate_episode
from previsit.slime.execution import ToolExecution
from previsit.slime.reward.interaction.routing import build_turn_reward_inputs
from previsit.slime.user_simulator import FINAL_TURN_INSTRUCTION


def test_completed_case_is_saved_before_other_case_finishes(tmp_path, capsys):
    async def check():
        waiting = asyncio.Event()
        progress = api_evaluation._CaseProgress(total=2, resumed=[])

        async def first():
            progress.saving += 1
            return SimpleNamespace(
                index=0,
                group_index=0,
                reward={"score": 0.6},
                metadata={
                    "toolcall_trajectory": {
                        "messages": [{"role": "assistant", "content": "总结。"}],
                        "stop_reason": "conclusion",
                    },
                    "simu_turn_reward": {
                        "status": "scored",
                        "scores": [],
                        "turns": [],
                        "trajectory_reward": {"score": 0.6},
                    },
                },
            )

        async def second():
            await waiting.wait()

        trajectory_path = tmp_path / "trajectory/0.jsonl"
        audit_path = tmp_path / "reward_metrics/0.jsonl"

        def on_saved(sample):
            assert trajectory_path.stat().st_size > 0
            assert audit_path.stat().st_size > 0
            progress.saved(sample)
            progress.display()

        task = asyncio.create_task(
            api_evaluation._save_as_completed(
                [first(), second()], tmp_path, on_saved=on_saved
            )
        )
        try:
            async with asyncio.timeout(3):
                while not audit_path.exists() or not audit_path.stat().st_size:
                    await asyncio.sleep(0.01)
            assert not task.done()
            assert (
                "1/2 | rollout 0 | judge 0 | scored 1 | failed 0"
                in capsys.readouterr().err
            )
            assert (
                json.loads(trajectory_path.read_bytes())["messages"][0]["content"]
                == "总结。"
            )
            assert (
                json.loads(audit_path.read_bytes())["trajectory_reward"]["score"] == 0.6
            )
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert json.loads(trajectory_path.read_bytes())["reward"]["score"] == 0.6

    asyncio.run(check())


@pytest.mark.parametrize("address", ["local", "auto"])
def test_cli_initializes_judge_ray_and_disconnects(monkeypatch, address):
    events = []
    runtime = SimpleNamespace()

    def init(**options):
        runtime.running = True
        events.append(options)

    def shutdown():
        runtime.running = False
        events.append("shutdown")

    runtime.running = False
    runtime.is_initialized = lambda: runtime.running
    runtime.init = init
    runtime.shutdown = shutdown
    monkeypatch.setitem(sys.modules, "ray", runtime)
    monkeypatch.setenv("PREVISIT_REWARD_LLM_CONFIG_JSON", "judge-config")
    monkeypatch.setenv("PYTHONPATH", "/repo-parent")
    monkeypatch.setenv("OPENAI_API_KEY", "candidate-key")

    async def run(_args):
        assert runtime.running
        events.append("evaluation")
        return {"sample_count": 1, "scored_count": 1, "mean_score": 0.5}

    monkeypatch.setattr(api_evaluation, "run", run)
    result = api_evaluation.main(
        [
            "input.jsonl",
            "--model",
            "candidate",
            "--reward-hook",
            "fake.reward",
            "--reward-config",
            "reward.yaml",
            "--ray-address",
            address,
            "--output-dir",
            "results",
        ]
    )

    local = {"address": "local", "num_gpus": 0, "include_dashboard": False}
    shared = {
        "address": "auto",
        "runtime_env": {
            "env_vars": {
                "PREVISIT_REWARD_LLM_CONFIG_JSON": "judge-config",
                "PYTHONPATH": "/repo-parent",
            }
        },
    }
    assert result == 0
    assert events == [local if address == "local" else shared, "evaluation", "shutdown"]


class Simulator:
    def __init__(self):
        self.calls = []

    async def simulate_user(self, assistant_content, context):
        self.calls.append((assistant_content, deepcopy(context)))
        state = deepcopy(context["state_info"])
        state["turn_state"]["turn_index"] += 1
        reply = "一周了。"
        return ToolExecution(
            model_tool_name="user_simulator",
            proxy_tool_name="user_simulator",
            arguments={"question_type": "text", "question_content": assistant_content},
            observation=None,
            success=True,
            duration_ms=1,
            error=None,
            continuation_role="user",
            user_content=reply,
            raw_response={
                "success": True,
                "result": {
                    "reward_info": {
                        "in_consult_mode": state["turn_state"]["in_consult_mode"]
                    },
                    "state_info": state,
                    "response": [{"type": "text", "text": reply}],
                    "terminate_flag": False,
                },
            },
            done=False,
            user_image=None,
            state_info=state,
        )


def case_row(opening, system_prompt="只作普通问诊"):
    state = {
        "version": 8,
        "init_query": opening,
        "vignette": "仅模拟器和评审可见的病历",
        "turn_state": {"turn_index": 1, "in_consult_mode": True, "terminated": False},
    }
    return {
        "prompt": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": opening},
        ],
        "extra_info": state,
        "reward_reference": {"route_gt": "仅评审可见的标签"},
    }


def stub_completion(*responses):
    pending = iter(responses)
    requests = []

    async def complete(messages):
        requests.append(deepcopy(messages))
        return next(pending)

    return complete, requests


def test_profiles_use_one_runner_and_keep_private_fields_out_of_model_requests():
    async def check_profile(row, system_prompt, expected_score):
        original = deepcopy(row)
        executor = Simulator()
        complete, requests = stub_completion(
            ("多久了？", "stop"), ("$conclusion$建议继续检查", "stop")
        )
        reward_args = SimpleNamespace()

        async def reward(args, sample):
            assert args is reward_args
            assert sample.label == row["reward_reference"]
            turns = build_turn_reward_inputs(
                sample, response_protocol="conclusion_only"
            )
            assert [turn.response for turn in turns] == ["多久了？", "建议继续检查"]
            return {"score": expected_score}

        sample = await evaluate_episode(
            row,
            case_index=0,
            complete=complete,
            executor=executor,
            reward=reward,
            reward_args=reward_args,
            max_turns=20,
            system_prompt=system_prompt,
        )

        initial = deepcopy(row["prompt"])
        if system_prompt is not None:
            initial[0]["content"] = system_prompt
        assert requests == [
            initial,
            [
                *initial,
                {"role": "assistant", "content": "多久了？"},
                {"role": "user", "content": "一周了。"},
            ],
        ]
        assert executor.calls == [
            (
                "多久了？",
                {
                    "dialogue_history": [
                        initial[-1],
                        {"role": "assistant", "content": "多久了？"},
                    ],
                    "state_info": row["extra_info"],
                },
            )
        ]
        assert sample.metadata["toolcall_trajectory"]["stop_reason"] == "conclusion"
        assert sample.reward == {"score": expected_score}
        assert row == original

    asyncio.run(check_profile(case_row("头痛"), None, 0.25))
    asyncio.run(check_profile(case_row("咳嗽"), "另一套系统提示", 0.75))


@pytest.mark.parametrize(
    ("response", "finish_reason", "stop_reason"),
    [
        ("补充说明\n$conclusion$建议就医", "stop", "invalid_conclusion"),
        ("补充说明\n$conclusion$建议就医", "length", "assistant_turn_length"),
    ],
)
def test_visible_late_conclusion_and_length_use_training_precedence(
    response, finish_reason, stop_reason
):
    complete, _ = stub_completion((response, finish_reason))
    executor = Simulator()

    async def reward(_args, _sample):
        return {"score": 0.5}

    sample = asyncio.run(
        evaluate_episode(
            case_row("头痛"),
            case_index=0,
            complete=complete,
            executor=executor,
            reward=reward,
            reward_args=SimpleNamespace(),
            max_turns=20,
        )
    )

    trajectory = sample.metadata["toolcall_trajectory"]
    assert trajectory["stop_reason"] == stop_reason
    assert executor.calls == []
    assert len(trajectory["messages"]) == 1
    assert trajectory["messages"][0]["content"] == response
    assert sample.reward == {"score": 0.5}


def test_last_model_request_includes_instruction_while_trace_keeps_patient_reply():
    complete, requests = stub_completion(("多久了？", "stop"), ("会发热吗？", "stop"))
    executor = Simulator()

    async def reward(_args, _sample):
        return {"score": 0.0}

    sample = asyncio.run(
        evaluate_episode(
            case_row("头痛"),
            case_index=0,
            complete=complete,
            executor=executor,
            reward=reward,
            reward_args=SimpleNamespace(),
            max_turns=2,
        )
    )

    assert requests[0][-1] == {"role": "user", "content": "头痛"}
    assert requests[1][-1] == {
        "role": "user",
        "content": f"一周了。\n\n{FINAL_TURN_INSTRUCTION}",
    }
    trajectory = sample.metadata["toolcall_trajectory"]
    assert trajectory["stop_reason"] == "max_assistant_turns"
    assert trajectory["messages"][1]["content"] == "一周了。"
    assert trajectory["messages"][1]["inserted"] is True
    assert len(executor.calls) == 1


def test_api_failure_does_not_advance_the_simulator_or_call_reward():
    async def fail(_messages):
        raise RuntimeError("unavailable")

    async def reward(_args, _sample):
        pytest.fail("A failed episode should not invoke the reward hook")

    executor = Simulator()
    sample = asyncio.run(
        evaluate_episode(
            case_row("头痛"),
            case_index=0,
            complete=fail,
            executor=executor,
            reward=reward,
            reward_args=SimpleNamespace(),
            max_turns=20,
        )
    )

    trajectory = sample.metadata["toolcall_trajectory"]
    assert trajectory["stop_reason"] == "generation_request_error"
    assert trajectory["messages"] == []
    assert sample.reward is None
    assert executor.calls == []

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from previsit.evaluation import api_evaluation
from previsit.evaluation.resume import lock_run, prepare_resume
from previsit.evaluation.tests.test_api_evaluation import case_row
from previsit.slime.reward.interaction.judge import JudgeResult, judge_messages


def make_sample(index):
    return SimpleNamespace(
        index=index,
        group_index=index,
        status="completed",
        reward={"score": 0.6},
        metadata={
            "toolcall_trajectory": {
                "messages": [{"role": "assistant", "content": "已给出总结。"}],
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


def test_resume_retries_failures_by_default_and_repairs_audit(tmp_path, monkeypatch):
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(
        "".join(json.dumps({"case": index}) + "\n" for index in range(4)),
        encoding="utf-8",
    )
    reward_config = tmp_path / "reward.yaml"
    reward_config.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "run" / "case-run"
    (output / "service_logs").mkdir(parents=True)
    (output / ".launch").touch()
    monkeypatch.setenv("PREVISIT_REWARD_LLM_CONFIG_JSON", "null")

    seen = []
    opens = []

    @asynccontextmanager
    async def open_model(provider, options):
        opens.append((provider, options.model))
        yield object()

    async def episode(row, *, case_index, **_kwargs):
        assert row["case"] == case_index
        seen.append(case_index)
        sample = make_sample(case_index)
        if case_index == 0:
            sample.reward["score"] = 0.0
            sample.metadata["simu_turn_reward"]["trajectory_reward"]["score"] = 0.0
        if case_index == 1 and seen.count(1) == 1:
            sample.status = "aborted"
            sample.reward = None
            sample.metadata.pop("simu_turn_reward")
            sample.metadata["toolcall_trajectory"]["stop_reason"] = (
                "user_simulator_error"
            )
        return sample

    monkeypatch.setattr(api_evaluation, "open_model_chat", open_model)
    monkeypatch.setattr(api_evaluation, "evaluate_episode", episode)
    monkeypatch.setattr(api_evaluation, "_load_reward", lambda *_: (None, None))
    monkeypatch.setattr(api_evaluation, "collect_reward_metrics", lambda _: {})
    args = [
        str(dataset),
        "--model",
        "candidate",
        "--reward-hook",
        "example.reward",
        "--reward-config",
        str(reward_config),
        "--output-dir",
        str(output),
        "--resume",
    ]
    assert api_evaluation.main([*args, "--limit", "1"]) == 0
    trajectory = output / "trajectory/0.jsonl"
    audit = output / "reward_metrics/0.jsonl"
    first_line = trajectory.read_bytes()
    with trajectory.open("ab") as stream:
        stream.write(b'{"sample_index":')
    audit.write_text("{partial", encoding="utf-8")

    assert api_evaluation.main([*args, "--limit", "2"]) == 1
    assert seen == [0, 1]
    assert trajectory.read_bytes().startswith(first_line)
    assert [
        json.loads(row)["sample_index"] for row in trajectory.read_bytes().splitlines()
    ] == [0, 1]
    assert [
        json.loads(row)["sample_index"] for row in audit.read_bytes().splitlines()
    ] == [0]
    assert api_evaluation.main([*args, "--skip-fail", "--limit", "3"]) == 1
    assert seen == [0, 1, 2] and len(opens) == 3
    assert [
        json.loads(row)["sample_index"] for row in audit.read_bytes().splitlines()
    ] == [0, 2]

    assert api_evaluation.main(args) == 0
    assert sorted(seen) == [0, 1, 1, 2, 3] and len(opens) == 4
    assert trajectory.read_bytes().startswith(first_line)
    assert [
        json.loads(row)["sample_index"] for row in trajectory.read_bytes().splitlines()
    ] == [0, 1, 2, 3]
    assert [
        json.loads(row)["sample_index"] for row in audit.read_bytes().splitlines()
    ] == [0, 1, 2, 3]
    assert api_evaluation.main(args) == 0
    summary = json.loads((output / "summary.json").read_bytes())
    assert summary["scored_count"] == 4 and summary["sample_count"] == 4

    with pytest.raises(SystemExit) as changed:
        api_evaluation.main([*args, "--model", "new-candidate"])
    assert changed.value.code == 2
    assert sorted(seen) == [0, 1, 1, 2, 3] and len(opens) == 4


def test_judge_only_reuses_saved_dialogue_without_generation(tmp_path, monkeypatch):
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text('{"case":0}\n{"case":1}\n', encoding="utf-8")
    config = tmp_path / "reward.yaml"
    config.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "run"
    args = [
        str(dataset),
        "--model",
        "candidate",
        "--reward-hook",
        "example.reward",
        "--reward-config",
        str(config),
        "--output-dir",
        str(output),
    ]

    @asynccontextmanager
    async def open_model(*_):
        yield object()

    async def unscored(*_, **__):
        sample = make_sample(0)
        sample.reward = None
        sample.metadata.pop("simu_turn_reward")
        return sample

    async def score(_, sample):
        assert sample.index == 0
        assert sample.metadata["toolcall_trajectory"]["messages"] == [
            {"role": "assistant", "content": "已给出总结。"}
        ]
        return 0.75

    monkeypatch.setattr(api_evaluation, "open_model_chat", open_model)
    monkeypatch.setattr(api_evaluation, "evaluate_episode", unscored)
    monkeypatch.setattr(api_evaluation, "_load_reward", lambda *_: (score, None))
    monkeypatch.setattr(api_evaluation, "collect_reward_metrics", lambda _: {})
    assert api_evaluation.main([*args, "--resume", "--limit", "1"]) == 1

    def no_generation(*_, **__):
        pytest.fail("judge-only must reuse saved outputs")

    monkeypatch.setattr(api_evaluation, "open_model_chat", no_generation)
    monkeypatch.setattr(api_evaluation, "evaluate_episode", no_generation)
    assert api_evaluation.main([*args, "--judge-only"]) == 0
    lines = (output / "trajectory/0.jsonl").read_text().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["status"] == "completed"
    assert row["reward"] == {"score": 0.75}


def test_progress_checkpoint_recovers_judged_case_after_interruption(tmp_path):
    output = tmp_path / "run"

    async def exercise():
        prepare_resume(output, "fingerprint", 2)

        async def unscored(index):
            sample = make_sample(index)
            sample.reward = None
            sample.metadata.pop("simu_turn_reward")
            return sample

        await api_evaluation._save_as_completed(
            [unscored(0), unscored(1)], output, resume=True
        )
        saved = asyncio.Event()

        async def scored():
            return make_sample(0)

        async def waiting():
            await asyncio.Future()

        def on_saved(sample):
            assert sample.index == 0
            saved.set()

        task = asyncio.create_task(
            api_evaluation._save_as_completed(
                [scored(), waiting()],
                output,
                resume=True,
                retry_ids={0, 1},
                on_saved=on_saved,
            )
        )
        try:
            await asyncio.wait_for(saved.wait(), timeout=3)
            assert not task.done()
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        recovered = prepare_resume(output, "fingerprint", 2)
        assert recovered[0].reward == {"score": 0.6}
        assert recovered[1].reward is None
        audit = (output / "reward_metrics/0.jsonl").read_bytes().splitlines()
        assert [json.loads(line)["sample_index"] for line in audit] == [0]
        assert not (output / "trajectory/.pending_replacements.jsonl").exists()

    with lock_run(output):
        asyncio.run(exercise())


def test_resume_preserves_out_of_order_cases_and_rejects_duplicates(tmp_path):
    output = tmp_path / "run"
    with lock_run(output):
        with pytest.raises(FileExistsError, match="writing"), lock_run(output):
            pytest.fail("a second writer acquired the same run")
        prepare_resume(output, "fingerprint", 3)

        async def episode(index):
            return make_sample(index)

        asyncio.run(
            api_evaluation._save_as_completed(
                [episode(2), episode(0)], output, resume=True
            )
        )
        resumed = prepare_resume(output, "fingerprint", 3)
        assert set(resumed) == {0, 2}
        trajectory = output / "trajectory/0.jsonl"
        line = trajectory.read_bytes().splitlines(keepends=True)[0]
        with trajectory.open("ab") as stream:
            stream.write(line)
        with pytest.raises(ValueError, match="duplicate sample index"):
            prepare_resume(output, "fingerprint", 3)



@pytest.mark.parametrize("reroll", [False, True])
def test_interrupted_judge_resumes_finished_rollout_and_judge_parts(tmp_path, monkeypatch, reroll):
    output = tmp_path / "run"
    dataset = tmp_path / "cases.jsonl"
    config = tmp_path / "reward.yaml"
    dataset.write_text(json.dumps(case_row("测试")) + "\n", encoding="utf-8")
    config.write_text("{}\n", encoding="utf-8")
    candidate_calls, judge_calls = [], []
    block_second = True
    first_done = asyncio.Event()
    second_started = asyncio.Event()

    async def complete(messages):
        candidate_calls.append(messages[-1]["role"])
        if reroll and len(candidate_calls) == 1:
            raise RuntimeError("simulated generation error")
        return "$conclusion$已经总结。", "stop"

    @asynccontextmanager
    async def open_model(*_):
        yield complete

    async def send(messages):
        part = messages[0]["content"]
        judge_calls.append(part)
        if part == "second" and block_second:
            second_started.set()
            await asyncio.Future()
        return "0.75"

    def parse(text):
        return JudgeResult(float(text))

    async def reward(_, sample):
        assert sample.metadata["toolcall_trajectory"]["messages"][-1]["content"].startswith(
            "$conclusion$"
        )
        async with asyncio.TaskGroup() as group:
            first = group.create_task(judge_messages(
                [{"role": "user", "content": "first"}], parse, send=send
            ))
            group.create_task(judge_messages(
                [{"role": "user", "content": "second"}], parse, send=send
            ))
            assert (await first).score == 0.75
            first_done.set()
        return 0.75

    monkeypatch.setattr(api_evaluation, "open_model_chat", open_model)
    monkeypatch.setattr(api_evaluation, "_load_reward", lambda *_: (reward, None))
    monkeypatch.setattr(api_evaluation, "collect_reward_metrics", lambda _: {})

    args = SimpleNamespace(
        dataset=dataset, reward_config=config, output_dir=output,
        reward_hook="example.reward", chat_provider="openai", base_url=None,
        model="candidate", api_key_env=None, system_prompt=None,
        temperature=0.5, top_p=1.0, max_tokens=None, extra_body=None,
        limit=None, max_turns=3, simulator_proxy_url=None, simulator_concurrency=1,
        rollout_concurrency=1, resume=True, judge_only=False, skip_fail=False,
    )

    async def exercise():
        nonlocal block_second
        if reroll:
            result = await api_evaluation.run(args)
            assert result["scored_count"] == 0

        task = asyncio.create_task(api_evaluation.run(args))
        try:
            await asyncio.wait_for(first_done.wait(), 3)
            await asyncio.wait_for(second_started.wait(), 3)
            assert not task.done()
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        journal = output / "trajectory/.pending_replacements.jsonl"
        saved_parts = [json.loads(line) for line in journal.read_text().splitlines()]
        assert sum(row.get("checkpoint_kind") == "judge" for row in saved_parts) == 1
        if not reroll:
            saved = json.loads((output / "trajectory/0.jsonl").read_text())
            assert saved["stop_reason"] == "conclusion" and saved["reward"] is None
        with journal.open("ab") as stream:
            stream.write(b'{"checkpoint_kind":')

        block_second = False
        args.judge_only = reroll
        result = await api_evaluation.run(args)
        assert result["scored_count"] == 1
        assert len(candidate_calls) == (2 if reroll else 1)
        assert judge_calls.count("first") == 1 and judge_calls.count("second") == 2
        saved = json.loads((output / "trajectory/0.jsonl").read_text())
        assert saved["reward"] == {"score": 0.75}
        assert saved["stop_reason"] == "conclusion"
        assert not journal.exists()

    asyncio.run(exercise())

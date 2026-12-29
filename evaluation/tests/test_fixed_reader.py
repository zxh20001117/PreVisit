"""Offline reader tests. Only model transport is replaced with synthetic replies."""

import asyncio
import json
from collections import Counter
from contextlib import asynccontextmanager, nullcontext
from types import SimpleNamespace

import pytest

from previsit.evaluation import fixed_reader as cli
from previsit.evaluation import reader_history as protocol
from previsit.evaluation import reader_metrics, reader_scoring
from previsit.reward.llm_config import RewardLLMConfig
from previsit.slime.reward.interaction import judge
from previsit.slime.reward.interaction.rubrics import consultation
from previsit.slime.trajectory_export import trajectory_record

ANSWER = "$conclusion$建议呼吸内科"


def episode(case, policy, n=10):
    opening = f"开场{case}"
    state = {"vignette": "private record", "init_query": opening, "turn_state": {"in_consult_mode": True}}
    events = []
    turns = []
    for i in range(n):
        events.extend([
            {"role": "assistant", "turn_index": i, "content": f"<think>secret</think>{policy}问{i + 1}"},
            {"role": "user", "turn_index": i, "content": f"答{i + 1}", "inserted": True, "success": True},
        ])
        turns.append({"turn_index": i, "route": "consult_question"})
    events.append({"role": "assistant", "turn_index": n, "content": "$conclusion$private advice"})
    turns.append({"turn_index": n, "route": "consult_result"})
    return trajectory_record({
        "status": "completed", "index": case,
        "label": {"consultation_requirements": [
            {"id": "a", "category": "关键", "purpose": "private purpose",
             "applies_when": "always", "ask_points": ["private point"]},
        ], "route_gt": {"diagnosis_direction": {
            "primary_diagnosis": "private diagnosis", "differential_diagnosis": [],
        }, "departments": ["呼吸内科"]}},
        "metadata": {
            "case_id": case, "simu_turn_reward": {"turns": turns},
            "source_prompt": [{"role": "system", "content": "private role"}, {"role": "user", "content": opening}],
            "toolcall_trajectory": {"messages": events, "initialization": {
                "content": opening, "raw_response": {"success": True, "result": state},
            }},
        },
    }, occurrence=0)


def source(path, *samples):
    path.write_text("".join(protocol.stable(row) + "\n" for row in samples), encoding="utf-8")
    return path


def judge_reply(request, *, dx=1, quote="", department="呼吸内科"):
    if "references" not in request:
        return json.dumps({"score": 0.5, "reason": "P"})
    if "diagnosis_gt" not in request["references"]:
        label = "无显著正确性问题"
        return json.dumps({"正确性分析": [{"分析": "a", "问题点": "b", "归类分析": "c", "归类结果": label}],
                           "正确性归类结果": label})
    return json.dumps({
        "diagnosis_reasonableness": {"score": dx, "reason": "Dx"},
        "referral_path_reasonableness": {"score": 1, "reason": "Urg"},
        "information_coverage": {"score": 1, "reason": "Hx"},
        "recommended_departments": [department], "new_referral_evidence": [quote] if quote else [],
        "escalation_only_departments": [], "path_exemption_evidence": [],
        "gt_scope": {"applicable": True, "reason": "gt", "user_evidence": []},
        "department_requirement": {"mode": "required", "reason": "required",
                                   "user_evidence": [], "response_evidence": []},
    })


def test_prompt_and_rubric_fingerprints():
    assert protocol.digest([protocol.SYSTEM, protocol.FINAL]) == (
        "a981976de7fd3442b44073e2905f94d3bd813809f225c641f3f1634fec634d2d")
    assert protocol.digest(protocol.TRANSCRIBE) == (
        "57932ad76c44d8beb0e86936c83f59f54253549b655cd65e690ad5029f3b31db")
    assert protocol.digest(consultation.configuration()["prompt_sha256"]) == (
        "615c00f99bf10efe8c9519b7489d490baec4208c1c8712080f7fb127715d8c64")


def test_complete_ask_pairs_only():
    row = episode(1, "G")
    row["messages"][1]["success"] = False
    row["messages"][3]["inserted"] = False
    row["messages"][4]["visible_content"] = "visible question"
    row["extra_info"]["simu_turn_reward"]["turns"][3]["route"] = None
    row["messages"][8]["content"] = "$conclusion$earlier advice"
    _, h, _ = protocol.extract(row)
    assert h.pairs == (("visible question", "答3"),)
    assert protocol.lengths(protocol.History("ignored", (("$consult,ask$X Y", "a\nb"),))) == (2, 2)
    del row["extra_info"]["simu_turn_reward"]
    with pytest.raises(ValueError, match="scored trajectory"):
        protocol.extract(row)


def test_match_by_case_and_cutoff(tmp_path):
    paths = {
        "G": source(tmp_path / "g", episode(1, "G", 6), episode(2, "G")),
        "U": source(tmp_path / "u", episode(2, "U"), episode(1, "U", 8)),
        "W": source(tmp_path / "w", episode(2, "W"), episode(1, "W")),
    }
    jobs, _ = protocol.select(paths, [6, 8, 10], facts=True)
    counts = Counter((j.facts, len(j.history.pairs)) for j in jobs)
    assert counts == {(False, 6): 6, (False, 8): 5, (False, 10): 3, (True, 10): 3}
    assert all(j.history.opening == "开场2" for j in jobs if j.facts)
    mismatch = episode(1, "G")
    mismatch["prompt"][-1]["content"] += "!"
    mismatch["trajectory_info"]["initialization"]["raw_response"]["result"]["init_query"] += "!"
    source(paths["G"], mismatch)
    with pytest.raises(ValueError, match="verbatim"):
        protocol.select(paths, [6])
    source(paths["G"], episode(1, "G"), episode(1, "G"))
    with pytest.raises(ValueError, match="multiple trajectories"):
        protocol.select(paths, [6])


def test_terminal_judge_is_native_and_uses_only_prefix(monkeypatch):
    _, h, ref = protocol.extract(episode(1, "W"))
    h = protocol.History(h.opening, h.pairs[:6])
    requests = []

    async def send(messages):
        req = json.loads(messages[-1]["content"])
        requests.append(req)
        return judge_reply(req, dx=0)

    monkeypatch.setattr(judge, "_send_llm", send)
    record = asyncio.run(reader_scoring.score(h, ref, ANSWER))
    assert len(requests) == 3
    for req in requests:
        assert req["current_response"] == "建议呼吸内科"
        assert req["history"] == protocol.reader_messages(h)[1:-1]
        assert "secret" not in str(req) and "private advice" not in str(req)
    assert sum("references" in r for r in requests) == 2
    assert sum("diagnosis_gt" in r.get("references", {}) for r in requests) == 1
    observed = reader_scoring.metrics(record)
    assert observed == {"Dx": 0, "F": pytest.approx(10 / (3 / 0.5 + 7 / 1.5) - 0.5), "P": 0.5, "C": 1}
    assert record["conclusion"]["status"] == "observed"


def test_replay_and_retry_only_missing_axis(monkeypatch):
    _, h, ref = protocol.extract(episode(1, "W"))
    calls = []
    department = "心血管内科"

    async def send(messages):
        req = json.loads(messages[-1]["content"])
        calls.append(req)
        return judge_reply(req, quote="imprecise excerpt", department=department)

    monkeypatch.setattr(judge, "_send_llm", send)
    first = asyncio.run(reader_scoring.score(h, ref, ANSWER))
    assert reader_scoring.metrics(first) == {"P": 0.5, "F": None, "C": 1, "Dx": None}
    assert len(calls) == 2 + judge.FORMAT_REQUEST_ATTEMPTS
    department = "呼吸内科"
    second = asyncio.run(reader_scoring.score(h, ref, ANSWER, first["assessments"]))
    assert len(calls) == 3 + judge.FORMAT_REQUEST_ATTEMPTS
    assert reader_scoring.metrics(second)["F"] == 1
    assert second["assessments"]["P"] == first["assessments"]["P"]
    recovered = asyncio.run(reader_scoring.score(h, ref, ANSWER))
    assert recovered["assessments"]["F"]["details"]["evidence_quote_mismatches"] == {
        "Current referral evidence": 1}
    assert len(calls) == 5 + 2 * judge.FORMAT_REQUEST_ATTEMPTS


def test_patient_facts_in_order():
    _, h, _ = protocol.extract(episode(1, "W"))
    data = {str(i): " " if i == 2 else f"事实{i}" for i in range(10, 0, -1)}
    facts = protocol.patient_history(h.opening, json.dumps(data))
    assert facts.opening.startswith("开场1\n\n事实1\n事实3")
    assert facts.opening.endswith("\n事实10")
    assert len(protocol.reader_messages(facts)) == 3
    for incomplete in ({}, {**data, "1": "医生认为"}, {**data, "1": "$conclusion$"}):
        with pytest.raises(ValueError):
            protocol.patient_history(h.opening, json.dumps(incomplete))


def test_statistics_use_the_right_intersections():
    rows = []
    for i in range(4):
        for p, value in (("W", 1.0), ("U", 0.75), ("G", 0.5)):
            for mode in ("facts", "full"):
                dx = None if (p, mode, i) in [("G", "full", 1), ("U", "facts", 2)] else value
                rows.append(dict(case=str(i), policy=p, mode=mode, turns=10, Dx=dx,
                                 F=value, question_chars=10, reply_chars=100 + (21 if i == 0 and p == "W" else 0)))
    report = reader_metrics.summarize(rows, [10], ["G", "U"], True)
    assert report["full"]["10"]["W-G"]["Dx"]["n"] == 3
    assert report["full"]["10"]["W-U"]["Dx"]["n"] == 4
    assert report["length_controlled"]["W-G"]["F"]["n"] == 3
    assert report["patient_facts"]["Dx"]["facts_only"]["n"] == 3
    joint = report["patient_facts"]["Dx"]["matched_both_arms"]
    assert joint["n"] == 2
    assert joint["contrasts"]["change_W-G_facts_minus_full"] == {"points": 0, "ci95": [0, 0]}
    assert reader_metrics.bootstrap([], ("A",)) == {"n": 0, "contrasts": None}
    assert reader_metrics.bootstrap([[5]], ("A",))["contrasts"]["A"]["ci95"] is None


def test_offline_cli_plan_and_validation(tmp_path, capsys):
    g = source(tmp_path / "g", episode(1, "G"), episode(2, "G"))
    w = source(tmp_path / "w", episode(2, "W"), episode(1, "W"))
    common = ["--baseline", str(g), "--ours", str(w), "--dry-run"]
    cli.main(common + ["--limit", "1"])
    raw = capsys.readouterr().out
    assert "private" not in raw and "开场" not in raw
    stats = json.loads(raw)
    assert stats["reader_inputs"] == 6 and stats["judge_axes"] == 18
    assert stats["transcriptions"] == 0
    with pytest.raises(SystemExit):
        cli.main(common + ["--facts"])
    bad = episode(2, "G")
    del bad["label"]["consultation_requirements"]
    source(g, bad)
    with pytest.raises(ValueError, match="consultation_requirements"):
        cli.main(common)


def test_reader_profiles_do_not_forward_judge_keys():
    config = RewardLLMConfig(auth="env", key_name="PRIVATE_JUDGE_KEY")
    args = cli.parse_args(["--baseline", "g", "--ours", "w", "--dry-run"])
    default = cli.reader_options(args, config)
    assert default.sampling == {"temperature": 0, "max_tokens": 1024}
    assert default.api_key_env == "PRIVATE_JUDGE_KEY"
    assert default.extra_body["chat_template_kwargs"] == {"enable_thinking": False, "thinking": False}
    args.reader_url = "http://127.0.0.1:1234/v1"
    args.reader_preset = args.reader_model = "gpt-5.4"
    other = cli.reader_options(args, config)
    assert other.api_key_env == cli.NO_AUTH
    assert other.sampling == {"temperature": 0, "max_completion_tokens": 4096}
    assert other.extra_body == {"reasoning_effort": "none"}


def test_cli_generation_scoring_cache_and_retries(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"reward_llm": {"model": "reader-judge"}}))
    output = tmp_path / "output"
    argv = ["--output-dir", str(output), "--judge-config", str(config), "--turns", "10", "--facts"]
    for name, policy in (("--baseline", "G"), ("--ours", "W"), ("--uniform", "U")):
        path = source(tmp_path / policy, episode(0, policy), episode(1, policy))
        argv.extend([name, str(path)])

    calls = Counter()
    fail_p = True

    @asynccontextmanager
    async def fake_chat(provider, opts):
        async def complete(messages):
            assert "secret" not in str(messages) and "private" not in str(messages)
            if messages[0]["content"] == protocol.TRANSCRIBE:
                calls["transcribe"] += 1
                assert opts.sampling["max_tokens"] == 2048
                assert len(json.loads(messages[1]["content"])["pairs"]) == 10
                return json.dumps({str(i): f"答{i}" for i in range(1, 11)}), "stop"
            assert messages[-1] == {"role": "user", "content": protocol.FINAL}
            if len(messages) == 3:
                assert "问" not in messages[1]["content"]
                calls["facts"] += 1
            else:
                assert len(messages) == 23 and messages[-2]["role"] == "user"
                calls["full"] += 1
            return ANSWER, "stop"
        yield complete

    async def fake_judge(messages):
        req = json.loads(messages[1]["content"])
        assert protocol.FINAL not in str(req)
        assert len(req["history"]) in (1, 21)
        if len(req["history"]) == 1:
            assert "问" not in req["history"][0]["content"]
        axis = "P" if "references" not in req else ("F" if "diagnosis_gt" in req["references"] else "C")
        calls[axis] += 1
        if fail_p and axis == "P":
            return "invalid"
        return judge_reply(req)

    monkeypatch.setattr(cli, "native_runtime", lambda *a: nullcontext())
    monkeypatch.setattr(cli, "open_model_chat", fake_chat)
    monkeypatch.setattr(judge, "_send_llm", fake_judge)
    cli.main(argv)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == {"partial_judge": 12}
    assert summary["full"]["10"]["W-G"]["F"]["n"] == 2
    assert summary["patient_facts"]["Dx"]["matched_both_arms"]["n"] == 2
    assert calls == {"full": 6, "facts": 6, "transcribe": 6, "P": 36, "F": 12, "C": 12}
    before = calls.copy()
    cli.main(argv)
    assert calls == before
    fail_p = False
    cli.main(argv + ["--retry-failed"])
    assert calls - before == {"P": 12}
    assert json.loads((output / "summary.json").read_text())["status"] == {"ok": 12}
    assert "private" not in (output / "scores.jsonl").read_text()
    assert (output / "summary.json").stat().st_mode & 0o077 == 0
    assert "*" in (output / ".gitignore").read_text().splitlines()
    assert "base_url" not in (output / "reader_manifest.json").read_text()
    with pytest.raises(ValueError, match="changed"):
        cli.main(argv + ["--reader-model", "different"])


def test_accepts_public_evaluator_export(tmp_path, monkeypatch):
    from previsit.evaluation.api_evaluation import evaluate_episode
    from previsit.evaluation.tests.test_api_evaluation import Simulator, case_row, stub_completion
    from previsit.slime.reward.interaction.rubrics.consultation import consult_question, grpo_conclusion_only

    async def send(messages):
        req = json.loads(messages[-1]["content"])
        if "consultation_requirements" in req:
            return json.dumps({"requirements": [
                {"id": v["id"], "covered": False, "reason": "test", "evidence": []}
                for v in req["consultation_requirements"]
            ]})
        if "diagnosis_gt" not in req.get("references", {}) and "consultation_goal" in req.get("references", {}):
            return json.dumps({"dimensions": {
                k: {"score": 2, "reason": "test"} for k in consult_question.DIMENSIONS
            }})
        return judge_reply(req)

    monkeypatch.setattr(judge, "_send_llm", send)
    row = case_row("开场")
    row["reward_reference"] = {**episode(0, "G")["label"], "consultation_goal": "开场"}
    complete, _ = stub_completion(*[(f"问{i}？", "stop") for i in range(6)], (ANSWER, "stop"))
    sample = asyncio.run(evaluate_episode(
        row, case_index=0, complete=complete, executor=Simulator(),
        reward=grpo_conclusion_only.interaction_reward,
        reward_args=SimpleNamespace(advantage_estimator="grpo"), max_turns=7,
    ))
    assert sample.reward is not None
    path = source(tmp_path / "actual.jsonl", trajectory_record(vars(sample), occurrence=0))
    (history, reference), = protocol.load_trajectories(path).values()
    assert history.opening == "开场" and history.pairs == tuple((f"问{i}？", "一周了。") for i in range(6))
    new = asyncio.run(reader_scoring.score(history, reference, ANSWER))
    original = sample.metadata["simu_turn_reward"]["trajectory_reward"]["components"]["conclusion"]
    assert new["conclusion"] == original


def test_invalid_reader_is_isolated_and_can_retry(tmp_path, monkeypatch):
    _, history, ref = protocol.extract(episode(1, "G"))
    job = protocol.Prefix("case", "G", history, ref)
    path = tmp_path / "cache.json"
    replies = iter([("$conclusion$$question$invalid", "stop"), (ANSWER, "stop")])

    async def complete(_):
        return next(replies)

    async def send(messages):
        return judge_reply(json.loads(messages[1]["content"]))

    monkeypatch.setattr(judge, "_send_llm", send)
    for retry, status in [(False, "invalid_reader"), (False, "invalid_reader"), (True, "ok")]:
        result = asyncio.run(cli._process(job, path, complete, None, retry))
        assert result["status"] == status
        assert (cli._row(job, result)["F"] is None) == (status == "invalid_reader")


def test_deduplicate_identical_inputs_and_reject_dataset_mix(tmp_path):
    row = {**episode(1, "W"), "dataset": "previsit-core"}
    path = source(tmp_path / "history", row)
    args = cli.parse_args(["--baseline", str(path), "--ours", str(path), "--dry-run"])
    groups, stats = cli.plan(args)
    assert len(groups) == stats["reader_inputs"] == 3
    assert all(len(g) == 2 for g in groups.values())
    args.dataset = "MIMIC-IV"
    with pytest.raises(ValueError, match="dataset"):
        cli.plan(args)

"""Compare histories from scored interviews with a fixed reader and the native P/F/C judge."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections import Counter
from contextlib import AsyncExitStack, contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT.parent))

from previsit.evaluation import reader_history as protocol
from previsit.evaluation import reader_metrics, reader_scoring
from previsit.evaluation.api_chat import ChatOptions, open_model_chat
from previsit.evaluation.resume import lock_run
from previsit.interaction.conclusion_marker import parse_conclusion_marker
from previsit.reward.llm_config import SNAPSHOT_ENV, from_proxy_file
from previsit.slime.reward.interaction.rubrics import consultation

NO_AUTH = "_PREVISIT_READER_NO_AUTH"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path, help="standard GRPO scored trajectory JSONL")
    parser.add_argument("--ours", required=True, type=Path, help="turn-weighted GRPO scored trajectory JSONL")
    parser.add_argument("--uniform", type=Path, help="optional Uniform-Matched scored trajectory JSONL")
    parser.add_argument("--dataset", choices=["PreVisit-Core", "MIMIC-IV"], default="PreVisit-Core")
    parser.add_argument("--turns", nargs="+", type=int, choices=[6, 8, 10], default=[6, 8, 10])
    parser.add_argument("--facts", action="store_true", help="also read patient facts at ten exchanges")
    parser.add_argument("--judge-config", type=Path, default=ROOT / "configs/proxy/simulator.local.json",
                        help="JSON with reward_llm settings (also used for the reader by default)")
    parser.add_argument("--reader-preset", choices=["deepseek", "gpt-5.4"], default="deepseek")
    parser.add_argument("--reader-url", help="OpenAI-compatible reader base URL, ending in /v1")
    parser.add_argument("--reader-model", help="override the served model name for the reader")
    parser.add_argument("--reader-key-env", help="name of the variable holding the reader API key")
    parser.add_argument("--output-dir", type=Path, help="private directory for one dataset and reader")
    parser.add_argument("--limit", type=int, help="limit eligible cases, not individual generations")
    parser.add_argument("--concurrency", type=int, default=4, help="maximum prefixes in flight")
    parser.add_argument("--dry-run", action="store_true", help="check inputs and count jobs offline")
    parser.add_argument("--retry-failed", action="store_true", help="retry only missing generations or judge axes")
    args = parser.parse_args(argv)
    args.turns = sorted(set(args.turns))
    if not args.dry_run and not args.output_dir:
        parser.error("--output-dir is required for a live run")
    if args.concurrency < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--concurrency and --limit must be positive")
    if args.facts and (not args.uniform or 10 not in args.turns or args.reader_preset != "deepseek"):
        parser.error("--facts requires --uniform, a ten-turn cutoff and the deepseek preset")
    if args.reader_preset == "gpt-5.4" and not args.reader_model:
        parser.error("set --reader-model for the GPT-5.4 reader")
    if args.reader_url and not args.reader_model:
        parser.error("supply --reader-model with --reader-url")
    return args


def reader_options(args, judge):
    # A separate endpoint never inherits the judge's API key.
    key = args.reader_key_env
    if not key and not args.reader_url and judge.auth == "env":
        key = judge.key_name or "JUDGE_API_KEY"
    if args.reader_preset == "deepseek":
        sampling = {"temperature": 0, "max_tokens": 1024}
        extra = {"chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
    else:
        sampling = {"temperature": 0, "max_completion_tokens": 4096}
        extra = {"reasoning_effort": "none"}
    return ChatOptions(args.reader_model or judge.model, args.reader_url or judge.base_url,
                       key or NO_AUTH, sampling, extra, require_no_reasoning=True)


def plan(args):
    paths = {"G": args.baseline, "W": args.ours}
    if args.uniform:
        paths["U"] = args.uniform
    jobs, sources = protocol.select(paths, args.turns, dataset=args.dataset, facts=args.facts, limit=args.limit)
    groups = {}
    references = {}
    counts = Counter()
    for job in jobs:
        case, policy, n, facts = job.key
        counts[f"{'facts' if facts else 'full'}/{n}/{policy}"] += 1
        # One call per distinct input under the same case reference.
        if case not in references:
            references[case] = protocol.digest(asdict(job.reference))
        key = protocol.digest([case, facts, asdict(job.history), references[case]])
        groups.setdefault(key, []).append(job)
    stats = {
        "dataset": args.dataset, "usable_trajectories": sources, "prefixes": dict(sorted(counts.items())),
        "reader_inputs": len(groups), "transcriptions": sum(group[0].facts for group in groups.values()),
        "judge_axes": 3 * len(groups),
    }
    return groups, stats


def _write(path, text):
    # Generated answers and judge rationales can contain patient information.
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
        out.write(text)
    Path(out.name).replace(path)


def _save(path, data):
    _write(path, protocol.stable(data) + "\n")


def _check_run(args, judge, options):
    manifest = args.output_dir / "reader_manifest.json"
    guard = args.output_dir / ".gitignore"
    ignore = "# Private fixed-reader outputs\n*\n"
    if guard.exists() and guard.read_text(encoding="utf-8") != ignore:
        raise ValueError("choose a dedicated reader output directory without an existing .gitignore")
    identity = {
        "version": 1, "dataset": args.dataset, "reader_model": options.model,
        "reader_preset": args.reader_preset, "reader_config_sha256": protocol.digest(asdict(options)),
        "judge_model": judge.model, "judge_config_sha256": judge.fingerprint(),
        "prompts_sha256": protocol.digest([protocol.SYSTEM, protocol.FINAL, protocol.TRANSCRIBE]),
        "rubric_sha256": protocol.digest(consultation.configuration()),
    }
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != identity:
            raise ValueError("reader, judge, prompts or dataset changed. Choose a new output directory")
    elif any(p.name not in {".writer", ".gitignore"} for p in args.output_dir.iterdir()):
        raise ValueError("use a dedicated empty directory for fixed-reader results")
    if not guard.exists():
        _write(guard, ignore)
    if not manifest.exists():
        _save(manifest, identity)


async def _read(history, complete, *, attempts=1):
    for _ in range(attempts):
        text, finish = await complete(protocol.reader_messages(history))
        marker = parse_conclusion_marker(text)
        if (finish == "stop" and marker["action"] == "conclusion" and not marker["error"]
                and not re.search(r"</?think>", text, re.I)):
            return text
    return None


async def _transcribe(history, complete):
    for _ in range(3):
        text, finish = await complete(protocol.transcription_messages(history))
        if finish == "stop":
            try:
                return protocol.patient_history(history.opening, text)
            except ValueError:
                continue
    return None


async def _process(job, path, read, transcribe, retry):
    cached = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if cached.get("status") == "ok" or (cached.get("status") and not retry):
        return cached
    history = job.history
    if job.facts:
        if "statements" not in cached:
            facts = await _transcribe(history, transcribe)
            if facts is None:
                _save(path, {"status": "invalid_transcription"})
                return {"status": "invalid_transcription"}
            cached = {"statements": facts.opening}
            _save(path, cached)
        history = protocol.History(cached["statements"], ())
    if "answer" not in cached:
        answer = await _read(history, read, attempts=3 if job.facts else 1)
        if answer is None:
            cached["status"] = "invalid_reader"
            _save(path, cached)
            return cached
        cached = {**cached, "answer": answer}
        cached.pop("status", None)
        _save(path, cached)
    previous = cached.get("judgment", {}).get("assessments")
    try:
        result = await reader_scoring.score(history, job.reference, cached["answer"], previous)
    except reader_scoring.InvalidReaderConclusion:
        cached.pop("answer")
        cached["status"] = "invalid_reader"
        _save(path, cached)
        return cached
    complete = all(v["judge_status"] == "ok" for v in result["assessments"].values())
    cached.update(status="ok" if complete else "partial_judge", judgment=result)
    _save(path, cached)
    return cached


def _row(job, record):
    q, a = protocol.lengths(job.history)
    case, policy, turns, facts = job.key
    row = dict(case=case, policy=policy, turns=turns, mode="facts" if facts else "full",
               question_chars=q, reply_chars=a, status=record["status"], P=None, F=None, C=None, Dx=None)
    if "judgment" in record:
        row.update(reader_scoring.metrics(record["judgment"]))
        axes = record["judgment"]["assessments"]
        row["judge_status"] = {k: v["judge_status"] for k, v in axes.items()}
        row["evidence_quote_mismatches"] = axes["F"]["details"].get("evidence_quote_mismatches", {})
    return row


async def evaluate(args, groups, stats, options):
    cache = args.output_dir / "checkpoints"
    cache.mkdir(mode=0o700, exist_ok=True)
    pending = iter(groups.items())
    rows = []
    done = 0
    async with AsyncExitStack() as stack:
        read = await stack.enter_async_context(open_model_chat("openai", options))
        transcribe = None
        if args.facts:
            opts = replace(options, sampling={"temperature": 0, "max_tokens": 2048})
            transcribe = await stack.enter_async_context(open_model_chat("openai", opts))

        async def worker():
            nonlocal done
            for key, jobs in pending:
                result = await _process(jobs[0], cache / f"{key}.json", read, transcribe, args.retry_failed)
                rows.extend(_row(job, result) for job in jobs)
                done += 1
                if done % 50 == 0 or done == len(groups):
                    print(f"Processed {done}/{len(groups)} reader inputs", file=sys.stderr, flush=True)

        async with asyncio.TaskGroup() as tasks:
            for _ in range(min(args.concurrency, len(groups))):
                tasks.create_task(worker())

    rows.sort(key=lambda r: (r["case"], r["turns"], r["mode"], r["policy"]))
    controls = ["G", "U"] if args.uniform else ["G"]
    report = reader_metrics.summarize(rows, args.turns, controls, args.facts)
    report.update(plan=stats, reader=options.model, status=dict(Counter(r["status"] for r in rows)))
    _write(args.output_dir / "scores.jsonl", "".join(protocol.stable(r) + "\n" for r in rows))
    _save(args.output_dir / "summary.json", report)
    return report


@contextmanager
def native_runtime(judge, options):
    import ray

    for name in (options.api_key_env, (judge.key_name or "JUDGE_API_KEY") if judge.auth == "env" else None):
        if name and name != NO_AUTH and not os.getenv(name):
            raise ValueError(f"missing key environment variable {name}")
    settings = {SNAPSHOT_ENV: judge.snapshot(), NO_AUTH: "unused",
                "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT.parent), os.getenv("PYTHONPATH"))))}
    previous = {k: os.getenv(k) for k in settings}
    started = not ray.is_initialized()
    try:
        os.environ.update(settings)
        if started:
            ray.init(address="local", num_gpus=0, include_dashboard=False, log_to_driver=False)
        yield
    finally:
        if started:
            ray.shutdown()
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def main(argv=None):
    args = parse_args(argv)
    groups, stats = plan(args)
    print(json.dumps(stats, indent=2), flush=True)
    if args.dry_run:
        return
    judge = from_proxy_file(args.judge_config)
    if judge is None:
        raise ValueError("--judge-config must contain reward_llm")
    options = reader_options(args, judge)
    with lock_run(args.output_dir):
        _check_run(args, judge, options)
        with native_runtime(judge, options):
            report = asyncio.run(evaluate(args, groups, stats, options))
    print(json.dumps(report["full"], indent=2))
    print(f"Results saved to {args.output_dir / 'summary.json'}")
    if not any(item["n"] for cutoff in report["full"].values()
               for comparison in cutoff.values() for item in comparison.values()):
        raise ValueError("no valid paired scores. Check the reader and judge settings and retry failed calls")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))

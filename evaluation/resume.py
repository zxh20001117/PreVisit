"""Run identity and recovery for saved standalone evaluation episodes."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from previsit.reward.llm_config import SNAPSHOT_ENV
from previsit.slime.reward.interaction.judge import JudgeResult
from previsit.slime.reward.interaction.reporting import audit_record
from previsit.slime.reward.interaction.routing import REWARD_METADATA_KEY

SERVICE_CONFIG_ENV = "PREVISIT_EVAL_SERVICE_CONFIG_SHA256"


@contextmanager
def lock_run(output_dir: Path):
    """Keep one evaluator writing a run, with lock release on process exit."""
    output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = output_dir / ".writer"
    if not lock.exists():
        try:
            lock.open("xb").close()
        except FileExistsError:
            pass
    with lock.open("rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise FileExistsError(f"an evaluator is writing to {output_dir}") from exc
        yield


def _file_identity(path):
    if path is None:
        return None
    with path.open("rb") as source:
        return [str(path.resolve()), hashlib.file_digest(source, "sha256").hexdigest()]


def run_fingerprint(args, sampling):
    inputs = {
        "dataset": _file_identity(args.dataset),
        "system_prompt": _file_identity(args.system_prompt),
        "reward_hook": args.reward_hook,
        "reward_config": _file_identity(args.reward_config),
        "judge": json.loads(
            getattr(args, "original_judge_snapshot", os.environ.get(SNAPSHOT_ENV, "null"))
        ),
        "services": os.environ.get(SERVICE_CONFIG_ENV),
        "chat_provider": args.chat_provider,
        "base_url": args.base_url,
        "model": args.model,
        "sampling": sampling,
        "extra_body": args.extra_body,
        "max_turns": args.max_turns,
    }
    encoded = json.dumps(inputs, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _write_atomic(path: Path, lines) -> None:
    pending = path.with_suffix(path.suffix + ".tmp")
    try:
        with pending.open("w", encoding="utf-8") as output:
            output.writelines(lines)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _restore_samples(path: Path, case_count: int):
    samples = {}
    if not path.exists():
        return samples
    partial_offset = None
    with path.open("rb") as source:
        line_number = 0
        while raw := source.readline():
            line_number += 1
            if not raw.endswith(b"\n"):
                # Every committed row ends in a newline. An interrupted final row can be rerun.
                partial_offset = source.tell() - len(raw)
                break
            try:
                row = json.loads(raw)
                index = row["sample_index"]
                if type(index) is not int or not 0 <= index < case_count:
                    raise ValueError(
                        "sample index outside the requested dataset prefix"
                    )
                if index in samples:
                    raise ValueError("duplicate sample index")
                metadata = {
                    **row["extra_info"],
                    "source_prompt": row["prompt"],
                    "toolcall_trajectory": {
                        **row["trajectory_info"],
                        "messages": row["messages"],
                    },
                }
                samples[index] = SimpleNamespace(
                    index=index,
                    group_index=row["group_index"],
                    prompt=row["prompt"],
                    metadata=metadata,
                    label=row["label"],
                    response=row["response"],
                    status=row["status"],
                    reward=row["reward"],
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"cannot resume from {path.name} line {line_number}: {exc}"
                ) from exc
    if partial_offset is not None:
        tail_repair = path.with_suffix(".jsonl.tmp")
        try:
            with path.open("rb") as source, tail_repair.open("wb") as output:
                remaining = partial_offset
                while remaining:
                    block = source.read(min(1 << 20, remaining))
                    if not block:
                        raise OSError("trajectory changed during tail recovery")
                    output.write(block)
                    remaining -= len(block)
            tail_repair.replace(path)
        finally:
            tail_repair.unlink(missing_ok=True)
    return samples


def prepare_resume(output_dir: Path, fingerprint: str, case_count: int):
    output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    manifest = output_dir / "run_manifest.json"
    trajectory = output_dir / "trajectory" / "0.jsonl"
    expected = {
        "format": 1,
        "run_id": output_dir.name,
        "input_fingerprint": fingerprint,
    }
    if manifest.exists():
        if json.loads(manifest.read_bytes()) != expected:
            raise ValueError(
                "run inputs changed; use a new run ID or restore the original config"
            )
    else:
        allowed = {".launch", ".writer", "service_logs", "run_manifest.json.tmp"}
        if any(path.name not in allowed for path in output_dir.iterdir()):
            raise ValueError("existing results have no run manifest; use a new run ID")
        _write_atomic(manifest, [json.dumps(expected, indent=2) + "\n"])

    samples = _restore_samples(trajectory, case_count)
    if apply_pending_replacements(output_dir):
        samples = _restore_samples(trajectory, case_count)

    # Each trajectory embeds its score. Rebuild the derived audit in case the
    # previous process stopped between writing the trajectory and the audit.
    rebuild_audit(output_dir, samples.values())
    return samples


def rebuild_audit(output_dir: Path, samples) -> None:
    audit = output_dir / "reward_metrics" / "0.jsonl"
    audit.parent.mkdir(exist_ok=True)
    _write_atomic(
        audit,
        (
            json.dumps(
                audit_record(sample, rollout_id=0, step=0),
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
            for sample in samples
            if REWARD_METADATA_KEY in sample.metadata
        ),
    )


def pending_replacements_path(output_dir: Path) -> Path:
    return output_dir / "trajectory" / ".pending_replacements.jsonl"


class CheckpointWriteError(OSError):
    """A checkpoint failure must stop evaluation instead of losing a Judge result."""


def write_checkpoint_record(stream, row) -> None:
    try:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    except (OSError, TypeError, ValueError) as exc:
        raise CheckpointWriteError("could not persist evaluation checkpoint") from exc


class JudgeCheckpoints(dict):
    def __init__(self, stream, index, saved):
        super().__init__(saved)
        self.stream = stream
        self.index = index

    def __setitem__(self, key, value):
        write_checkpoint_record(
            self.stream,
            {"checkpoint_kind": "judge", "sample_index": self.index,
             "key": key, "result": asdict(value)},
        )
        super().__setitem__(key, value)


def _checkpoint_rows(path):
    if path.exists():
        with path.open("rb") as stream:
            for raw in stream:
                if not raw.endswith(b"\n"):
                    break
                row = json.loads(raw)
                if type(row.get("sample_index")) is not int:
                    raise ValueError("invalid case in evaluation checkpoint")
                yield row, raw.decode("utf-8")


def load_judge_checkpoints(output_dir: Path):
    results = {}
    for row, _ in _checkpoint_rows(pending_replacements_path(output_dir)):
        if row.get("checkpoint_kind") == "judge":
            results.setdefault(row["sample_index"], {})[row["key"]] = JudgeResult(
                **row["result"]
            )
    return results


def apply_pending_replacements(output_dir: Path) -> bool:
    checkpoint = pending_replacements_path(output_dir)
    if not checkpoint.exists():
        return False
    replacements = {}
    rollouts = set()
    parts = {}
    for row, raw in _checkpoint_rows(checkpoint):
        index = row["sample_index"]
        kind = row.get("checkpoint_kind")
        if kind == "judge":
            parts.setdefault(index, {})[row["key"]] = raw
        elif kind == "rollout":
            # A successful reroll replaces an older generation failure and its state.
            row.pop("checkpoint_kind")
            replacements[index] = json.dumps(row, ensure_ascii=False) + "\n"
            rollouts.add(index)
            parts.pop(index, None)
        elif kind is None:
            replacements[index] = raw
            rollouts.discard(index)
            if row["reward"] is not None:
                parts.pop(index, None)
        else:
            raise ValueError(f"unknown checkpoint record type: {kind}")
    if replacements:
        (output_dir / "summary.json").unlink(missing_ok=True)
        _replace_unscored_trajectories(
            output_dir / "trajectory/0.jsonl", replacements, rollouts
        )
    if parts:
        _write_atomic(checkpoint, (line for case in parts.values() for line in case.values()))
    else:
        checkpoint.unlink()
    return bool(replacements)


def _replace_unscored_trajectories(
    trajectory: Path, replacements: dict[int, str], rollouts: set[int]
) -> None:
    """Keep one row per case and permit replay after the atomic publish."""
    remaining = replacements.copy()

    def merged_rows():
        with trajectory.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                index = row["sample_index"]
                replacement = remaining.pop(index, line)
                if row["reward"] is not None and replacement != line:
                    if index not in rollouts:
                        raise ValueError(f"refusing to replace a scored case ({index})")
                    replacement = line
                yield replacement
        if remaining:
            raise ValueError("retry result has no matching saved case")

    _write_atomic(trajectory, merged_rows())

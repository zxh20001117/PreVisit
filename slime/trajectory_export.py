"""Read-only JSONL export of recorded PreVisit interactions, independent of RM."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
_RUNTIME_KEYS = {"source_prompt", "toolcall_trajectory", "messages"}


def trajectory_record(sample: Mapping[str, Any], occurrence: int) -> dict | None:
    """Serialize a single PreVisit sample in the shared trajectory format."""
    metadata = sample.get("metadata") or {}
    trajectory = metadata.get("toolcall_trajectory")
    if not isinstance(trajectory, dict) or "messages" not in trajectory:
        return None
    status = sample.get("status")
    return {
        "sample_index": sample.get("index"),
        "sample_occurrence": occurrence,
        "group_index": sample.get("group_index"),
        "status": getattr(status, "value", status),
        "label": sample.get("label"),
        "prompt": metadata.get("source_prompt", sample.get("prompt")),
        "response": sample.get("response", ""),
        "reward": sample.get("reward"),
        "extra_info": {k: v for k, v in metadata.items() if k not in _RUNTIME_KEYS},
        "messages": trajectory["messages"],
        "stop_reason": trajectory.get("stop_reason"),
        "trajectory_info": {k: v for k, v in trajectory.items() if k != "messages"},
    }


def write_trajectories(
    samples: Sequence[Mapping[str, Any]],
    output_path: Path,
    *,
    datasets: Sequence[str] | None = None,
) -> int:
    """Share one format between live logging and trusted offline .pt conversion."""
    if datasets is not None and len(datasets) != len(samples):
        raise ValueError("trajectory dataset names must align with samples")
    occurrences: defaultdict[Any, int] = defaultdict(int)
    keyed_rows = []
    for sample in samples:
        index = sample.get("index")
        occurrence = occurrences[index]
        occurrences[index] += 1
        keyed_rows.append(((index, occurrence), trajectory_record(sample, occurrence)))
    if not any(row is not None for _, row in keyed_rows):
        return 0

    # Native Miles may already have exported non-PreVisit siblings and removed
    # their metadata.messages. Preserve those rows in a mixed batch.
    native_rows = {}
    if output_path.is_file() and any(row is None for _, row in keyed_rows):
        with output_path.open(encoding="utf-8") as existing:
            for line in existing:
                row = json.loads(line)
                native_rows[(row["sample_index"], row["sample_occurrence"])] = row
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as output:
        for index, (key, record) in enumerate(keyed_rows):
            row = record if record is not None else native_rows.get(key)
            if row is None:
                continue
            if datasets is not None:
                row = {**row, "dataset": datasets[index]}
            output.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            count += 1
    logger.info("Saved %d PreVisit/native trajectories to %s", count, output_path)
    return count


def save_trajectory_data(
    args, samples, rollout_id, *, evaluation: bool = False, datasets=None
) -> int:
    """Export at the logging boundary without touching Sample or Miles .pt writes."""
    template = getattr(args, "save_debug_trajectory_data", None)
    if template is None:
        return 0
    identifier = ("eval_" if evaluation else "") + str(rollout_id)
    path = Path(template.format(rollout_id=identifier))
    return write_trajectories(
        [vars(sample) for sample in samples], path, datasets=datasets
    )

"""Select matched consultation prefixes and construct the reader's public input."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from previsit.interaction.conclusion_marker import parse_conclusion_marker
from previsit.interaction.response_marker import strip_response_markers, visible_assistant_content
from previsit.slime.reward.interaction.rubrics.consultation import _rubric, route_gt
from previsit.slime.user_simulator import simulator_payload, state_scene

PROMPTS = Path(__file__).resolve().parents[1] / "configs" / "prompts"
SYSTEM = (PROMPTS / "fixed_reader_system.txt").read_text(encoding="utf-8")
FINAL = (PROMPTS / "fixed_reader_final_user.txt").read_text(encoding="utf-8")
TRANSCRIBE = (PROMPTS / "patient_facts_transcription.txt").read_text(encoding="utf-8")
Pair = tuple[str, str]


def stable(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value) -> str:
    return hashlib.sha256(stable(value).encode()).hexdigest()


@dataclass(frozen=True)
class History:
    opening: str
    pairs: tuple[Pair, ...]


@dataclass(frozen=True)
class Reference:
    label: dict
    initialization: dict
    extra: dict
    case_id: str | None = None


@dataclass(frozen=True)
class Prefix:
    case: str
    policy: str
    history: History
    reference: Reference
    facts: bool = False

    @property
    def key(self):
        return self.case, self.policy, len(self.history.pairs), self.facts


def _pairs(messages, turns):
    asks = {turn["turn_index"] for turn in turns if turn.get("route") == "consult_question"}
    pending = None
    for event in messages:
        index, text = event["turn_index"], event["content"]
        if event["role"] == "assistant":
            question = event.get("visible_content")
            if not isinstance(question, str):
                question = visible_assistant_content(event.get("parsed_content") or text)
            if parse_conclusion_marker(question)["action"] == "conclusion" or "$conclusion$" in text.lower():
                break
            pending = None
            if index in asks and question.strip():
                if re.search(r"</?(think|thinking|reasoning)\b", question, re.I):
                    raise ValueError("reasoning in visible question")
                pending = index, question
        elif (event["role"] == "user" and event.get("inserted")
              and pending is not None and pending[0] == index):
            if event.get("success") is not False and text.strip():
                yield pending[1], text
            pending = None


def extract(row):
    opening = [m for m in row["prompt"] if m["role"] in ("user", "assistant")]
    if len(opening) != 1 or opening[0]["role"] != "user":
        raise ValueError("expected one patient opening")
    text = opening[0]["content"]
    label = row["label"]
    if not isinstance(text, str) or not text.strip() or not isinstance(label, dict) or not label.get("route_gt"):
        raise ValueError("missing opening or private diagnosis reference")
    # Validate the actual judge contract before sending any history to the reader.
    reference = SimpleNamespace(rollout=SimpleNamespace(label=label))
    route_gt.reference(reference)
    _rubric.consultation_requirements(reference)
    _rubric.consultation_goal(reference)
    normalized = "".join(c.lower() for c in text if c.isalnum())
    key = digest([[("user", normalized)], label])
    info = row["extra_info"]
    turns = (info.get("simu_turn_reward") or {}).get("turns")
    if not isinstance(turns, list) or not turns:
        raise ValueError("expected a scored trajectory with turn routes, run the end-to-end judge first")
    initial = row["trajectory_info"]["initialization"]
    state = simulator_payload(initial["raw_response"])
    if state.get("init_query") != text or state_scene(state) != "consult":
        raise ValueError("opening or scene disagrees with simulator initialization")
    if not state.get("vignette"):
        raise ValueError("missing patient record for the consultation judge")
    extra = {k: info[k] for k in ("patient_record", "patient_context", "simulator_reference") if k in info}
    case_id = digest(info["case_id"]) if info.get("case_id") is not None else None
    return key, History(text, tuple(_pairs(row["messages"], turns))), Reference(label, initial, extra, case_id)


def load_trajectories(path: Path, dataset=None):
    cases = {}
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                name = str(row.get("dataset", "")).lower()
                if dataset and name in {"previsit-core", "mimic-iv"} and name != dataset.lower():
                    raise ValueError("trajectory dataset differs from --dataset")
                if row["status"] not in ("completed", "truncated"):
                    continue
                key, history, ref = extract(row)
                if key in cases or (ref.case_id is not None and ref.case_id in seen):
                    raise ValueError("multiple trajectories for one case and policy")
                seen.add(ref.case_id)
                cases[key] = history, ref
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{path.name}, line {line_number}: {exc}") from exc
    return cases


def select(paths, turns, *, dataset="PreVisit-Core", facts=False, limit=None):
    """Pair W separately with each control. Each W prefix needs only one read."""
    pools = {p: load_trajectories(path, dataset) for p, path in paths.items()}
    selected = []
    counts = {p: len(pool) for p, pool in pools.items()}
    matched = 0
    for case, (anchor, ref) in sorted(pools["W"].items()):
        histories = {"W": anchor}
        for p, pool in pools.items():
            if p == "W" or case not in pool:
                continue
            other, other_ref = pool[case]
            if ref.case_id is not None and other_ref.case_id is not None and ref.case_id != other_ref.case_id:
                raise ValueError("matched opening and label have different case identifiers")
            if other.opening != anchor.opening:
                raise ValueError("matched case has different verbatim openings")
            states = [simulator_payload(r.initialization["raw_response"]) for r in (ref, other_ref)]
            if states[0]["vignette"] != states[1]["vignette"]:
                raise ValueError("matched case has different patient records")
            histories[p] = other
        if len(histories) < 2:
            continue
        before = len(selected)
        # The experiment's fixed salt and truncation determine bootstrap case order.
        case_key = digest(["T04", dataset, case])[:24]
        for n in turns:
            reached = {p: h for p, h in histories.items() if len(h.pairs) >= n}
            if "W" not in reached or len(reached) < 2:
                continue
            for p, h in reached.items():
                history = History(h.opening, h.pairs[:n])
                selected.append(Prefix(case_key, p, history, ref))
                if facts and n == 10 and len(reached) == 3:
                    selected.append(Prefix(case_key, p, history, ref, facts=True))
        if len(selected) > before:
            matched += 1
            if matched == limit:
                break
    if not selected:
        raise ValueError("no matched cases reach the requested cutoffs")
    return selected, counts


def reader_messages(history: History):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": history.opening}]
    for question, reply in history.pairs:
        messages.append({"role": "assistant", "content": question})
        messages.append({"role": "user", "content": reply})
    return [*messages, {"role": "user", "content": FINAL}]


def transcription_messages(history: History):
    if len(history.pairs) != 10:
        raise ValueError("transcription requires ten complete exchanges")
    numbered = [[i, q, a] for i, (q, a) in enumerate(history.pairs, 1)]
    return [
        {"role": "system", "content": TRANSCRIBE},
        {"role": "user", "content": stable({"opening": history.opening, "pairs": numbered})},
    ]


def patient_history(opening: str, response: str) -> History:
    facts = json.loads(response.strip().strip(chr(96)).removeprefix("json").strip())
    keys = list(map(str, range(1, 11)))
    if not isinstance(facts, dict) or set(facts) != set(keys):
        raise ValueError("expected ten numbered patient statements")
    if any(not isinstance(v, str) or len(v) >= 800 or
           re.search(r"\$conclusion\$|</?think>|医生问|医生认为|医生建议", v, re.I) for v in facts.values()):
        raise ValueError("invalid patient statement")
    lines = [facts[k].strip() for k in keys if facts[k].strip()]
    if not lines:
        raise ValueError("empty patient history")
    return History(opening + "\n\n" + "\n".join(lines), ())


def lengths(history: History):
    def count(s):
        return len("".join(strip_response_markers(s).split()))

    return (sum(count(q) for q, _ in history.pairs), sum(count(a) for _, a in history.pairs))

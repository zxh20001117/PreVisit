"""Sample an episode and generate its opening through the patient LLM."""

import asyncio
import json
import random
from copy import deepcopy
from pathlib import Path

from patient_simulator.behavior.topic_generating import sample_opening
from patient_simulator.behavior.realism import attach_realism
from patient_simulator.behavior.style_reference import sample_style_reference
from patient_simulator.behavior.agenda import attach_agenda
from patient_simulator.behavior.user_simulator import (
    PatientReplyError,
    generate_turn_response,
)
from patient_simulator.config import get_settings
from patient_simulator.configuration import load_configuration
from patient_simulator.dialogue_samples import sample_dialogue
from patient_simulator.llm import (
    ChatModel,
    EpisodeModel,
    ModelGatewayError,
    OpenAICompatibleChatModel,
)
from patient_simulator.prompt_builder import build_agent_messages
from patient_simulator.sampling import sample_user_settings
from patient_simulator.state import (
    STATE_VERSION,
    InitializationRequest,
    RandomState,
    StateInfo,
)

RECORD_FIELDS = ("主诉", "现病史", "既往史", "个人史", "婚育史", "家族史", "查体")


def _record_vignette(record: dict, line_number: int) -> str:
    """Convert known clinical fields without serializing arbitrary source data."""
    vignette = record.get("vignette")
    if vignette is not None:
        if not isinstance(vignette, str) or not vignette.strip():
            raise ValueError(f"Invalid vignette in records file at line {line_number}")
        return vignette.strip()
    sections = []
    for field in RECORD_FIELDS:
        value = record.get(field)
        if value is None or value == "":
            continue
        if not isinstance(value, str):
            raise ValueError(f"Invalid clinical field in records file at line {line_number}")
        if value.strip():
            sections.append(f"【{field}】\n{value.strip()}")
    if not sections:
        raise ValueError(f"No usable clinical text in records file at line {line_number}")
    return "\n\n".join(sections)


def _read_records(path: str | Path):
    """Validate every record, preserving its original source line."""
    try:
        with Path(path).open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except (ValueError, TypeError):
                    raise ValueError(f"Invalid JSON in records file at line {line_number}") from None
                if not isinstance(record, dict):
                    raise ValueError(f"Records file must contain objects at line {line_number}")
                vignette = _record_vignette(record, line_number)
                chief_complaint = record.get("主诉")
                if chief_complaint is not None and not isinstance(chief_complaint, str):
                    raise ValueError(f"Invalid chief complaint in records file at line {line_number}")
                case_id = record.get("id")
                if case_id is not None:
                    if isinstance(case_id, bool) or not isinstance(case_id, (str, int)):
                        raise ValueError(f"Invalid case id in records file at line {line_number}")
                    case_id = str(case_id)
                yield vignette, case_id, line_number, chief_complaint
    except (OSError, UnicodeError):
        raise ValueError("Cannot read the patient records file") from None


def sample_record(
    path: str | Path, rng: random.Random,
) -> tuple[str, str | None, int, str | None]:
    """Uniform reservoir sampling with O(1) additional memory."""
    selected = None
    for count, record in enumerate(_read_records(path), start=1):
        if rng.randrange(count) == 0:
            selected = record
    if selected is None:
        raise ValueError("Patient records file contains no usable records")
    return selected


def _new_seed() -> int:
    return random.SystemRandom().getrandbits(64)


async def init(
    request: InitializationRequest | None = None,
    *,
    model: ChatModel | None = None,
    trace_id: str | None = None,
    rpc_id: str | None = None,
) -> dict:
    """Generate a patient opening with the same factual/style context as later turns.

    Read YAML once, resolve per-episode choices and embed the complete configuration
    in state_info. Both opening modes call the model; no fixed-text fallback exists.
    """
    request = InitializationRequest() if request is None else InitializationRequest.model_validate(request.model_dump())
    config = await asyncio.to_thread(load_configuration, request.config_path)
    if request.record_path is not None:
        config.data.records = str(Path(request.record_path).expanduser().resolve())
    if request.dialogue_samples_path is not None:
        config.data.dialogue_samples = str(Path(request.dialogue_samples_path).expanduser().resolve())
    seed = config.seed if config.seed is not None else _new_seed()
    sampled = sample_user_settings(seed, config)
    vignette, case_id, record_line, chief_complaint = await asyncio.to_thread(
        sample_record,
        config.data.records, random.Random(f"patient-simulator:v{STATE_VERSION}:record:{seed}"),
    )
    record_source = config.data.records
    dialogue_sample = await asyncio.to_thread(
        sample_dialogue,
        config.data.dialogue_samples, random.Random(f"patient-simulator:v{STATE_VERSION}:dialogue:{seed}"),
    )
    config = sampled["config"]
    rng = random.Random(seed)
    in_consult, flags = sample_opening(config, rng)
    initial_rng_state = RandomState.from_rng(rng)
    attach_realism(config, seed, 1, flags, opening=True, profile=sampled["patient_profile"])
    attach_agenda(config, seed, 1, flags)
    reference = sample_style_reference(config, seed, 1, sampled["patient_profile"], dialogue_sample.patient_messages,
                                      flags=flags)
    if reference is not None:
        flags["style_reference"] = reference
    context = build_agent_messages(
        agent_utterance="（对方尚未发言，这是患者主动开场。）",
        patient_record=vignette, dialogue_history=[],
        patient_profile=sampled["patient_profile"],
        patient_knowledge=sampled["patient_knowledge"],
        response_style=sampled["response_style"],
        dialogue_sample=dialogue_sample.patient_messages, style_reference=reference,
    )
    client = EpisodeModel(
        model if model is not None else OpenAICompatibleChatModel(get_settings()),
        config.generation, trace_id, rpc_id,
    )
    try:
        _, response = await generate_turn_response(client, context, config, flags, opening=True,
                                                   profile=sampled["patient_profile"])
    except ModelGatewayError:
        raise
    except PatientReplyError as exc:
        raise ModelGatewayError(f"patient opening rejected: {exc}") from exc
    except RuntimeError as exc:
        raise ModelGatewayError("patient opening model request failed") from exc
    state = StateInfo(
        version=STATE_VERSION, seed=seed, config=config, initial_rng_state=initial_rng_state,
        init_query=response, vignette=vignette, chief_complaint=chief_complaint,
        case_id=case_id, record_source=record_source, record_line=record_line,
        patient_profile=sampled["patient_profile"], patient_knowledge=sampled["patient_knowledge"],
        response_style=sampled["response_style"], dialogue_sample=dialogue_sample,
        initial_flags=deepcopy(flags),
        turn_state={
            "turn_index": 1, "rng_state": initial_rng_state.model_dump(),
            "in_consult_mode": in_consult, "flags": deepcopy(flags),
            "terminated": False, "is_initial": True, "original_response": response,
            "consecutive_refusals": 0, "has_completed_consult": False,
        },
    )
    return state.model_dump(mode="json")

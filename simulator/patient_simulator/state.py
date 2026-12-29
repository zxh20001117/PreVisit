"""Caller-owned state with a single consult-mode flag."""

import random
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    field_validator,
    model_serializer,
    model_validator,
)

from patient_simulator.configuration import BehaviorConfig, WeightedChoice

# Serialized patient state and its deterministic sampling namespace.
STATE_VERSION = 8
JsonObject = dict[str, Any]
FlexibleContext = str | JsonObject
DEFAULT_RECORD_PATH = "data/record.jsonl"
DEFAULT_DIALOGUE_SAMPLES_PATH = "data/dialogue_samples.jsonl"


class StateModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ConversationMessage(StateModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def validate_content(cls, value):
        if not value.strip():
            raise ValueError("dialogue content must not be blank")
        return value


class RandomState(StateModel):
    version: Literal[3] = 3
    values: list[Annotated[int, Field(ge=0, le=2**32 - 1, strict=True)]] = Field(
        min_length=625, max_length=625,
    )
    gaussian: float | None = Field(default=None, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_index(self):
        if self.values[-1] > 624:
            raise ValueError("random state index must be between 0 and 624")
        return self

    @classmethod
    def from_rng(cls, rng):
        version, values, gaussian = rng.getstate()
        return cls(version=version, values=list(values), gaussian=gaussian)

    def to_rng(self):
        rng = random.Random(0)
        rng.setstate((self.version, tuple(self.values), self.gaussian))
        return rng


class InitializationRequest(StateModel):
    """YAML selection and optional data-path overrides (relative to caller cwd)."""

    config_path: str | None = None
    record_path: str | None = None
    dialogue_samples_path: str | None = None

    @field_validator("config_path", "record_path", "dialogue_samples_path")
    @classmethod
    def validate_nonblank(cls, value):
        if value is not None and not value.strip():
            raise ValueError("configuration and data source paths must not be blank")
        return value


class DialogueSample(StateModel):
    source: str = Field(min_length=1)
    line: int = Field(ge=1, strict=True)
    patient_messages: list[Annotated[str, Field(min_length=1)]] = Field(min_length=1)

    @field_validator("patient_messages")
    @classmethod
    def validate_messages(cls, values):
        if any(not value.strip() for value in values):
            raise ValueError("dialogue sample messages must not be blank")
        return values


class TurnState(StateModel):
    turn_index: int = Field(ge=1, le=50, strict=True)
    rng_state: RandomState
    in_consult_mode: bool = Field(strict=True)
    flags: JsonObject
    terminated: bool = Field(strict=True)
    is_initial: bool = Field(strict=True)
    original_response: str | None
    consecutive_refusals: int = Field(ge=0, le=49, strict=True)
    has_completed_consult: bool = Field(strict=True)


CaseSection = Literal["人物与背景", "症状与表现", "药物与处理", "就医事件", "查体、测量与检查", "诊断判断"]
FragmentNumber = Annotated[int, Field(ge=1, strict=True)]


class SimulatorReference(StateModel):
    """Select original chart fragments using one-based numbers within each section."""

    sections: dict[CaseSection, list[Annotated[str, Field(min_length=1)]]]
    include: dict[CaseSection, list[FragmentNumber]]

    @model_validator(mode="after")
    def validate_selection(self):
        for section, numbers in self.include.items():
            fragments = self.sections.get(section)
            if fragments is None or any(number > len(fragments) for number in numbers):
                raise ValueError(f"simulator_reference.include contains an invalid selection for {section}")
            if len(set(numbers)) != len(numbers):
                raise ValueError(f"simulator_reference.include contains duplicate fragments for {section}")
        return self

    def render_vignette(self, *, chief_complaint: str | None = None) -> str:
        complaint = (chief_complaint or "").strip()
        blocks = [f"【本次主诉】\n{chief_complaint}"] if complaint else []
        for section, fragments in self.sections.items():
            visible = [
                fragments[number - 1]
                for number in sorted(self.include.get(section, []))
                if not complaint or fragments[number - 1].strip() != complaint
            ]
            if visible:
                blocks.append(f"【{section}】\n" + "\n".join(visible))
        return "\n\n".join(blocks) if blocks else "没有额外可参考的病历信息，以已发生的对话为准。"


class StateInfo(StateModel):
    """Only turn_state changes. The resolved YAML, facts and style are fixed."""

    version: Literal[8]
    seed: StrictInt
    initial_rng_state: RandomState
    config: BehaviorConfig
    init_query: str = Field(min_length=1)
    vignette: str = Field(min_length=1)
    simulator_reference: SimulatorReference | None = None
    chief_complaint: str | None
    case_id: str | None
    record_source: str
    record_line: int = Field(ge=1, strict=True)
    patient_profile: FlexibleContext
    patient_knowledge: FlexibleContext
    response_style: str
    dialogue_sample: DialogueSample
    initial_flags: JsonObject
    turn_state: TurnState

    @model_serializer(mode="wrap")
    def serialize_state(self, handler):
        state = handler(self)
        if self.simulator_reference is None:
            state.pop("simulator_reference", None)
        return state

    @field_validator("vignette", "init_query")
    @classmethod
    def validate_text(cls, value):
        if not value.strip():
            raise ValueError("vignette and init_query must not be blank")
        return value

    @model_validator(mode="after")
    def validate_episode(self):
        from patient_simulator.behavior.topic_generating import sample_opening
        from patient_simulator.behavior.realism import attach_realism
        from patient_simulator.behavior.style_reference import sample_style_reference
        from patient_simulator.behavior.agenda import attach_agenda

        if isinstance(self.patient_profile, dict) and "preparation" in self.patient_profile:
            raise ValueError("Expected a standard patient profile, not an annotated profile")
        if "simulator_reference" in self.model_fields_set and (
            self.simulator_reference is None or self.config.behavior.response_mode != "answer_only"
        ):
            raise ValueError("simulator_reference must be an object and requires answer_only")

        if any(isinstance(getattr(self.config.consult, name), WeightedChoice) for name in (
            "initial_probability", "start_probability", "after_completion_multiplier",
        )):
            raise ValueError("state_info config must contain resolved consult probabilities")
        if self.config.seed is not None and self.config.seed != self.seed:
            raise ValueError("state seed must match the configured seed")
        rng = random.Random(self.seed)
        initial_mode, flags = sample_opening(self.config, rng, legacy="sampled_action" not in self.initial_flags)
        if "turn_realism" in self.initial_flags:
            attach_realism(self.config, self.seed, 1, flags, opening=True, profile=self.patient_profile,
                           version=self.initial_flags["turn_realism"]["version"])
        if "agenda" in self.initial_flags:
            attach_agenda(self.config, self.seed, 1, flags)
        if "style_reference" in self.initial_flags:
            # Replay legacy reference versions without the new scene selection.
            flags["style_reference"] = sample_style_reference(self.config, self.seed, 1, self.patient_profile,
                                                              self.dialogue_sample.patient_messages,
                                                              version=self.initial_flags["style_reference"]["version"],
                                                              flags=flags)
        if self.initial_flags != flags or self.initial_rng_state != RandomState.from_rng(rng):
            raise ValueError("initial snapshot must match seed and resolved configuration")
        current = self.turn_state
        if current.turn_index > self.config.episode.maximum_turn:
            raise ValueError("turn_index exceeds maximum_turn")
        if current.consecutive_refusals >= current.turn_index:
            raise ValueError("consecutive_refusals cannot exceed continuation turns")
        if (current.in_consult_mode
                and current.consecutive_refusals >= self.config.consult.consecutive_refusals_to_exit):
            raise ValueError("consecutive refusals must leave consult mode")
        if current.terminated and current.turn_index < self.config.episode.minimum_turn:
            raise ValueError("terminated episodes must have reached minimum_turn")
        if current.is_initial:
            # An answer-only rollout can enter consultation using an existing
            # opening, while the original flags and RNG remain replayable.
            valid_initial_mode = current.in_consult_mode == initial_mode or (
                current.in_consult_mode and self.config.behavior.response_mode == "answer_only"
            )
            if (current.turn_index != 1 or current.terminated
                    or current.rng_state != self.initial_rng_state
                    or not valid_initial_mode
                    or current.consecutive_refusals != 0 or current.has_completed_consult
                    or current.flags != self.initial_flags or current.original_response != self.init_query):
                raise ValueError("initial turn_state must match the initialization snapshot")
        elif current.turn_index == 1 and not current.terminated:
            raise ValueError("the active opening must have is_initial=true")
        if current.terminated and current.original_response is not None:
            raise ValueError("terminated original_response must be null")
        return self

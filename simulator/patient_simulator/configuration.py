"""Validated YAML settings, resolved once and carried by each episode."""

import math
import os
import random
from pathlib import Path
from typing import Annotated, Generic, Literal, TypeVar

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    field_validator,
    model_validator,
)

Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False, strict=True)]
Nonblank = Annotated[str, Field(min_length=1)]
T = TypeVar("T")
DEFAULT_CONFIG_PATH = Path(__file__).with_name("simulator.yaml")


class ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def check_weights(values):
    if not values or not math.isclose(sum(values), 1.0, abs_tol=1e-6):
        raise ValueError("probability weights must sum to 1")


class WeightedChoice(ConfigModel, Generic[T]):
    choices: list[T] = Field(min_length=1)
    weights: list[Probability] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_choices(self):
        if len(self.choices) != len(self.weights):
            raise ValueError("choices and weights must have equal length")
        if any(isinstance(value, str) and not value.strip() for value in self.choices):
            raise ValueError("choices must not contain blank text")
        check_weights(self.weights)
        return self

    def sample(self, rng: random.Random) -> T:
        return rng.choices(self.choices, weights=self.weights, k=1)[0]


ProbabilitySetting = Probability | WeightedChoice[Probability]


class Distribution(ConfigModel):
    @model_validator(mode="after")
    def validate_distribution(self):
        check_weights(list(self.model_dump().values()))
        return self

    def sample(self, rng: random.Random) -> str:
        weights = self.model_dump()
        return rng.choices(list(weights), weights=list(weights.values()), k=1)[0]


class QuestionTopics(Distribution):
    general_medical: Probability = 0.5
    general_non_medical: Probability = 0.4
    search: Probability = 0.05
    identity: Probability = 0.05


class AskedActions(Distribution):
    answer: Probability = 0.7
    answer_and_ask: Probability = 0.2
    refuse_and_ask: Probability = 0.1
    refuse: Probability = 0.0
    non_answer: Probability = 0.0


class UnaskedActions(Distribution):
    respond: Probability = 0.3
    ask: Probability = 0.7


class AskedBehavior(ConfigModel):
    in_consult: AskedActions = Field(default_factory=AskedActions)
    outside_consult: AskedActions = Field(default_factory=lambda: AskedActions(
        answer=0.5, answer_and_ask=0.3, refuse_and_ask=0.2,
    ))


class ProfileTopic(ConfigModel):
    topic: Nonblank
    kind: Literal["general_medical", "general_non_medical", "search", "identity"]
    weight: Probability
    requires_consultation: bool = Field(default=False, strict=True)


class BehaviorSettings(ConfigModel):
    response_mode: Literal["sampled", "answer_only"] = "sampled"
    when_asked: AskedBehavior = Field(default_factory=AskedBehavior)
    when_not_asked: UnaskedActions = Field(default_factory=UnaskedActions)
    new_question_topics: QuestionTopics = Field(default_factory=QuestionTopics)
    profile_topics: list[ProfileTopic] = Field(default_factory=list)


class InteractionConfig(ConfigModel):
    minimum_turn: int = Field(default=10, ge=1, le=50, strict=True)
    maximum_turn: int = Field(default=14, ge=1, le=50, strict=True)

    @model_validator(mode="after")
    def validate_limits(self):
        if self.minimum_turn > self.maximum_turn:
            raise ValueError("minimum_turn must not exceed maximum_turn")
        return self


class ConsultConfig(ConfigModel):
    initial_probability: ProbabilitySetting = 0.5
    start_probability: ProbabilitySetting = 0.5
    after_completion_multiplier: ProbabilitySetting = 0.5
    consecutive_refusals_to_exit: int = Field(default=2, ge=1, le=50, strict=True)
    allow_restart_on_conclusion_turn: bool = False


class DataConfig(ConfigModel):
    records: Nonblank = "data/record.jsonl"
    dialogue_samples: Nonblank = "data/dialogue_samples.jsonl"
    profiles: None = None  # Retain the empty field in serialized states.

    @field_validator("records", "dialogue_samples", "profiles")
    @classmethod
    def validate_paths(cls, value):
        if value is not None and not value.strip():
            raise ValueError("data paths must not be blank")
        return value


class OpeningConfig(ConfigModel):
    consult_instruction: Nonblank = (
        "用自然口语主动透露病例中已有的一到两个主要不适，不完整汇报病历，保留其他信息等待追问。"
        "只有一个症状就说一个；复查或体检等诉求按病例表达，不编造不适。可以只陈述，不必强行以问题结尾。"
    )
    non_consult_instruction: Nonblank = "自然地提出一个新问题，不披露自己的病情，不使用固定开场套话。"
    question_topics: QuestionTopics = Field(default_factory=lambda: QuestionTopics(
        general_medical=0.0, general_non_medical=1.0, search=0.0, identity=0.0,
    ))


def equal_choices(*values):
    return WeightedChoice[str](choices=list(values), weights=[1 / len(values)] * len(values))


class PatientConfig(ConfigModel):
    health_literacy: WeightedChoice[Nonblank] = Field(default_factory=lambda: equal_choices(
        "较低", "一般", "能理解常见医学术语",
    ))
    verbosity: WeightedChoice[Nonblank] = Field(default_factory=lambda: equal_choices("简短", "适中", "较详细"))
    cooperation: WeightedChoice[Nonblank] = Field(default_factory=lambda: equal_choices(
        "直接配合", "需要具体引导", "倾向先确认问题",
    ))
    emotional_tone: WeightedChoice[Nonblank] = Field(default_factory=lambda: equal_choices("平静", "有些担心", "谨慎"))
    recall_precision: WeightedChoice[Nonblank] = Field(default_factory=lambda: equal_choices(
        "大致记得", "记忆较清楚", "不确定时会说明",
    ))
    expression_guidance: WeightedChoice[Nonblank] = Field(default_factory=lambda: equal_choices(
        "使用自然口语，避免书面化总结。", "用自己的话表达，不照抄病历。", "围绕当下话题表达，避免机械罗列。",
    ))


class KnowledgeConfig(ConfigModel):
    known_information: list[Nonblank] = Field(default_factory=lambda: [
        "仅描述病例和可见对话中有依据的自身症状、感受与经历。",
        "优先描述最明显的不适，被追问时再补充病例已有的相关信息，不一次性复述完整病历。",
    ])
    unknown_information: list[Nonblank] = Field(default_factory=lambda: [
        "不推断病例和对话未提供的诊断、病因、检查结果、用药或其他经历。",
        "病历中的专业分析不自动等同于患者本人已理解的知识。",
    ])
    medical_vocabulary: dict[str, Nonblank] = Field(default_factory=lambda: {
        "较低": "主要使用日常词语，不理解的医学术语会请对方解释，不假装理解。",
        "一般": "能理解常见的症状词语，遇到专业判断或陌生术语会询问。",
        "能理解常见医学术语": "可以理解常见医学词语，但不因此知道病例未说明的诊断或检查结果。",
    })
    recall_guidance: dict[str, Nonblank] = Field(default_factory=lambda: {
        "大致记得": "可概括病例记载的时间和过程；不把不确定记忆编成精确数值。",
        "记忆较清楚": "可以清楚复述病例明确记载的自身经历，不补充病例缺失的细节。",
        "不确定时会说明": "对于病例没有记载或自己不确定的信息，明确说明不清楚或记不清。",
    })


class GenerationConfig(ConfigModel):
    model: Nonblank = "default"
    classifier_model: Nonblank = "default"
    temperature: float = Field(default=0.8, ge=0, le=2, allow_inf_nan=False)
    max_tokens: int = Field(default=2048, ge=1, strict=True)
    advanced_revise: bool = False  # Deprecated compatibility field; replies are never revised.
    retry_attempts: int = Field(default=3, ge=1, le=16, strict=True)
    retry_delay_seconds: float = Field(default=1.0, ge=0, allow_inf_nan=False)


class RealismConfig(ConfigModel):
    # Missing from existing snapshots: keep their old turn contracts.
    # The shipped YAMLs explicitly enable this policy for new episodes.
    enabled: bool = Field(default=False, strict=True)
    # null reads empirical profile rates; explicit numbers are caller overrides.
    topic_shift_probability: Probability | None = None
    asr_error_probability: Probability | None = None
    # None keeps historical prompts; shipped configs opt into the 60/40 gate.
    style_reference_probability: Probability | None = None


class BehaviorConfig(ConfigModel):
    """YAML template; probability choices become scalar values in state_info."""

    seed: StrictInt | None = None
    data: DataConfig = Field(default_factory=DataConfig)
    episode: InteractionConfig = Field(default_factory=InteractionConfig)
    consult: ConsultConfig = Field(default_factory=ConsultConfig)
    behavior: BehaviorSettings = Field(default_factory=BehaviorSettings)
    opening: OpeningConfig = Field(default_factory=OpeningConfig)
    patient: PatientConfig = Field(default_factory=PatientConfig)
    knowledge: KnowledgeConfig = Field(default_factory=KnowledgeConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    realism: RealismConfig = Field(default_factory=RealismConfig)

    @model_validator(mode="after")
    def validate_knowledge_mappings(self):
        if set(self.patient.health_literacy.choices) - self.knowledge.medical_vocabulary.keys():
            raise ValueError("every health_literacy choice needs medical_vocabulary guidance")
        if set(self.patient.recall_precision.choices) - self.knowledge.recall_guidance.keys():
            raise ValueError("every recall_precision choice needs recall_guidance")
        return self

    def resolve(self, rng: random.Random):
        data = self.model_dump()
        for name in ("initial_probability", "start_probability", "after_completion_multiplier"):
            value = getattr(self.consult, name)
            if isinstance(value, WeightedChoice):
                data["consult"][name] = value.sample(rng)
        return type(self).model_validate(data)


def resolve_configuration_path(path: str | Path | None = None) -> Path:
    return Path(path or os.getenv("PATIENT_SIMULATOR_CONFIG") or DEFAULT_CONFIG_PATH).expanduser().resolve()


def load_configuration(path: str | Path | None = None) -> BehaviorConfig:
    """Read only at init; relative data paths are based on the YAML directory."""
    source = resolve_configuration_path(path)
    try:
        payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError):
        raise ValueError("Cannot read a valid simulator YAML configuration") from None
    if not isinstance(payload, dict):
        raise ValueError("Simulator YAML must contain a configuration mapping")  # noqa: TRY004 -- preserve invalid-config error contract
    config = BehaviorConfig.model_validate(payload)
    for field in ("records", "dialogue_samples", "profiles"):
        value = getattr(config.data, field)
        if value is None:
            continue
        data_path = Path(value).expanduser()
        if not data_path.is_absolute():
            data_path = source.parent / data_path
        setattr(config.data, field, str(data_path.resolve()))
    return config

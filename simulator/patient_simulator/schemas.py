"""Request and response contracts for stateless patient turns."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from typing_extensions import TypedDict

from patient_simulator.history import normalize_simulation_input
from patient_simulator.state import (
    ConversationMessage,
    JsonObject,
    StateInfo,
)


class AgentDeclaration(BaseModel):
    """The agent's declared response type, not ground truth or a quality judgment."""

    model_config = ConfigDict(extra="forbid")

    scene: Literal["consult", "chat"]
    action: Literal["ask", "conclusion", "reply"]

    @model_validator(mode="after")
    def validate_pair(self):
        allowed = {"consult": {"ask", "conclusion"}, "chat": {"reply"}}
        if self.action not in allowed[self.scene]:
            raise ValueError("invalid agent scene/action combination")
        return self


class SimulationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent_utterance: str = Field(min_length=1)
    dialogue_history: list[ConversationMessage] = Field(min_length=2, max_length=100)
    state_info: StateInfo
    # Optional only for legacy callers that still embed the uppercase marker.
    agent_declaration: AgentDeclaration | None = None

    @model_validator(mode="before")
    @classmethod
    def extract_visible_conversation(cls, value):
        return normalize_simulation_input(value)

    @field_validator("agent_utterance")
    @classmethod
    def validate_utterance(cls, value):
        if not value.strip():
            raise ValueError("agent_utterance must not be blank")
        return value

    @field_validator("dialogue_history", mode="before")
    @classmethod
    def validate_message_dicts(cls, value):
        if not isinstance(value, list) or any(not isinstance(turn, dict) for turn in value):
            raise ValueError("dialogue_history must be a list of role/content dictionaries")
        return value

    @field_validator("state_info", mode="before")
    @classmethod
    def validate_complete_initialization(cls, value):
        if isinstance(value, StateInfo):
            value = value.model_dump(mode="json")
        if isinstance(value, dict):
            missing = {name for name, field in StateInfo.model_fields.items() if field.is_required()} - value.keys()
            if missing:
                raise ValueError("state_info must contain all init outputs; missing: " + ", ".join(sorted(missing)))
        return value

    @model_validator(mode="after")
    def validate_history(self):
        history = self.dialogue_history
        if len(history) % 2:
            raise ValueError("dialogue_history must have even length")
        if any(turn.role != ("user" if index % 2 == 0 else "assistant")
               for index, turn in enumerate(history)):
            raise ValueError("dialogue_history must alternate user/assistant starting with user")
        if history[-1].content != self.agent_utterance:
            raise ValueError("agent_utterance must equal the final assistant message")
        if history[0].content != self.state_info.init_query:
            raise ValueError("dialogue_history must start with the init_query returned by init")
        if len(history) != 2 * self.state_info.turn_state.turn_index:
            raise ValueError("dialogue_history length must equal 2 * state_info.turn_state.turn_index")
        return self


class TextContent(TypedDict):
    """A text content block, kept as a plain dictionary in Python results."""

    __pydantic_config__ = ConfigDict(extra="forbid")

    type: Literal["text"]
    text: Annotated[str, Field(min_length=1, strict=True)]


class RewardInfo(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid")
    in_consult_mode: Annotated[bool, Field(strict=True)]


class SimulationResult(BaseModel):
    """Patient content blocks, completion flag, state, and latest-turn reward context."""

    model_config = ConfigDict(extra="forbid")

    response: list[TextContent] = Field(max_length=1, strict=True)
    terminate_flag: bool
    state_info: JsonObject
    reward_info: RewardInfo = Field(
        description="Consult mode after this transition; identical to state_info.turn_state.in_consult_mode.",
    )

    @field_validator("state_info", mode="before")
    @classmethod
    def serialize_state_info(cls, value):
        if isinstance(value, StateInfo):
            value = value.model_dump(mode="json")
        return StateInfo.model_validate(value).model_dump(mode="json")

    @model_validator(mode="after")
    def validate_result(self):
        if self.reward_info["in_consult_mode"] != self.state_info["turn_state"]["in_consult_mode"]:
            raise ValueError("reward_info must match the returned consult mode")
        if self.terminate_flag != self.state_info["turn_state"]["terminated"]:
            raise ValueError("terminate_flag must match state_info.turn_state.terminated")
        if self.terminate_flag and self.response:
            raise ValueError("terminal response must be an empty list")
        if not self.terminate_flag and (not self.response or not self.response[0]["text"].strip()):
            raise ValueError("nonterminal response must contain one nonblank text block")
        return self


class SimulationResponse(SimulationResult):
    pass


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"

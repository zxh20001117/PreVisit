"""Stateless patient transitions with one persistent consult-mode flag."""

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from patient_simulator.behavior.decision import (
    REFUSAL_ACTIONS,
    asking_question_flag,
)
from patient_simulator.behavior.loop_control import closing_loop_reason
from patient_simulator.behavior.realism import attach_realism
from patient_simulator.behavior.non_answer import attach_non_answer_question
from patient_simulator.behavior.style_reference import sample_style_reference
from patient_simulator.behavior.interaction import attach_interaction
from patient_simulator.behavior.agenda import attach_agenda
from patient_simulator.behavior.topic_generating import (
    choose_consult_mode,
    sample_behavior,
)
from patient_simulator.behavior.user_simulator import (
    PatientReplyError,
    generate_turn_response,
)
from patient_simulator.llm import ChatModel, EpisodeModel, ModelGatewayError
from patient_simulator.prompt_builder import build_agent_messages
from patient_simulator.schemas import (
    AgentDeclaration,
    SimulationRequest,
    SimulationResult,
)
from patient_simulator.state import RandomState, StateInfo, TurnState

CONSULT_CONCLUSION_MARKER = "$CONSULT,CONCLUSION$"


def _should_terminate(turn_index, limits, rng):
    if turn_index >= limits.maximum_turn:
        return True
    if turn_index < limits.minimum_turn:
        return False
    return rng.random() < 1.0 / (limits.maximum_turn - turn_index + 1)


class SimulationStateError(ValueError):
    """The supplied episode is already complete."""


def _result(state, text=None):
    return SimulationResult(
        response=[] if text is None else [{"type": "text", "text": text}],
        terminate_flag=state.turn_state.terminated, state_info=state,
        reward_info={"in_consult_mode": state.turn_state.in_consult_mode},
    )


async def simulate(
    agent_utterance: str,
    dialogue_history: list[dict[str, Any]],
    state_info: StateInfo | Mapping[str, Any],
    *,
    model: ChatModel,
    agent_declaration: AgentDeclaration | Mapping[str, Any] | None = None,
    trace_id: str | None = None,
    rpc_id: str | None = None,
) -> SimulationResult:
    """Normalize tool history, then advance a private copy of caller-owned state.

    No YAML, record files or server sessions are accessed during continuation.
    Reward mode describes the state AFTER this transition. No input is mutated.
    """
    state_data = state_info.model_dump(mode="json") if isinstance(state_info, StateInfo) else deepcopy(dict(state_info))
    request = SimulationRequest.model_validate({
        "agent_utterance": agent_utterance,
        "dialogue_history": deepcopy(dialogue_history), "state_info": state_data,
        "agent_declaration": agent_declaration,
    })
    state = request.state_info
    current = state.turn_state
    if current.terminated:
        raise SimulationStateError("Episode is complete; initialize a new episode")
    rng = current.rng_state.to_rng()
    declaration = request.agent_declaration
    conclusion_received = (
        declaration.scene == "consult" and declaration.action == "conclusion"
        if declaration is not None
        else CONSULT_CONCLUSION_MARKER in request.agent_utterance
    )
    consult_concluded = current.in_consult_mode and conclusion_received
    has_completed = current.has_completed_consult or consult_concluded

    if _should_terminate(current.turn_index, state.config.episode, rng):
        # A terminal conclusion closes the consult too; reaching the episode
        # limit alone does not assert that a consult has been completed.
        state.turn_state = current.model_copy(update={
            "terminated": True, "is_initial": False, "original_response": None,
            "rng_state": RandomState.from_rng(rng),
            "in_consult_mode": False if consult_concluded else current.in_consult_mode,
            "has_completed_consult": has_completed,
            "consecutive_refusals": 0 if consult_concluded else current.consecutive_refusals,
            "flags": {**current.flags, "consult_started": False,
                      "consult_ended": consult_concluded,
                      "consult_end_reason": "conclusion" if consult_concluded else None},
        }, deep=True)
        return _result(state)

    in_consult, started = choose_consult_mode(
        state.config, rng, current_mode=current.in_consult_mode,
        consult_concluded=consult_concluded, has_completed_consult=has_completed,
    )
    history = [
        {"role": turn.role, "content": turn.content.replace(CONSULT_CONCLUSION_MARKER, "")
         if turn.role == "assistant" else turn.content}
        for turn in request.dialogue_history
    ]
    client = EpisodeModel(model, state.config.generation, trace_id, rpc_id)
    try:
        observation = {}
        asked = await asking_question_flag(client, state.config.generation.classifier_model, history,
                                          interaction=observation, previous_interaction=current.flags.get("interaction"))
        flags = sample_behavior(
            state.config, rng, in_consult_mode=in_consult,
            consult_started=started, assistant_asked_question=asked,
        )
        attach_interaction(flags, observation, history, current.flags)
        flags["sampled_question_topic"] = flags["question_topic"]
        if "question_detail" in flags:
            flags["sampled_question_detail"] = flags["question_detail"]
        # A real current question still takes precedence over a closing-history hint.
        if not asked and flags["sampled_action"] == "ask" and (reason := closing_loop_reason(history)):
            flags["loop_break_reason"] = reason
        attach_realism(state.config, state.seed, current.turn_index + 1, flags, history, current.flags,
                       profile=state.patient_profile)
        attach_non_answer_question(state.seed, current.turn_index + 1, flags)
        attach_agenda(state.config, state.seed, current.turn_index + 1, flags, history, current.flags)
        reference = sample_style_reference(state.config, state.seed, current.turn_index + 1,
                                          state.patient_profile, state.dialogue_sample.patient_messages,
                                          current.flags, flags=flags)
        if reference is not None:
            flags["style_reference"] = reference
        answer_only = state.config.behavior.response_mode == "answer_only"
        patient_record = (
            state.vignette if state.simulator_reference is None
            else state.simulator_reference.render_vignette(chief_complaint=state.chief_complaint)
        )
        patient_context = build_agent_messages(
            agent_utterance=history[-1]["content"], patient_record=patient_record,
            dialogue_history=history[:-1], patient_profile=state.patient_profile,
            patient_knowledge=state.patient_knowledge, response_style=state.response_style,
            dialogue_sample=state.dialogue_sample.patient_messages, style_reference=reference,
            answer_only=answer_only,
        )
        original, spoken = await generate_turn_response(client, patient_context, state.config, flags,
                                                       profile=state.patient_profile)
        # State records the intended action, not a post-generation judgment.
        # Never classify, repair or regenerate a usable user utterance.
        effective_action = flags["sampled_action"]
        flags.update(action=effective_action, behavior_source=state.config.behavior.response_mode,
                     refused_to_answer=asked and effective_action in REFUSAL_ACTIONS)
    except ModelGatewayError:
        raise
    except PatientReplyError as exc:
        raise ModelGatewayError(f"patient reply rejected: {exc}") from exc
    except RuntimeError as exc:
        raise ModelGatewayError("patient behavior model request failed") from exc

    previous_refusals = current.consecutive_refusals if current.in_consult_mode and not consult_concluded and not started else 0
    refusals = previous_refusals + 1 if in_consult and flags["refused_to_answer"] else 0
    refused_out = in_consult and refusals >= state.config.consult.consecutive_refusals_to_exit
    if refused_out:
        in_consult = False
    flags["consult_ended"] = consult_concluded or refused_out
    flags["consult_end_reason"] = "conclusion" if consult_concluded else "consecutive_refusals" if refused_out else None
    state.turn_state = TurnState(
        turn_index=current.turn_index + 1, rng_state=RandomState.from_rng(rng),
        in_consult_mode=in_consult, flags=flags, terminated=False,
        is_initial=False, original_response=original,
        consecutive_refusals=refusals, has_completed_consult=has_completed,
    )
    return _result(state, spoken)

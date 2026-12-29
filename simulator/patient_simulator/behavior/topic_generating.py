"""One consult-mode state, with independently sampled patient actions."""

import random

from patient_simulator.configuration import BehaviorConfig


def _add_profile_topic(config, rng, flags, *, in_consult_mode, opening=False, fallback=False):
    if not config.behavior.profile_topics:
        return flags
    flags["profile_driven"] = True
    flags["response_in_consult_mode"] = in_consult_mode
    if flags["action"] in {"ask", "answer_and_ask", "refuse_and_ask"}:
        available = [topic for topic in config.behavior.profile_topics
                     if topic.weight > 0 and (in_consult_mode or not topic.requires_consultation)]
        if opening:
            # Opening categories describe eligible opening topics already. Do
            # not divide by clinical topic mass that has already been removed.
            categories = config.opening.question_topics.model_dump()
            totals = {kind: sum(topic.weight for topic in available if topic.kind == kind)
                      for kind in categories}
            topics = [topic for topic in available if categories[topic.kind] > 0]
            weights = [categories[topic.kind] * topic.weight / totals[topic.kind] for topic in topics]
        else:
            # Condition the concrete source distribution on the current mode.
            # Selecting categories first would transfer removed clinical mass
            # into unrelated safe topics belonging to the same category.
            topics = available
            weights = [topic.weight for topic in topics]
        if topics:
            selected = rng.choices(topics, weights=weights, k=1)[0]
            flags["question_topic"] = selected.kind
            flags["question_detail"] = selected.topic
        else:
            flags["question_topic"] = None
            if fallback:
                flags["action"] = {
                    "ask": "respond", "answer_and_ask": "answer", "refuse_and_ask": "refuse",
                }.get(flags["action"], flags["action"])
    return flags


def sample_opening(config: BehaviorConfig, rng: random.Random, *, legacy=False) -> tuple[bool, dict]:
    """Draw an opening action; replay existing snapshots without migrating them."""
    in_consult_mode = rng.random() < config.consult.initial_probability
    action = ("disclose_symptoms" if in_consult_mode else "ask") if legacy else config.behavior.when_not_asked.sample(rng)
    flags = {
        "action": action,
        "question_topic": config.opening.question_topics.sample(rng)
        if action == "ask" and not config.behavior.profile_topics else None,
        "assistant_asked_question": False,
        "refused_to_answer": False,
        "consult_started": in_consult_mode,
        "consult_ended": False,
        "consult_end_reason": None,
    }
    if not legacy:
        flags.update(sampled_action=action, sampled_condition="not_asked", response_in_consult_mode=in_consult_mode)
    return in_consult_mode, _add_profile_topic(
        config, rng, flags, in_consult_mode=in_consult_mode, opening=True, fallback=legacy,
    )


def choose_consult_mode(config, rng, *, current_mode, consult_concluded, has_completed_consult):
    """Existing consults persist until a conclusion or consecutive refusals."""
    if current_mode and not consult_concluded:
        return True, False
    if consult_concluded and not config.consult.allow_restart_on_conclusion_turn:
        return False, False
    probability = config.consult.start_probability
    if has_completed_consult:
        probability *= config.consult.after_completion_multiplier
    started = rng.random() < probability
    return started, started


def sample_behavior(config, rng, *, in_consult_mode, consult_started, assistant_asked_question):
    """Select one action online, including on the first turn of a new consult."""
    if config.behavior.response_mode == "answer_only":
        action = "answer" if assistant_asked_question else "respond"
    elif assistant_asked_question:
        distribution = (config.behavior.when_asked.in_consult if in_consult_mode
                        else config.behavior.when_asked.outside_consult)
        action = distribution.sample(rng)
    else:
        action = config.behavior.when_not_asked.sample(rng)
    asks = action in {"ask", "answer_and_ask", "refuse_and_ask"}
    flags = {
        "action": action,
        "sampled_action": action,
        "sampled_condition": ("asked_in_consult" if in_consult_mode else "asked_outside_consult")
        if assistant_asked_question else "not_asked",
        "question_topic": config.behavior.new_question_topics.sample(rng)
        if asks and not config.behavior.profile_topics else None,
        "assistant_asked_question": assistant_asked_question,
        "refused_to_answer": assistant_asked_question and action in {"refuse_and_ask", "refuse"},
        "consult_started": consult_started,
        "consult_ended": False,
        "consult_end_reason": None,
        "response_in_consult_mode": in_consult_mode,
    }
    return _add_profile_topic(config, rng, flags, in_consult_mode=in_consult_mode)

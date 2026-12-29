"""Resolve YAML distributions and sample expression traits, never clinical facts."""

import random

from patient_simulator.configuration import BehaviorConfig
from patient_simulator.state import STATE_VERSION


def sample_user_settings(seed: int, config: BehaviorConfig) -> dict:
    rng = random.Random(f"patient-simulator:v{STATE_VERSION}:settings:{seed}")
    config = config.resolve(rng)
    profile = {
        name: getattr(config.patient, name).sample(rng)
        for name in ("health_literacy", "verbosity", "cooperation", "emotional_tone", "recall_precision")
    }
    knowledge = {
        "known_information": list(config.knowledge.known_information),
        "unknown_information": list(config.knowledge.unknown_information),
        "medical_vocabulary": config.knowledge.medical_vocabulary[profile["health_literacy"]],
        "recall_guidance": config.knowledge.recall_guidance[profile["recall_precision"]],
    }
    style = (
        f"表达{profile['verbosity']}，语气{profile['emotional_tone']}；"
        f"互动时{profile['cooperation']}，回忆细节时{profile['recall_precision']}。"
        + config.patient.expression_guidance.sample(rng)
        + "根据本轮内容自然决定长短，不凑字数，不为了简短省略必要意思。"
    )
    return {
        "config": config, "patient_profile": profile,
        "patient_knowledge": knowledge, "response_style": style,
    }

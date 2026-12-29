"""Changing private GT must not change model requests or simulator context."""

import asyncio
import json
from copy import deepcopy

from previsit.slime import generate
from previsit.slime.tests.generation_helpers import (
    NoToolTokenizer,
    assert_response_alignment,
    generation_args,
    install_marked_generation,
    marked_sample,
)


def test_private_gt_never_enters_initial_or_followup_generation(monkeypatch):
    sentinel = "PRIVATE_GT_SENTINEL_92741"
    private_gt = {
        "diagnosis_direction": {"primary_diagnosis": sentinel, "differential_diagnosis": []},
        "departments": [sentinel + "_DEPT"],
    }
    baseline = None
    for label in ({}, {"route_gt": private_gt}):
        requests = []
        tokenizer = NoToolTokenizer("glm")
        executor = install_marked_generation(
            monkeypatch, ["请补充情况", "$conclusion$总结"], ["补充信息"],
            tokenizer=tokenizer, requests=requests,
        )
        sample = marked_sample()
        sample.label = deepcopy(label)
        result = asyncio.run(generate.generate_with_patient(
            generation_args(), sample, {"max_new_tokens": 1024},
        ))
        assert_response_alignment(result)
        assert result.label == label  # GT survives privately for reward.
        assert len(requests) == 2
        assert all(set(payload) == {"input_ids", "sampling_params", "return_logprob"}
                   for _, payload, _ in requests)
        for _, payload, _ in requests:
            assert sentinel not in tokenizer.decode(payload["input_ids"])
        assert sentinel not in repr(tokenizer.rendered_messages)
        assert sentinel not in json.dumps(executor.contexts)
        observed = (requests, executor.contexts, result.response, result.tokens, result.loss_mask)
        if baseline is None:
            baseline = observed
        else:
            assert observed == baseline

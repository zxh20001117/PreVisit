"""Consultation weighting at native Slime conversion, DP, CP and clipped-loss boundaries."""
# ruff: noqa: S102 -- trusted native functions, isolated from CUDA-only imports

import ast
import copy
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from previsit.slime import grpo


def _native_functions(path, names, namespace):
    nodes = [
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)


@pytest.fixture
def native(monkeypatch):
    pytest.importorskip("slime.data.batch_builder")
    from slime.data import batch_builder
    from slime.utils import ppo_utils
    from slime.utils.types import Sample

    root = Path(
        next(iter(importlib.util.find_spec("slime").submodule_search_locations))
    )
    # Execute the installed CP math unchanged; GPU process groups are not needed.
    mpu = SimpleNamespace(
        get_context_parallel_world_size=lambda: 1,
        get_context_parallel_rank=lambda: 0,
        is_pipeline_last_stage=lambda: True,
    )
    cp = ModuleType("slime.backends.megatron_utils.cp_utils")
    cp.__dict__.update(torch=torch, mpu=mpu)
    _native_functions(
        root / "backends/megatron_utils/cp_utils.py",
        ("get_logits_and_tokens_offset_with_cp", "slice_log_prob_with_cp"),
        cp.__dict__,
    )
    core = ModuleType("megatron.core")
    core.mpu = mpu
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    monkeypatch.setitem(sys.modules, cp.__name__, cp)
    loss = {
        "Namespace": SimpleNamespace,
        "RolloutBatch": dict,
        "torch": torch,
        "mpu": mpu,
        "load_function": lambda path: grpo.compute_turn_weighted_advantages,
        "get_grpo_returns": ppo_utils.get_grpo_returns,
    }
    _native_functions(
        root / "backends/megatron_utils/loss.py",
        ("compute_advantages_and_returns",),
        loss,
    )
    return SimpleNamespace(
        builder=batch_builder,
        Sample=Sample,
        cp=cp,
        mpu=mpu,
        ppo=ppo_utils,
        boundary=loss["compute_advantages_and_returns"],
    )


def _args(**changes):
    return SimpleNamespace(
        **{
            "advantage_estimator": "grpo",
            "rewards_normalization": True,
            "grpo_std_normalization": True,
            "normalize_advantages": False,
            "use_opd": False,
            "kl_coef": 0.0,
            "reward_key": "score",
            "rollout_data_transport": "object-store",
            "rollout_top_p": 1.0,
            "custom_reward_post_process_path": None,
            "custom_convert_samples_to_train_data_path": None,
            "custom_advantage_function_path": "previsit.slime.grpo.compute_turn_weighted_advantages",
            "n_samples_per_prompt": 2,
            "rollout_batch_size": 1,
            "global_batch_size": 2,
            "use_rollout_logprobs": False,
            **changes,
        }
    )


def _sample(native, index=0, score=0.8):
    sample = native.Sample(
        index=index,
        group_index=0,
        prompt="prompt",
        tokens=list(range(8)),
        response_length=6,
        loss_mask=[1, 1, 0, 0, 1, 1],
        reward={"score": score},
    )
    sample.metadata = {
        "toolcall_trajectory": {
            "messages": [
                {
                    "role": "assistant",
                    "turn_index": 0,
                    "token_start": 0,
                    "token_end": 2,
                },
                {"role": "user", "turn_index": 0, "token_start": 2, "token_end": 4},
                {
                    "role": "assistant",
                    "turn_index": 1,
                    "token_start": 4,
                    "token_end": 6,
                },
            ]
        },
        "simu_turn_reward": {
            "reward_version": "consultation",
            "reward_mode": "grpo",
            "turns": [
                {
                    "turn_index": i,
                    "score": quality,
                    "route": "consult_question",
                    "judge_result": {"judge_status": "ok"},
                }
                for i, quality in enumerate([0.2, 0.8])
            ],
        },
    }
    return sample


def _data(sample, reward=2.0):
    grpo._attach_turn_quality(sample)
    return {
        "rewards": [reward],
        "kl": [torch.zeros(sample.response_length)],
        "log_probs": [torch.zeros(sample.response_length)],
        "response_lengths": [sample.response_length],
        "total_lengths": [len(sample.tokens)],
        "loss_masks": [torch.tensor(sample.loss_mask)],
        "metadata": [sample.train_metadata],
    }


@pytest.mark.parametrize(
    "reward,expected",
    [
        (2.0, [0.4, 0.4, 0, 0, 1.6, 1.6]),
        (-2.0, [-1.6, -1.6, 0, 0, -0.4, -0.4]),
        (0.0, [0] * 6),
    ],
)
def test_native_training_boundary_weights_all_agent_tokens_and_preserves_returns(
    native, reward, expected
):
    data = _data(_sample(native), reward)
    native.boundary(_args(), data)
    torch.testing.assert_close(
        data["advantages"][0], torch.tensor(expected, dtype=torch.float)
    )
    torch.testing.assert_close(data["returns"][0], torch.full((6,), reward))
    assert data["advantages"][0].data_ptr() != data["returns"][0].data_ptr()
    assert data["rewards"] == [reward]


@pytest.mark.parametrize("fallback", ["root", "nested", "structural_zero"])
@pytest.mark.parametrize("reward", [2.0, -2.0])
def test_judge_failures_keep_original_advantage_but_format_zero_is_real(
    native, fallback, reward
):
    sample = _sample(native)
    turn = sample.metadata["simu_turn_reward"]["turns"][0]
    turn["score"] = 0
    if fallback == "root":
        turn["judge_result"]["judge_status"] = "transient_failure_fallback"
    elif fallback == "nested":
        turn["judge_result"]["details"] = {
            "stages": {"F": {"judge_status": "invalid_response_fallback"}}
        }
    else:
        turn.update(route=None, judge_result=None)
    data = _data(sample, reward)
    grpo.compute_turn_weighted_advantages(_args(), data)
    expected = reward if fallback != "structural_zero" or reward < 0 else 0
    torch.testing.assert_close(
        data["advantages"][0][:2], torch.full((2,), float(expected))
    )


@pytest.mark.parametrize("reward_version", ["consultation"])
def test_real_conversion_group_normalization_and_dp_shuffle_preserve_turn_identity(
    native, monkeypatch, reward_version
):
    samples = [_sample(native, 0, 0.2), _sample(native, 1, 0.8)]
    for sample in samples:
        sample.metadata["simu_turn_reward"]["reward_version"] = reward_version
        grpo._attach_turn_quality(sample, reward_version=reward_version)
    builder = native.builder.BatchBuilder(_args())
    data = builder.convert(samples)
    assert data["raw_reward"] == [0.2, 0.8]
    assert data["rewards"] == pytest.approx([-(2**-0.5), 2**-0.5], abs=2e-6)
    builder.train_parallel_config = {}
    monkeypatch.setattr(
        native.builder,
        "build_dp_schedule",
        lambda *a, **kw: ([[1], [0]], [[[0]], [[0]]], [1], [2]),
    )
    monkeypatch.setattr(native.builder.ray, "put", lambda value: value)
    shards = builder.split_by_dp(data)
    for shard, index in zip(shards, [1, 0], strict=True):
        row = shard.inner
        assert row["metadata"] == [samples[index].train_metadata]
        row["loss_masks"] = [torch.as_tensor(mask) for mask in row["loss_masks"]]
        row["total_lengths"] = [len(samples[index].tokens)]
        row["kl"] = [torch.zeros(6)]
        grpo.compute_turn_weighted_advantages(_args(), row)
        coefficient = 0.2 if index == 1 else 0.8
        assert row["advantages"][0][0] == pytest.approx(
            data["rewards"][index] * coefficient
        )


@pytest.mark.parametrize("total,length", [(8, 6), (32, 2)])
@pytest.mark.parametrize("rank", [0, 1])
def test_cp_uses_installed_response_slice_including_empty_chunks(
    native, monkeypatch, total, length, rank
):
    monkeypatch.setattr(native.mpu, "get_context_parallel_world_size", lambda: 2)
    monkeypatch.setattr(native.mpu, "get_context_parallel_rank", lambda: rank)
    sample = _sample(native)
    data = _data(sample, -2)
    if length == 2:
        data["metadata"][0][grpo.TURN_QUALITY_KEY].update(
            response_length=2,
            spans=[
                {
                    "turn_index": 0,
                    "token_start": 0,
                    "token_end": 2,
                    "score": 0.2,
                    "reliable": True,
                }
            ],
        )
        data["response_lengths"] = [length]
        data["loss_masks"] = [torch.ones(length)]
    data["total_lengths"] = [total]
    local = native.cp.slice_log_prob_with_cp(torch.zeros(length), total, length)
    data["kl"] = [local]
    grpo.compute_turn_weighted_advantages(_args(), data)
    full = (
        torch.tensor([-1.6, -1.6, 0, 0, -0.4, -0.4])
        if length == 6
        else torch.full((2,), -1.6)
    )
    expected = native.cp.slice_log_prob_with_cp(full, total, length)
    torch.testing.assert_close(data["advantages"][0], expected)


@pytest.mark.parametrize("reward, expected", [(2.0, 1.0), (-2.0, -1.0), (0.0, 0.0)])
def test_uniform_matches_weighted_mass_per_rollout(native, reward, expected):
    sample = _sample(native)
    weighted = _data(sample, reward)
    uniform = copy.deepcopy(weighted)
    grpo.compute_turn_weighted_advantages(_args(), weighted)
    grpo.compute_turn_uniform_matched_advantages(_args(), uniform)
    mask = uniform["loss_masks"][0].bool()
    actual = uniform["advantages"][0]
    torch.testing.assert_close(actual, mask.to(actual.dtype) * expected)
    torch.testing.assert_close(actual.abs().sum(), weighted["advantages"][0].abs().sum())
    torch.testing.assert_close(uniform["returns"][0], weighted["returns"][0])


def test_uniform_hook_attaches_consultation_turn_quality(native):
    sample = _sample(native)
    sample.metadata["simu_turn_reward"]["reward_version"] = "consultation"
    grpo.attach_turn_quality_if_enabled(
        _args(custom_advantage_function_path=grpo.UNIFORM_ADVANTAGE_HOOK_PATH),
        sample,
        reward_version="consultation",
    )
    assert sample.train_metadata[grpo.TURN_QUALITY_KEY]["reward_version"] == "consultation"


@pytest.mark.parametrize("rank", [0, 1])
def test_uniform_matches_full_rollout_before_cp(native, monkeypatch, rank):
    sample = _sample(native)
    data = _data(sample, -2.0)
    data["loss_masks"] = [torch.tensor([1, 0, 0, 0, 1, 1])]
    # A second, shorter, fully masked rollout has no turn spans.
    data["metadata"].append({})
    for key, value in (("rewards", 3.0), ("response_lengths", 2), ("total_lengths", 32)):
        data[key].append(value)
    data["loss_masks"].append(torch.zeros(2))
    monkeypatch.setattr(native.mpu, "get_context_parallel_world_size", lambda: 2)
    monkeypatch.setattr(native.mpu, "get_context_parallel_rank", lambda: rank)
    data["kl"] = [
        native.cp.slice_log_prob_with_cp(torch.zeros(length), total, length)
        for total, length in zip(data["total_lengths"], data["response_lengths"], strict=True)
    ]
    grpo.compute_turn_uniform_matched_advantages(
        _args(custom_advantage_function_path=grpo.UNIFORM_ADVANTAGE_HOOK_PATH), data
    )
    expected = native.cp.slice_log_prob_with_cp(
        torch.tensor([-0.8, 0.0, 0.0, 0.0, -0.8, -0.8]), 8, 6
    )
    torch.testing.assert_close(data["advantages"][0], expected)
    torch.testing.assert_close(data["advantages"][1], torch.zeros_like(data["kl"][1]))


@pytest.mark.parametrize(
    "broken", ["overlap", "missing_turn", "uncovered_token", "bad_score", "unsupported"]
)
def test_alignment_errors_fail_before_training(native, broken):
    sample = _sample(native)
    messages = sample.metadata["toolcall_trajectory"]["messages"]
    record = sample.metadata["simu_turn_reward"]
    if broken == "overlap":
        messages[-1]["token_start"] = 1
    elif broken == "missing_turn":
        record["turns"].pop()
    elif broken == "uncovered_token":
        sample.loss_mask[2] = 1
    elif broken == "bad_score":
        record["turns"][0]["score"] = float("nan")
    else:
        record["reward_version"] = "unsupported"
    with pytest.raises(ValueError):
        grpo._attach_turn_quality(sample)


def test_missing_transport_metadata_is_not_silently_plain_grpo(native):
    data = _data(_sample(native))
    data["metadata"] = [{}]
    with pytest.raises(ValueError, match="lost during Slime DP transport"):
        grpo.compute_turn_weighted_advantages(_args(), data)


def test_empty_and_removed_samples_have_no_policy_advantage(native):
    data = _data(_sample(native))
    data["loss_masks"] = [torch.zeros(6)]
    data["metadata"] = [None]
    grpo.compute_turn_weighted_advantages(_args(), data)
    assert not data["advantages"][0].any()
    empty = {
        key: []
        for key in (
            "rewards",
            "kl",
            "response_lengths",
            "total_lengths",
            "loss_masks",
            "metadata",
        )
    }
    grpo.compute_turn_weighted_advantages(_args(), empty)
    assert empty["advantages"] == empty["returns"] == []


@pytest.mark.parametrize(
    "changes",
    [
        {"advantage_estimator": "ppo"},
        {"rewards_normalization": False},
        {"normalize_advantages": True},
        {"use_opd": True},
    ],
)
def test_incompatible_modes_are_rejected(changes):
    with pytest.raises(ValueError):
        grpo.compute_turn_weighted_advantages(_args(**changes), {})


@pytest.mark.parametrize("reward", [2.0, -2.0])
def test_weighting_equals_weighted_native_clipped_loss_and_gradient(native, reward):
    data = _data(_sample(native), reward)
    grpo.compute_turn_weighted_advantages(_args(), data)
    weights = data["advantages"][0] / reward
    log_ratio = torch.tensor([0.0, 0.5, -0.3, 0.3, -0.5, 0.0], requires_grad=True)
    reference = log_ratio.detach().clone().requires_grad_(True)
    weighted, _ = native.ppo.compute_policy_loss(
        -log_ratio, data["advantages"][0], 0.2, 0.28
    )
    plain, _ = native.ppo.compute_policy_loss(-reference, data["returns"][0], 0.2, 0.28)
    torch.testing.assert_close(weighted, plain * weights)
    left = torch.autograd.grad(weighted.sum(), log_ratio)[0]
    right = torch.autograd.grad((plain * weights).sum(), reference)[0]
    torch.testing.assert_close(left, right)
    assert not left[2:4].any()


def test_ordinary_grpo_ignores_turn_metadata_without_opt_in_hook(native):
    data = _data(_sample(native))
    native.boundary(_args(custom_advantage_function_path=None), data)
    torch.testing.assert_close(data["advantages"][0], torch.full((6,), 2.0))

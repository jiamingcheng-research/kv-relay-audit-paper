from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast, get_args

import pytest
import torch
from transformers import PretrainedConfig
from transformers.generation.utils import GenerateDecoderOnlyOutput

from kv_relay_audit.backbone.loading import MODEL_CLASSES, load_backbone
from kv_relay_audit.cache.transform import RelayedCache
from kv_relay_audit.contracts.arms import PAPER_ARMS
from kv_relay_audit.contracts.experiment import (
    BackboneFamily,
    Decoding,
    Sampling,
    load_experiment,
)
from kv_relay_audit.relay.generation import generate_text
from kv_relay_audit.relay.latentmas import LatentMASRelay
from kv_relay_audit.relay.runner import build_relay, kv_shape
from kv_relay_audit.relay.sampling import PerInstanceTopPSampler
from kv_relay_audit.tasks.registry import task_for_experiment
from tests.support.experiments import dataset_items, write_experiment

SENDER_COUNT = 3
"""Planner, critic and refiner."""
LATENT_STEPS = 3


def _relay(
    tmp_path: Path, model: Path, *, interface: str, family: BackboneFamily = "qwen3"
) -> LatentMASRelay:
    experiment = load_experiment(
        write_experiment(
            tmp_path, model=model, family=family, interface=interface, latent_steps=LATENT_STEPS
        )
    )
    task = task_for_experiment(experiment)
    return build_relay(experiment, load_backbone(experiment.backbone, torch.device("cpu")), task)


@pytest.mark.parametrize("family", get_args(BackboneFamily))
def test_decoding_positions_are_the_semantic_ones(
    tiny_backbones: dict[BackboneFamily, Path], family: BackboneFamily
) -> None:
    model = MODEL_CLASSES[family].from_pretrained(tiny_backbones[family])
    attention_mask = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])
    inputs = model.prepare_inputs_for_generation(
        torch.tensor([[5, 6, 7, 8], [5, 6, 7, 8]]),
        attention_mask=attention_mask,
        cache_position=torch.arange(4),
        semantic_position_offset=torch.tensor([10, 0]),
    )
    assert inputs["position_ids"].tolist() == [[1, 10, 11, 12], [0, 1, 2, 3]]


def test_decoding_without_a_semantic_offset_is_refused(tiny_qwen3: Path) -> None:
    model = MODEL_CLASSES["qwen3"].from_pretrained(tiny_qwen3)
    with pytest.raises(ValueError, match="semantic_position_offset"):
        model.prepare_inputs_for_generation(
            torch.tensor([[5, 6]]),
            attention_mask=torch.ones(1, 2, dtype=torch.long),
            cache_position=torch.arange(2),
        )


@pytest.mark.parametrize("family", get_args(BackboneFamily))
def test_the_full_cache_keeps_every_role_and_continues_semantic_positions(
    tmp_path: Path,
    tiny_backbones: dict[BackboneFamily, Path],
    family: BackboneFamily,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    relay = _relay(tmp_path, tiny_backbones[family], interface="full_cache", family=family)
    items = dataset_items(relay.task)[:4]
    sender = relay.sender_pass(items, PAPER_ARMS["calibrated"]["true_private"])
    state = sender.state

    model = relay.backbone.model
    shape = kv_shape(model.config, model.dtype)
    assert len(state.past_key_values.layers) == shape.num_layers
    for layer in state.past_key_values.layers:
        assert layer.keys is not None
        assert (layer.keys.shape[1], layer.keys.shape[3]) == (shape.num_kv_heads, shape.head_dim)
    prompt_rows = torch.tensor([contribution.prompt_rows for contribution in sender.contributions])
    latent_rows = LATENT_STEPS * SENDER_COUNT
    assert state.next_position_ids.tolist() == (prompt_rows.sum(dim=0) + latent_rows).tolist()
    assert torch.equal(state.attention_mask.sum(dim=-1), state.next_position_ids)
    assert sender.contributions[-1].cache_rows_after == state.physical_length
    tokenizer = relay.backbone.tokenizer
    assert [
        len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        for prompt in sender.prompts[0].prompts
    ] == list(sender.contributions[0].prompt_rows)

    layers = list(state.past_key_values.layers)
    pairs = state.kv_pairs()
    copies = [(keys.clone(), values.clone()) for keys, values in pairs]
    mask, positions = state.attention_mask.clone(), state.next_position_ids.clone()
    received = []
    generate = model.generate

    def recording_generate(**kwargs: Any) -> Any:
        cache = kwargs["past_key_values"]
        received.append((cache, [(layer.keys, layer.values) for layer in cache.layers]))
        return generate(**kwargs)

    monkeypatch.setattr(model, "generate", recording_generate)
    arm = PAPER_ARMS["calibrated"]["true_private"]
    assert arm.transform is not None
    relay.receiver_pass(
        items,
        arm,
        RelayedCache(state, arm.transform, batch_index=0, intervention_seed=42, donors=None),
        sampling_seeds=None,
    )
    ((decoded_cache, decoded_pairs),) = received
    assert decoded_cache is not state.past_key_values
    assert all(
        torch.equal(decoded_keys, key_copy) and torch.equal(decoded_values, value_copy)
        for (decoded_keys, decoded_values), (key_copy, value_copy) in zip(
            decoded_pairs, copies, strict=True
        )
    )
    assert state.past_key_values.layers == layers
    for (keys, values), (kept_keys, kept_values), (key_copy, value_copy) in zip(
        pairs, state.kv_pairs(), copies, strict=True
    ):
        assert kept_keys is keys and kept_values is values
        assert torch.equal(keys, key_copy) and torch.equal(values, value_copy)
    assert torch.equal(state.attention_mask, mask)
    assert torch.equal(state.next_position_ids, positions)


def test_latent_only_keeps_the_last_senders_latent_rows(tmp_path: Path, tiny_qwen3: Path) -> None:
    relay = _relay(tmp_path, tiny_qwen3, interface="latent_only")
    items = dataset_items(relay.task)[:4]
    sender = relay.sender_pass(items, PAPER_ARMS["calibrated"]["true_private"])
    assert sender.state.physical_length == LATENT_STEPS
    prompt_rows = torch.tensor([contribution.prompt_rows for contribution in sender.contributions])
    latent_rows = LATENT_STEPS * SENDER_COUNT
    assert (
        sender.state.next_position_ids.tolist() == (prompt_rows.sum(dim=0) + latent_rows).tolist()
    )
    assert [contribution.cache_rows_after for contribution in sender.contributions] == [
        contribution.padded_rows_added + (0 if index == 0 else LATENT_STEPS)
        for index, contribution in enumerate(sender.contributions)
    ]


def test_no_relay_decodes_without_a_cache(tmp_path: Path, tiny_qwen3: Path) -> None:
    relay = _relay(tmp_path, tiny_qwen3, interface="full_cache")
    items = dataset_items(relay.task)[:4]
    no_relay = PAPER_ARMS["natural"]["no_relay"]
    receiver = relay.receiver_pass(items, no_relay, None, sampling_seeds=None)
    assert [result.cache_transform_event for result in receiver.results] == [None] * 4
    assert all(result.generation.token_ids for result in receiver.results)


@pytest.mark.parametrize(("head_dim", "expected"), [(None, 16), (32, 32)])
def test_the_kv_shape_takes_the_declared_head_dim_over_the_fallback(
    head_dim: int | None, expected: int
) -> None:
    config = PretrainedConfig(
        num_hidden_layers=3, num_key_value_heads=2, hidden_size=64, num_attention_heads=4
    )
    if head_dim is not None:
        config.head_dim = head_dim
    shape = kv_shape(config, torch.bfloat16)
    assert (shape.num_layers, shape.num_kv_heads, shape.head_dim) == (3, 2, expected)
    assert (shape.bytes_per_element, shape.dtype) == (2, "bfloat16")


def _canned_generate(
    generated: list[list[int]], calls: list[dict[str, Any]]
) -> Callable[..., GenerateDecoderOnlyOutput]:
    def generate(**kwargs: Any) -> GenerateDecoderOnlyOutput:
        calls.append(kwargs)
        return GenerateDecoderOnlyOutput(
            sequences=cast(
                torch.LongTensor, torch.cat([kwargs["input_ids"], torch.tensor(generated)], dim=1)
            )
        )

    return generate


DECODING_ARGUMENTS = frozenset(
    {
        "input_ids",
        "attention_mask",
        "max_new_tokens",
        "pad_token_id",
        "return_dict_in_generate",
        "output_scores",
        "past_key_values",
        "cache_position",
        "stopping_criteria",
        "semantic_position_offset",
    }
)
"""What ``generate_text`` passes whatever the sampling."""


def _two_prompts(relay: LatentMASRelay) -> tuple[torch.Tensor, torch.Tensor]:
    return relay.backbone.encode(["first prompt", "second"])


def test_relay_text_counts_the_tokenizer_eos_and_decodes_the_whole_row(
    tmp_path: Path, tiny_qwen3: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    relay = _relay(tmp_path, tiny_qwen3, interface="full_cache")
    tokenizer = relay.backbone.tokenizer
    checkpoint_only_eos = 258
    assert checkpoint_only_eos not in (tokenizer.eos_token_id, tokenizer.pad_token_id)
    monkeypatch.setattr(
        relay.backbone.model.generation_config, "eos_token_id", [checkpoint_only_eos]
    )
    ordinary = tokenizer.encode("i", add_special_tokens=False)[0]
    calls: list[dict[str, Any]] = []
    canned = _canned_generate(
        [[ordinary, checkpoint_only_eos], [tokenizer.eos_token_id, ordinary]], calls
    )
    stop_sets: list[object] = []

    def generate(**kwargs: Any) -> GenerateDecoderOnlyOutput:
        generation_config = relay.backbone.model.generation_config
        stop_sets.append(None if generation_config is None else generation_config.eos_token_id)
        return canned(**kwargs)

    monkeypatch.setattr(relay.backbone.model, "generate", generate)
    input_ids, attention_mask = _two_prompts(relay)
    batch = generate_text(
        relay.backbone,
        input_ids,
        attention_mask,
        cache_state=None,
        decoding=Decoding(max_new_tokens=2),
        sampling_seeds=None,
    )
    (kwargs,) = calls
    assert "eos_token_id" not in kwargs
    assert stop_sets == [[checkpoint_only_eos]]
    capped, ended = batch.generations
    assert (capped.token_ids, capped.cap_hit) == ((ordinary, checkpoint_only_eos), True)
    assert (ended.token_ids, ended.cap_hit) == ((tokenizer.eos_token_id,), False)
    assert ended.text == "i"


@pytest.mark.parametrize("mode", ["greedy", "shared", "per_instance"])
def test_the_decoder_receives_the_sampling_arguments(
    tmp_path: Path, tiny_qwen3: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    relay = _relay(tmp_path, tiny_qwen3, interface="full_cache")
    sampling = {
        "greedy": None,
        "shared": Sampling(temperature=0.6, top_p=0.95),
        "per_instance": Sampling(temperature=0.6, top_p=0.95, per_instance=True),
    }[mode]
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(relay.backbone.model, "generate", _canned_generate([[5], [5]], calls))
    input_ids, attention_mask = _two_prompts(relay)
    generate_text(
        relay.backbone,
        input_ids,
        attention_mask,
        cache_state=None,
        decoding=Decoding(max_new_tokens=1, sampling=sampling),
        sampling_seeds=(1, 2) if mode == "per_instance" else None,
    )
    (kwargs,) = calls
    greedy = {"do_sample": False, "num_beams": 1, "temperature": None, "top_p": None, "top_k": None}
    received = {key: value for key, value in kwargs.items() if key not in DECODING_ARGUMENTS}
    if mode == "shared":
        assert received == {"do_sample": True, "temperature": 0.6, "top_p": 0.95}
        return
    processors = received.pop("logits_processor", None)
    assert received == greedy
    if mode == "greedy":
        assert processors is None
    else:
        assert processors is not None
        (sampler,) = processors
        reference = PerInstanceTopPSampler(
            (1, 2), temperature=0.6, top_p=0.95, device=torch.device("cpu")
        )
        varied = list(torch.randn(8, 2, 6, generator=torch.Generator().manual_seed(0)))
        # At temperature 0.6 the second token holds 4.9%, which top-p 0.95 cuts.
        top_p_edge = [torch.tensor([[1.78, 0.0], [1.78, 0.0]])] * 64
        step_ids = torch.zeros(2, 1, dtype=torch.long)
        for scores in varied + top_p_edge:
            assert torch.equal(sampler(step_ids, scores), reference(step_ids, scores))

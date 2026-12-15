from __future__ import annotations

import torch

from kv_relay_audit.contracts.experiment import Sampling
from kv_relay_audit.relay.sampling import PerInstanceTopPSampler, sampling_seeds
from kv_relay_audit.seeds import receiver_sampling_seed

CPU = torch.device("cpu")


def test_a_rows_draw_does_not_depend_on_the_other_rows() -> None:
    scores = torch.randn(3, 50, generator=torch.Generator().manual_seed(0))
    seeds = [receiver_sampling_seed(42, f"example-{row}") for row in range(3)]
    batch = PerInstanceTopPSampler(seeds, temperature=0.6, top_p=0.95, device=CPU)(
        torch.zeros(3, 1, dtype=torch.long), scores
    )
    alone = PerInstanceTopPSampler(seeds[2:], temperature=0.6, top_p=0.95, device=CPU)(
        torch.zeros(1, 1, dtype=torch.long), scores[2:]
    )
    assert batch[2].argmax() == alone[0].argmax()
    assert torch.isfinite(batch).sum(dim=-1).tolist() == [1, 1, 1]


def test_seeds_depend_on_the_receiver_seed_and_the_example() -> None:
    assert receiver_sampling_seed(42, "a") == receiver_sampling_seed(42, "a")
    assert receiver_sampling_seed(42, "a") != receiver_sampling_seed(43, "a")
    assert receiver_sampling_seed(42, "a") != receiver_sampling_seed(42, "b")


def test_only_per_instance_sampling_has_per_example_seeds() -> None:
    shared = Sampling(temperature=0.6, top_p=0.95)
    per_instance = Sampling(temperature=0.6, top_p=0.95, per_instance=True)
    assert sampling_seeds(None, 42, ["a"]) is None
    assert sampling_seeds(shared, 42, ["a"]) is None
    assert sampling_seeds(per_instance, 42, ["a", "b"]) == (
        receiver_sampling_seed(42, "a"),
        receiver_sampling_seed(42, "b"),
    )


def test_each_rows_generator_advances_with_every_step() -> None:
    seeds, steps = (1, 2), 8
    sampler = PerInstanceTopPSampler(seeds, temperature=1.0, top_p=1.0, device=CPU)
    uniform = torch.zeros(len(seeds), 4)
    draws = torch.stack(
        [sampler(torch.zeros(2, 1, dtype=torch.long), uniform).argmax(dim=-1) for _ in range(steps)]
    )
    for row, seed in enumerate(seeds):
        generator = torch.Generator().manual_seed(seed)
        expected = [
            int(torch.multinomial(torch.full((4,), 0.25), 1, generator=generator))
            for _ in range(steps)
        ]
        assert draws[:, row].tolist() == expected

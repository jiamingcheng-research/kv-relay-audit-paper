"""Per-example sampling and per-batch random cache seeds."""

import random


def receiver_sampling_seed(receiver_seed: int, example_id: str) -> int:
    """The seed of ``example_id``'s own generator under per-instance sampling."""
    material = f"{receiver_seed}\0{example_id}".encode()
    return random.Random(int.from_bytes(material, byteorder="big", signed=False)).getrandbits(64)


def cache_transform_seed(intervention_seed: int, batch_index: int) -> int:
    return intervention_seed + batch_index

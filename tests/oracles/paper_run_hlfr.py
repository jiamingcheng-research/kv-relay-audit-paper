"""The bolt-on experiment as the paper's runs ran it, kept as a test oracle.

A port of ``hlfr.py``, ``hlfr_generation.py``, ``hlfr_random_token.py`` and the batch
loops of ``run_hlfr_cell.py`` and ``run_hlfr_random_token_control.py`` from the
archived code the reported runs ran (its prompts are in ``paper_run_hlfr_prompts``):
same operations in the same order, on a stock Transformers model and tokenizer
instead of the LatentMAS model wrapper, which rendered chats with thinking disabled
and tokenized them left-padded without special tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from tests.oracles.paper_run_hlfr_prompts import critic_messages, draft_messages, editor_messages

CONDITIONS = ("null", "visible", "hidden", "shuffled")


@dataclass(frozen=True)
class Wrapper:
    model: Any
    tokenizer: Any

    @property
    def device(self) -> torch.device:
        return self.model.device

    def prepare_chat_batch(self, batch_messages: list[list[dict[str, str]]]) -> Any:
        prompts = [
            self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for messages in batch_messages
        ]
        self.tokenizer.padding_side = "left"
        encoded = self.tokenizer(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        )
        return encoded["input_ids"].to(self.device), encoded["attention_mask"].to(self.device)


class SuppressedAlternativeRecorder(LogitsProcessor):
    def __init__(self, alternative_count: int) -> None:
        self.alternative_count = alternative_count
        self._token_ids: list[torch.Tensor] = []
        self._scores: list[torch.Tensor] = []

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        values, token_ids = torch.topk(scores, k=self.alternative_count + 1, dim=-1)
        self._token_ids.append(token_ids[:, 1:].detach().to("cpu"))
        self._scores.append(values[:, 1:].detach().to(device="cpu", dtype=torch.float32))
        return scores

    def stacked(self) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.stack(self._token_ids, dim=1), torch.stack(self._scores, dim=1)


@dataclass(frozen=True)
class GenerationBatch:
    texts: tuple[str, ...]
    token_ids: tuple[tuple[int, ...], ...]
    suppressed_token_ids: torch.Tensor | None = None
    suppressed_scores: torch.Tensor | None = None


def _canonical_token_ids(
    token_ids: torch.Tensor, *, eos_token_ids: frozenset[int], pad_token_id: int | None
) -> tuple[int, ...]:
    canonical: list[int] = []
    for value in token_ids.tolist():
        token_id = int(value)
        if token_id in eos_token_ids:
            canonical.append(token_id)
            break
        if pad_token_id is not None and token_id == pad_token_id:
            break
        canonical.append(token_id)
    return tuple(canonical)


def _generate(
    wrapper: Wrapper,
    *,
    attention_mask: torch.Tensor,
    max_new_tokens: int,
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor | None,
    suppressed_alternatives: int,
) -> GenerationBatch:
    tokenizer = wrapper.tokenizer
    generation_eos = wrapper.model.generation_config.eos_token_id
    eos_token_ids = (generation_eos,) if type(generation_eos) is int else tuple(generation_eos)
    pad_token_id = tokenizer.pad_token_id
    recorder = (
        SuppressedAlternativeRecorder(suppressed_alternatives) if suppressed_alternatives else None
    )
    kwargs: dict[str, object] = {
        "attention_mask": attention_mask,
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "num_beams": 1,
        "temperature": None,
        "top_p": None,
        "top_k": None,
        "pad_token_id": pad_token_id,
        "eos_token_id": list(eos_token_ids),
        "return_dict_in_generate": True,
        "output_scores": False,
        "use_cache": True,
    }
    prefix_width = 0
    if input_ids is not None:
        kwargs["input_ids"] = input_ids
        prefix_width = input_ids.shape[1]
    else:
        kwargs["inputs_embeds"] = inputs_embeds
    if recorder is not None:
        kwargs["logits_processor"] = LogitsProcessorList([recorder])
    with torch.no_grad():
        output = wrapper.model.generate(**kwargs)
    continuation = output.sequences[:, prefix_width:]
    token_rows = tuple(
        _canonical_token_ids(row, eos_token_ids=frozenset(eos_token_ids), pad_token_id=pad_token_id)
        for row in continuation
    )
    texts = tuple(
        tokenizer.decode(list(row), skip_special_tokens=True).strip() for row in token_rows
    )
    suppressed_ids = None
    suppressed_scores = None
    if recorder is not None:
        suppressed_ids, suppressed_scores = recorder.stacked()
    return GenerationBatch(
        texts=texts,
        token_ids=token_rows,
        suppressed_token_ids=suppressed_ids,
        suppressed_scores=suppressed_scores,
    )


def uniform_step_indices(step_count: int, slot_count: int) -> tuple[int, ...]:
    if slot_count == 1:
        return (step_count - 1,)
    return tuple(
        round(slot_index * (step_count - 1) / (slot_count - 1)) for slot_index in range(slot_count)
    )


def build_dense_slots(
    *,
    suppressed_token_ids: torch.Tensor,
    suppressed_scores: torch.Tensor,
    generated_token_counts: tuple[int, ...],
    embedding: torch.nn.Embedding,
    slot_count: int,
) -> torch.Tensor:
    _, recorded_steps, _ = suppressed_token_ids.shape
    selected_ids: list[torch.Tensor] = []
    selected_scores: list[torch.Tensor] = []
    for row, generated_count in enumerate(generated_token_counts):
        active_steps = min(generated_count, recorded_steps)
        indices = torch.tensor(
            uniform_step_indices(active_steps, slot_count),
            dtype=torch.long,
            device=suppressed_token_ids.device,
        )
        selected_ids.append(suppressed_token_ids[row].index_select(0, indices))
        selected_scores.append(suppressed_scores[row].index_select(0, indices))

    token_ids = torch.stack(selected_ids).to(device=embedding.weight.device)
    scores = torch.stack(selected_scores).to(device=embedding.weight.device, dtype=torch.float32)
    alternatives = embedding(token_ids)
    weights = torch.softmax(scores, dim=-1).to(dtype=alternatives.dtype)
    slots = (alternatives * weights.unsqueeze(-1)).sum(dim=-2)
    target_norms = (alternatives.to(torch.float32).norm(dim=-1) * weights.to(torch.float32)).sum(
        dim=-1, keepdim=True
    )
    slot_norms = slots.to(torch.float32).norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return slots * (target_norms / slot_norms).to(slots.dtype)


def append_slots(
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    embedding: torch.nn.Embedding,
    slots: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    prompt_embeddings = embedding(input_ids)
    rows: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    slot_mask = attention_mask.new_ones((slots.shape[1],))
    for row in range(input_ids.shape[0]):
        rows.append(torch.cat([prompt_embeddings[row], slots[row].to(prompt_embeddings.dtype)]))
        masks.append(torch.cat([attention_mask[row], slot_mask], dim=0))
    return torch.stack(rows), torch.stack(masks)


def rotate_within_batch(
    slots: torch.Tensor, example_ids: tuple[str, ...]
) -> tuple[torch.Tensor, tuple[str, ...]]:
    source_indices = tuple((index + 1) % len(example_ids) for index in range(len(example_ids)))
    index_tensor = torch.tensor(source_indices, device=slots.device)
    return slots.index_select(0, index_tensor), tuple(
        example_ids[index] for index in source_indices
    )


def random_token_slots(
    *,
    tokenizer: Any,
    embedding: torch.nn.Embedding,
    batch_size: int,
    slot_count: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    special_token_ids = frozenset(int(token_id) for token_id in tokenizer.all_special_ids)
    vocabulary_token_ids = tuple(
        sorted(
            {
                int(token_id)
                for token_id in tokenizer.get_vocab().values()
                if 0 <= int(token_id) < embedding.num_embeddings
                and int(token_id) not in special_token_ids
            }
        )
    )
    candidates = torch.tensor(vocabulary_token_ids, dtype=torch.long)
    candidate_indices = torch.randint(
        len(vocabulary_token_ids), (batch_size, slot_count), generator=generator
    )
    token_ids = candidates[candidate_indices]
    with torch.no_grad():
        slots = embedding(token_ids.to(device=embedding.weight.device))
    return token_ids, slots


@dataclass(frozen=True)
class Caps:
    draft: int
    critic: int
    editor: int
    slots: int
    alternatives: int


def run_batch(
    *,
    task: str,
    questions: list[str],
    example_ids: tuple[str, ...],
    receiver: Wrapper,
    critic: Wrapper,
    caps: Caps,
) -> dict[str, GenerationBatch]:
    """The draft, critic and every condition's editor generations of one batch."""
    draft_ids, draft_mask = receiver.prepare_chat_batch(
        [draft_messages(question=question, task=task) for question in questions]
    )
    draft = _generate(
        receiver,
        input_ids=draft_ids,
        inputs_embeds=None,
        attention_mask=draft_mask,
        max_new_tokens=caps.draft,
        suppressed_alternatives=0,
    )
    critic_ids, critic_mask = critic.prepare_chat_batch(
        [
            critic_messages(question=question, draft=draft.texts[index], task=task)
            for index, question in enumerate(questions)
        ]
    )
    critique = _generate(
        critic,
        input_ids=critic_ids,
        inputs_embeds=None,
        attention_mask=critic_mask,
        max_new_tokens=caps.critic,
        suppressed_alternatives=caps.alternatives,
    )
    assert critique.suppressed_token_ids is not None
    assert critique.suppressed_scores is not None
    receiver_embedding = receiver.model.get_input_embeddings()
    hidden_slots = build_dense_slots(
        suppressed_token_ids=critique.suppressed_token_ids,
        suppressed_scores=critique.suppressed_scores,
        generated_token_counts=tuple(len(row) for row in critique.token_ids),
        embedding=receiver_embedding,
        slot_count=caps.slots,
    )
    shuffled_slots, _ = rotate_within_batch(hidden_slots, example_ids)
    zero_slots = torch.zeros_like(hidden_slots)

    batches = {"draft": draft, "critic": critique}
    for condition in CONDITIONS:
        editor_ids, editor_mask = receiver.prepare_chat_batch(
            [
                editor_messages(
                    question=question,
                    draft=draft.texts[index],
                    task=task,
                    visible_critique=(critique.texts[index] if condition == "visible" else None),
                    latent_slots=(caps.slots if condition in {"null", "hidden", "shuffled"} else 0),
                )
                for index, question in enumerate(questions)
            ]
        )
        if condition == "visible":
            batches[condition] = _generate(
                receiver,
                input_ids=editor_ids,
                inputs_embeds=None,
                attention_mask=editor_mask,
                max_new_tokens=caps.editor,
                suppressed_alternatives=0,
            )
            continue
        slots = {"null": zero_slots, "hidden": hidden_slots, "shuffled": shuffled_slots}[condition]
        editor_embeds, editor_slot_mask = append_slots(
            input_ids=editor_ids,
            attention_mask=editor_mask,
            embedding=receiver_embedding,
            slots=slots,
        )
        batches[condition] = _generate(
            receiver,
            input_ids=None,
            inputs_embeds=editor_embeds,
            attention_mask=editor_slot_mask,
            max_new_tokens=caps.editor,
            suppressed_alternatives=0,
        )
    return batches


def run_random_token_batch(
    *,
    task: str,
    questions: list[str],
    drafts: list[str],
    receiver: Wrapper,
    caps: Caps,
    generator: torch.Generator,
) -> tuple[torch.Tensor, GenerationBatch]:
    editor_ids, editor_mask = receiver.prepare_chat_batch(
        [
            editor_messages(
                question=question, draft=drafts[index], task=task, latent_slots=caps.slots
            )
            for index, question in enumerate(questions)
        ]
    )
    receiver_embedding = receiver.model.get_input_embeddings()
    token_ids, embeddings = random_token_slots(
        tokenizer=receiver.tokenizer,
        embedding=receiver_embedding,
        batch_size=len(questions),
        slot_count=caps.slots,
        generator=generator,
    )
    editor_embeds, editor_slot_mask = append_slots(
        input_ids=editor_ids,
        attention_mask=editor_mask,
        embedding=receiver_embedding,
        slots=embeddings,
    )
    return token_ids, _generate(
        receiver,
        input_ids=None,
        inputs_embeds=editor_embeds,
        attention_mask=editor_slot_mask,
        max_new_tokens=caps.editor,
        suppressed_alternatives=0,
    )

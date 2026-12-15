"""Run the bolt-on experiment batch by batch into a ledger, and its random-token follow-up
from the experiment's ledger.

Every condition edits the same drafts, and the hidden and shuffled conditions read
slots built from the same critic traces.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import torch
from transformers import LogitsProcessor

from kv_relay_audit.backbone.loading import Backbone
from kv_relay_audit.backbone.positions import active_rows
from kv_relay_audit.chat import ChatMessage
from kv_relay_audit.contracts.hlfr import (
    CONDITIONS,
    RANDOM_TOKEN,
    BatchWallTime,
    Condition,
    Draft,
    EditorOutcome,
    Generation,
    GenerationCall,
    HLFRExperimentRecord,
    HLFRExperimentSpec,
    HLFRIdentity,
    HLFRRunConfig,
    RandomTokenRecord,
)
from kv_relay_audit.hlfr.generation import GreedyBatch, generate_greedy
from kv_relay_audit.hlfr.prompts import critic_messages, draft_messages, editor_messages
from kv_relay_audit.hlfr.scoring import AnswerParser, score_edit
from kv_relay_audit.hlfr.slots import (
    SuppressedAlternatives,
    append_slots,
    dense_slots,
    random_token_slots,
    random_token_vocabulary,
    rotate_within_batch,
)
from kv_relay_audit.hlfr.task_rules import TASK_RULES, HLFRItem
from kv_relay_audit.tasks.answers import answer_matches


def require_shared_vocabulary(editor: Backbone, critic: Backbone) -> None:
    """The critic's token ids index the editor's embedding table."""
    if editor.tokenizer.get_vocab() != critic.tokenizer.get_vocab():
        raise ValueError(f"{editor.spec.model} and {critic.spec.model} have different vocabularies")


@dataclass(frozen=True)
class _EditorEvidence:
    """What the editor reads besides the question and the draft: the critic's reports as
    text, continuous slots after its prompt, or neither."""

    critiques: Sequence[str] | None = None
    slots: torch.Tensor | None = None
    """``[batch, slot_count, hidden]``."""
    slot_sources: Sequence[str] | None = None
    """The example each row's slots were built from, for slots built from critic traces."""

    def slot_source(self, row: int) -> str | None:
        return None if self.slot_sources is None else self.slot_sources[row]


def _identity(config: HLFRRunConfig, example_id: str, batch_index: int) -> HLFRIdentity:
    experiment = config.experiment
    return HLFRIdentity(
        task=experiment.task.name,
        split=experiment.task.split,
        example_id=example_id,
        batch_index=batch_index,
        model=experiment.editor.model,
        seed=experiment.seed,
        config=config,
    )


def _generate_chats(
    backbone: Backbone,
    chats: Sequence[list[ChatMessage]],
    *,
    max_new_tokens: int,
    slots: torch.Tensor | None = None,
    logits_processor: LogitsProcessor | None = None,
) -> GreedyBatch:
    """Greedy generations after the rendered ``chats``, and after ``slots`` if given;
    a generation's input tokens are its prompt's, the slots excluded."""
    input_ids, attention_mask = backbone.encode([backbone.render_chat(chat) for chat in chats])
    input_tokens = active_rows(attention_mask)
    decode_ids: torch.Tensor | None = input_ids
    inputs_embeds: torch.Tensor | None = None
    if slots is not None:
        decode_ids = None
        inputs_embeds, attention_mask = append_slots(
            input_ids=input_ids,
            attention_mask=attention_mask,
            embedding=backbone.input_embedding,
            slots=slots,
        )
    return generate_greedy(
        backbone,
        input_ids=decode_ids,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        input_tokens=input_tokens,
        logits_processor=logits_processor,
    )


def _draft(
    experiment: HLFRExperimentSpec, editor: Backbone, questions: Sequence[str]
) -> GreedyBatch:
    chats = [
        draft_messages(
            system_message=experiment.editor.system_message,
            task=experiment.task.name,
            question=question,
        )
        for question in questions
    ]
    return _generate_chats(editor, chats, max_new_tokens=experiment.decoding.draft_max_new_tokens)


def _critique(
    experiment: HLFRExperimentSpec,
    critic: Backbone,
    editor: Backbone,
    *,
    questions: Sequence[str],
    drafts: Sequence[str],
) -> tuple[GreedyBatch, torch.Tensor]:
    """The critic's reports, and the hidden slots built in the editor's embedding space
    from the alternatives the critic suppressed at each step."""
    alternatives = SuppressedAlternatives(experiment.slots.alternatives)
    chats = [
        critic_messages(
            system_message=experiment.critic.system_message,
            task=experiment.task.name,
            question=question,
            draft=draft,
        )
        for question, draft in zip(questions, drafts, strict=True)
    ]
    reports = _generate_chats(
        critic,
        chats,
        max_new_tokens=experiment.decoding.critic_max_new_tokens,
        logits_processor=alternatives,
    )
    alternative_ids, alternative_scores = alternatives.traces()
    hidden_slots = dense_slots(
        token_ids=alternative_ids,
        scores=alternative_scores,
        generated_token_counts=tuple(len(report.token_ids) for report in reports.generations),
        embedding=editor.input_embedding,
        slot_count=experiment.slots.count,
    )
    return reports, hidden_slots


def _evidence_by_condition(
    reports: GreedyBatch, hidden_slots: torch.Tensor, example_ids: tuple[str, ...]
) -> dict[Condition, _EditorEvidence]:
    shuffled_slots, shuffled_sources = rotate_within_batch(hidden_slots, example_ids)
    return {
        "null": _EditorEvidence(slots=torch.zeros_like(hidden_slots)),
        "visible": _EditorEvidence(critiques=[report.text for report in reports.generations]),
        "hidden": _EditorEvidence(slots=hidden_slots, slot_sources=example_ids),
        "shuffled": _EditorEvidence(slots=shuffled_slots, slot_sources=shuffled_sources),
    }


def _edit(
    experiment: HLFRExperimentSpec,
    editor: Backbone,
    *,
    questions: Sequence[str],
    drafts: Sequence[str],
    evidence: _EditorEvidence,
) -> GreedyBatch:
    slots = evidence.slots
    chats = [
        editor_messages(
            system_message=experiment.editor.system_message,
            task=experiment.task.name,
            question=question,
            draft=draft,
            visible_critique=None if evidence.critiques is None else evidence.critiques[row],
            latent_slots=0 if slots is None else slots.shape[1],
        )
        for row, (question, draft) in enumerate(zip(questions, drafts, strict=True))
    ]
    return _generate_chats(
        editor, chats, max_new_tokens=experiment.decoding.editor_max_new_tokens, slots=slots
    )


def _editor_outcome(
    generation: Generation,
    *,
    parse: AnswerParser,
    draft_prediction: str | None,
    gold: str,
    slot_source_example_id: str | None,
) -> EditorOutcome:
    score = score_edit(generation.text, parse=parse, draft_prediction=draft_prediction, gold=gold)
    return EditorOutcome(
        decision=score.decision,
        checked_prediction=score.checked_prediction,
        prediction=score.prediction,
        correct=score.correct,
        slot_source_example_id=slot_source_example_id,
        generation=generation,
    )


def _experiment_record(
    config: HLFRRunConfig,
    item: HLFRItem,
    *,
    parse: AnswerParser,
    row: int,
    batch_index: int,
    draft: GreedyBatch,
    draft_prediction: str | None,
    reports: GreedyBatch,
    edits: Mapping[Condition, GreedyBatch],
    evidence: Mapping[Condition, _EditorEvidence],
    batch: BatchWallTime,
) -> HLFRExperimentRecord:
    return HLFRExperimentRecord(
        identity=_identity(config, item.example_id, batch_index),
        question=item.question,
        gold=item.gold,
        draft=Draft(
            prediction=draft_prediction,
            correct=answer_matches(draft_prediction, item.gold),
            generation=draft.generations[row],
        ),
        critic=reports.generations[row],
        conditions={
            condition: _editor_outcome(
                edits[condition].generations[row],
                parse=parse,
                draft_prediction=draft_prediction,
                gold=item.gold,
                slot_source_example_id=evidence[condition].slot_source(row),
            )
            for condition in CONDITIONS
        },
        batch=batch,
    )


def _run_experiment_batch(
    *,
    config: HLFRRunConfig,
    editor: Backbone,
    critic: Backbone,
    items: Sequence[HLFRItem],
    batch_index: int,
) -> list[HLFRExperimentRecord]:
    experiment = config.experiment
    parse = TASK_RULES[experiment.task.name].parse_answer
    questions = [item.question for item in items]
    draft = _draft(experiment, editor, questions)
    draft_texts = [generation.text for generation in draft.generations]
    draft_predictions = [parse(text) for text in draft_texts]
    reports, hidden_slots = _critique(
        experiment, critic, editor, questions=questions, drafts=draft_texts
    )
    evidence = _evidence_by_condition(
        reports, hidden_slots, tuple(item.example_id for item in items)
    )
    edits = {
        condition: _edit(
            experiment,
            editor,
            questions=questions,
            drafts=draft_texts,
            evidence=evidence[condition],
        )
        for condition in CONDITIONS
    }
    wall_sec: dict[GenerationCall, float] = {
        "draft": draft.wall_sec,
        "critic": reports.wall_sec,
        **{condition: edited.wall_sec for condition, edited in edits.items()},
    }
    batch = BatchWallTime(size=len(items), wall_sec=wall_sec)
    return [
        _experiment_record(
            config,
            item,
            parse=parse,
            row=row,
            batch_index=batch_index,
            draft=draft,
            draft_prediction=draft_predictions[row],
            reports=reports,
            edits=edits,
            evidence=evidence,
            batch=batch,
        )
        for row, item in enumerate(items)
    ]


def run_hlfr_experiment(
    *,
    config: HLFRRunConfig,
    editor: Backbone,
    critic: Backbone,
    batches: Sequence[Sequence[HLFRItem]],
    write: Callable[[HLFRExperimentRecord], None],
) -> None:
    require_shared_vocabulary(editor, critic)
    for batch_index, items in enumerate(batches):
        for record in _run_experiment_batch(
            config=config, editor=editor, critic=critic, items=items, batch_index=batch_index
        ):
            write(record)


def hlfr_experiment_batches(
    experiment: HLFRExperimentSpec, records: Sequence[HLFRExperimentRecord]
) -> tuple[Sequence[HLFRExperimentRecord], ...]:
    """The experiment's ledger records in its batches, which must be complete and in order."""
    for record in records:
        if record.identity.config.experiment != experiment:
            raise ValueError(f"{record.identity.example_id} was run under another experiment spec")
    batch_indices = [record.identity.batch_index for record in records]
    batch_count = len(records) // experiment.batch_size
    expected = [index for index in range(batch_count) for _ in range(experiment.batch_size)]
    if batch_indices != expected:
        raise ValueError(
            f"the ledger does not hold whole batches of {experiment.batch_size}"
            " in order from batch 0"
        )
    return experiment.batched(records)


def run_random_token(
    *,
    config: HLFRRunConfig,
    editor: Backbone,
    batches: Sequence[Sequence[HLFRExperimentRecord]],
    write: Callable[[RandomTokenRecord], None],
) -> None:
    """Edit the experiment's drafts with random-token slots, drawn batch by batch from one
    generator seeded with the experiment's seed."""
    experiment = config.experiment
    parse = TASK_RULES[experiment.task.name].parse_answer
    generator = torch.Generator(device="cpu").manual_seed(experiment.seed)
    embedding = editor.input_embedding
    vocabulary = random_token_vocabulary(editor.tokenizer, embedding)
    for sources in batches:
        random_slots = random_token_slots(
            vocabulary=vocabulary,
            embedding=embedding,
            batch_size=len(sources),
            slot_count=experiment.slots.count,
            generator=generator,
        )
        edited = _edit(
            experiment,
            editor,
            questions=[source.question for source in sources],
            drafts=[source.draft.generation.text for source in sources],
            evidence=_EditorEvidence(slots=random_slots.embeddings),
        )
        batch = BatchWallTime(size=len(sources), wall_sec={RANDOM_TOKEN: edited.wall_sec})
        for row, source in enumerate(sources):
            write(
                RandomTokenRecord(
                    identity=_identity(
                        config, source.identity.example_id, source.identity.batch_index
                    ),
                    prefix_token_ids=tuple(random_slots.token_ids[row].tolist()),
                    outcome=_editor_outcome(
                        edited.generations[row],
                        parse=parse,
                        draft_prediction=source.draft.prediction,
                        gold=source.gold,
                        slot_source_example_id=None,
                    ),
                    batch=batch,
                )
            )

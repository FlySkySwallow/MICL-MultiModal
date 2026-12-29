"""Outcome filtering and assistant-only training examples for ActICL SFT."""

from __future__ import annotations

import math
import json

from src.acticl.actions import Acquisition, Action, Budgets
from src.acticl.rollout import acquisition_messages, answering_messages


def caption_threshold(query: dict, cider_context) -> float | None:
    references = [str(value) for value in query["answers"] if str(value).strip()]
    if len(references) < 2:
        return None
    # Leave each reference out in turn so the cutoff is independent of its order.
    scores = [
        cider_context.score(ref, references[:i] + references[i + 1:])
        for i, ref in enumerate(references)
    ]
    return 0.5 * math.fsum(scores) / len(scores)


def accepted_answer(record: dict, query: dict, cider_context) -> dict | None:
    if (
        record["dry_run"] or not record["committed"] or not record["context_demo_ids"]
        or not record["steps"] or any(not event["ok"] for event in record["steps"])
    ):
        return None
    budget = Budgets(**record["budgets"])
    if len(record["steps"]) > budget.calls or record["tokens_acq"] > budget.acquisition:
        return None
    if record["tokens_ctx"] > budget.context:
        return None
    if record["requested"] is not None and len(record["context_demo_ids"]) != record["requested"]:
        return None
    candidates = record.get("answer_candidates") or [record["answer"]]
    candidates = [a for a in candidates if a and a["extracted"] and a["pred_raw"].strip()]
    if query["dataset"] == "flickr30k":
        threshold = caption_threshold(query, cider_context)
        candidates = [a for a in candidates if threshold is not None and a["score"] > 0 and a["score"] >= threshold]
    else:
        candidates = [a for a in candidates if a["correct"] is True]
    return max(candidates, key=lambda a: a["score"]) if candidates else None


def sft_targets(record: dict, answer: dict, tokenizer, max_length: int) -> list[tuple[int, str]] | None:
    targets = [(event["input_tokens"], json.dumps(event["call"], ensure_ascii=False))
               for event in record["steps"]]
    targets.append((record["answering_tokens"]["input"], answer["pred_raw"]))
    if any(size + len(tokenizer.encode(text, add_special_tokens=False)) + 1 > max_length
           for size, text in targets):
        return None
    return targets


def sft_signature(record: dict, targets: list[tuple[int, str]]) -> tuple:
    return (record["query_id"], record["requested"], tuple(record["preview_demo_ids"]),
            tuple(text for _, text in targets))


def add_supervision(batch, target: str, tokenizer, max_length: int):
    """Append one assistant response and mask every prompt and vision token."""
    import torch

    if not target.strip():
        raise ValueError("SFT target is empty")
    ids = tokenizer.encode(target, add_special_tokens=False)
    if not ids or tokenizer.eos_token_id is None:
        raise ValueError("SFT target must have tokens and an EOS")
    if tokenizer.eos_token_id in ids:
        raise ValueError("SFT target includes an embedded stop token")
    ids.append(tokenizer.eos_token_id)
    tokens = batch["input_ids"]
    if tokens.shape[0] != 1 or tokens.shape[1] + len(ids) > max_length:
        raise ValueError("Whole supervised exchange does not fit the training window")
    target_ids = torch.tensor([ids], dtype=tokens.dtype)
    labels = torch.cat((torch.full_like(tokens, -100), target_ids), dim=1)
    inputs = dict(batch)
    inputs["input_ids"] = torch.cat((tokens, target_ids), dim=1)
    mask = inputs["attention_mask"]
    inputs["attention_mask"] = torch.cat((mask, mask.new_ones((1, len(ids)))), dim=1)
    if "mm_token_type_ids" in inputs:
        types = inputs["mm_token_type_ids"]
        inputs["mm_token_type_ids"] = torch.cat((types, types.new_zeros((1, len(ids)))), dim=1)
    return inputs, labels


def encode_trajectory(record, query, demos, backend, max_length: int):
    """Replay the observed tool results and teach each call in its original context."""
    tokenizer = backend.processor.tokenizer
    budget = Budgets(**record["budgets"])
    _, base_tokens = backend.prepare(answering_messages(query, []))
    observed = record["preview_demo_ids"]
    step = None

    def search(_goal, _seen):
        return [observed[i - 1] for i in step["result"]["previews"]]

    def context_tokens(examples):
        _, size = backend.prepare(answering_messages(query, examples))
        return size - base_tokens

    state = Acquisition(query, [demos[i] for i in observed], record["requested"],
                        budget, search, context_tokens)
    examples = []
    for step in record["steps"]:
        call = Action(**step["call"])
        target = call.to_json()
        batch, input_tokens = backend.prepare(acquisition_messages(state, tokenizer))
        if input_tokens != step["input_tokens"]:
            raise ValueError(f"Prompt tokens changed since collection for {record['id']}")
        examples.append(add_supervision(batch, target, tokenizer, max_length))
        state.step(target, input_tokens, step["output_tokens"])
        if state.history[-1] != step:
            raise ValueError(f"Tool replay changed the transition for {record['id']}")
    if state.finish_reason is None:
        state.finish_budget()
    if (
        not state.committed or state.finish_reason != record["finish_reason"]
        or [row["id"] for row in state.context()] != record["context_demo_ids"]
        or state.tokens_acq != record["tokens_acq"] or state.tokens_ctx != record["tokens_ctx"]
    ):
        raise ValueError(f"Tool replay changed the commitment for {record['id']}")
    batch, size = backend.prepare(answering_messages(query, state.context()))
    if size != record["answering_tokens"]["input"]:
        raise ValueError(f"Answering prompt tokens changed for {record['id']}")
    examples.append(add_supervision(batch, record["answer_message"]["content"], tokenizer, max_length))
    return examples

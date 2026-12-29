"""Run one ActICL acquisition and a fresh answering call."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

from src.acticl.actions import Acquisition, Action, Budgets
from src.acticl.reward import reward_components
from src.metrics import score_sample
from src.prompt import build_icl_messages

PREVIEW_VISUAL = 64
PREVIEW_TEXT = 128
QUERY_VISUAL = 256
DEMO_VISUAL = 128
QWEN_PATCH_AREA = 28 ** 2

ACQUISITION_INSTRUCTIONS = """Choose examples before answering. Output one tool call as JSON with name and arguments.
Example: {"name":"search","arguments":{"m":"joint","alpha":[{"source":"query","image":1}],"v":"","ell":"questions about colors"}}
search: m is visual (alpha/v), textual (ell) or joint. v describes images, ell describes the task. Disable fields with [] or "".
read arguments: {"index":1}, using an actual unread index. curate arguments: {"add":[1],"remove":[]}, both arrays required. solve arguments: {}. Use only available actions and observed indices."""

def _image(row: dict, limit: int) -> dict:
    return {"type": "image", "image": row["image_abs"], "max_pixels": limit * QWEN_PATCH_AREA}


def _preview(text: str, tokenizer: Any) -> str:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= PREVIEW_TEXT:
        return text
    marker = tokenizer.encode("\n[Text omitted]\n", add_special_tokens=False)
    size = PREVIEW_TEXT - len(marker)
    prefix = size * 3 // 4
    return tokenizer.decode(ids[:prefix] + marker + ids[-(size - prefix):], skip_special_tokens=True)


def acquisition_messages(state: Acquisition, tokenizer: Any) -> list[dict]:
    def text(value: str) -> dict:
        return {"type": "text", "text": value}

    content = [text(ACQUISITION_INSTRUCTIONS + "\nQuery:"), _image(state.query, QUERY_VISUAL),
               text(state.query["question"])]
    if state.acquired:
        example_idx = next(iter(state.acquired))
        ref = json.dumps({"source": "acquired", "index": example_idx, "image": 1}, separators=(",", ":"))
        content.append(text(f"Acquired examples. Optional search image reference: {ref}."))
    for index, row in state.acquired.items():
        retained = "retained" if index in state.retained else "available"
        content.extend([text(f"Index {index} ({retained}):"), _image(row, DEMO_VISUAL),
                        text(f"{row['question']}\nAnswer: {row['answer']}")])
    unread = state.unread()
    if unread:
        content.append(text("Unread previews:"))
    for index, row in unread:
        content.extend([text(f"Index {index}:"), _image(row, PREVIEW_VISUAL),
                        text(_preview(row["question"], tokenizer))])
    if state.history:
        feedback = [{key: value for key, value in event.items() if key not in ("input_tokens", "output_tokens")}
                    for event in state.history]
        content.append(text("History: " + json.dumps(feedback, ensure_ascii=False, separators=(",", ":"))))
    resources = {
        "calls": state.budgets.calls - len(state.history),
        "acquisition_tokens": state.budgets.acquisition - state.tokens_acq,
        "context_tokens": state.budgets.context - state.tokens_ctx,
    }
    if state.requested is not None:
        resources["free_slots"] = state.requested - len(state.retained)
    available = ["search"]
    if unread:
        available.append("read")
    if state.acquired:
        available.append("curate")
    if state.admissible():
        available.append("solve")
    state_line = (
        f"Remaining: {json.dumps(resources)}. Requested: {json.dumps(state.requested)}. "
        f"Available actions: {', '.join(available)}. "
        f"Unread: {[i for i, _ in unread]}. Acquired: {list(state.acquired)}. "
        f"Retained: {sorted(state.retained)}."
    )
    if state.requested is not None and len(state.acquired) < state.requested and unread:
        state_line += " Read more distinct unread indices before curating to meet the count."
    content.append(text(state_line))
    return [{"role": "user", "content": content}]


def answering_messages(query: dict, examples: list[dict]) -> list[dict]:
    messages = build_icl_messages(query, examples, query["dataset"])
    images = [part for part in messages[0]["content"] if part["type"] == "image"]
    for example in images[:-1]:
        example["max_pixels"] = DEMO_VISUAL * QWEN_PATCH_AREA
    images[-1]["max_pixels"] = QUERY_VISUAL * QWEN_PATCH_AREA
    return messages


class QwenBackend:
    def __init__(self, processor, model=None) -> None:
        self.processor = processor
        self.model = model

    def prepare(self, messages: list[dict]):
        from qwen_vl_utils import process_vision_info

        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, _ = process_vision_info(messages)
        batch = self.processor(text=[text], images=images, padding=True, return_tensors="pt")
        return batch, batch["input_ids"].shape[1]

    def generate(self, batch, limit: int, *, temperature: float = 0.0) -> tuple[str, int]:
        import torch

        if self.model is None:
            raise RuntimeError("Generation requires a loaded model")
        batch = batch.to(self.model.device)
        with torch.inference_mode():
            sampling = {"do_sample": False}
            if temperature > 0:
                sampling = {"do_sample": True, "temperature": temperature, "top_p": 0.9}
            output = self.model.generate(**batch, max_new_tokens=limit, min_new_tokens=1, **sampling)
        tokens = output[:, batch["input_ids"].shape[1]:]
        return self.processor.batch_decode(tokens, skip_special_tokens=True)[0].strip(), tokens.shape[1]

    def generate_many(self, inputs, limit: int, *, temperature: float = 0.0):
        import torch

        if len(inputs) == 1:
            return [self.generate(inputs[0], limit, temperature=temperature)]
        if self.model is None:
            raise RuntimeError("Generation requires a loaded model")
        try:
            padded = left_pad_inputs(inputs, self.processor.tokenizer.pad_token_id)
            width = padded["input_ids"].shape[1]
            sampling = {"do_sample": True, "temperature": temperature, "top_p": 0.9} if temperature else {
                "do_sample": False
            }
            with torch.inference_mode():
                sequences = self.model.generate(
                    **{key: value.to(self.model.device) for key, value in padded.items()},
                    max_new_tokens=limit, min_new_tokens=1, **sampling,
                )[:, width:].tolist()
        except torch.OutOfMemoryError:
            pass
        else:
            eos_ids = self.model.generation_config.eos_token_id
            stop_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [])
            lengths = [next((i + 1 for i, token in enumerate(seq) if token in stop_ids), len(seq))
                       for seq in sequences]
            decoded = self.processor.batch_decode(
                [seq[:length] for seq, length in zip(sequences, lengths)], skip_special_tokens=True
            )
            return [(value.strip(), length) for value, length in zip(decoded, lengths)]
        torch.cuda.empty_cache()
        middle = len(inputs) // 2
        return (self.generate_many(inputs[:middle], limit, temperature=temperature)
                + self.generate_many(inputs[middle:], limit, temperature=temperature))


def left_pad_inputs(inputs, pad_token_id: int):
    import torch
    import torch.nn.functional as F

    width = max(batch["input_ids"].shape[1] for batch in inputs)
    padded = {}
    for key in inputs[0]:
        if key in ("input_ids", "attention_mask", "mm_token_type_ids"):
            value = pad_token_id if key == "input_ids" else 0
            padded[key] = torch.cat([
                F.pad(batch[key], (width - batch[key].shape[1], 0), value=value) for batch in inputs
            ])
        else:
            padded[key] = torch.cat([batch[key] for batch in inputs])
    return padded


def scripted_action(state: Acquisition, tokenizer: Any, variant: int = 0) -> Action:
    """Perform an auditable control rollout through the same tools and budgets."""
    target = 1 if state.requested is None else state.requested
    if len(state.retained) == target:
        return Action("solve", {})
    if len(state.acquired) == target:
        return Action("curate", {"add": list(state.acquired), "remove": []})
    unread = state.unread()
    if unread:
        offset = 0 if variant == 0 else variant - 1
        return Action("read", {"index": unread[offset % len(unread)][0]})
    mode = ("joint", "textual", "visual", "joint")[variant % 4]
    return Action("search", {
        "m": mode, "alpha": [] if mode == "textual" else [{"source": "query", "image": 1}], "v": "",
        "ell": "" if mode == "visual" else tokenizer.decode(
            tokenizer.encode(state.query["question"], add_special_tokens=False)[:48]
        ),
    })


def start_acquisition(query, bank, requested, budgets, backend, search) -> Acquisition:
    _, base_tokens = backend.prepare(answering_messages(query, []))
    if base_tokens + budgets.context + budgets.answer_tokens > budgets.window:
        raise ValueError("The answering window cannot accommodate the query and context allowance")
    context_sizes = {(): 0}

    def measure(examples: list[dict]) -> int:
        key = tuple(row["id"] for row in examples)
        if key not in context_sizes:
            _, total = backend.prepare(answering_messages(query, examples))
            context_sizes[key] = total - base_tokens
        return context_sizes[key]

    return Acquisition(query, bank, requested, budgets, search, measure)


def rollout(
    query: dict, bank: list[dict], requested: int | None, budgets: Budgets, backend: QwenBackend,
    search, cider_context, *, policy: str, dry_run: bool,
    variant: int = 0, answer_samples: int = 1, temperature: float = 0.0,
) -> dict:
    if answer_samples < 1 or temperature < 0:
        raise ValueError("Expected a positive answer count and nonnegative temperature")
    tokenizer = backend.processor.tokenizer
    state = start_acquisition(query, bank, requested, budgets, backend, search)
    next_input_tokens = None
    while state.finish_reason is None:
        if len(state.history) >= budgets.calls:
            state.finish_budget()
            break
        batch, size = backend.prepare(acquisition_messages(state, tokenizer))
        if not state.admit(size):
            next_input_tokens = size
            state.finish_budget()
            break
        if policy == "scripted":
            output = scripted_action(state, tokenizer, variant).to_json()
            ids = tokenizer.encode(output, add_special_tokens=False)[:budgets.action_tokens]
            length = len(ids)
            output = tokenizer.decode(ids)
        else:
            if temperature:
                output, length = backend.generate(batch, budgets.action_tokens, temperature=temperature)
            else:
                output, length = backend.generate(batch, budgets.action_tokens)
        state.step(output, size, length)

    candidates = []
    answering_tokens = None
    if state.committed:
        batch, size = backend.prepare(answering_messages(query, state.context()))
        if size + budgets.answer_tokens > budgets.window:
            raise RuntimeError("Committed context exceeds the answering window")
        lengths = []
        for i in range(answer_samples):
            if dry_run:
                answer = query["answer"]
                length = len(tokenizer.encode(answer, add_special_tokens=False))
            elif i and temperature:
                answer, length = backend.generate(batch, budgets.answer_tokens, temperature=temperature)
            else:
                answer, length = backend.generate(batch, budgets.answer_tokens)
            lengths.append(length)
            candidates.append(score_sample(query, answer, query["dataset"], cider_context))
        answering_tokens = {"input": size, "output": lengths[0]}
        if len(lengths) > 1:
            answering_tokens["candidate_outputs"] = lengths
    return record_rollout(state, candidates, answering_tokens, next_input_tokens,
                          policy=policy, dry_run=dry_run, variant=variant, answer_samples=answer_samples)


def record_rollout(state, candidates, answering_tokens, next_input_tokens, *,
                   policy, dry_run, variant, answer_samples, rl_step=None) -> dict:
    scored = max(candidates, key=lambda item: item["score"]) if candidates else None
    scores = [candidate["score"] for candidate in candidates]
    return {
        "query_id": state.query["id"], "dataset": state.query["dataset"], "requested": state.requested,
        "policy": policy, "dry_run": dry_run, "budgets": asdict(state.budgets),
        "finish_reason": state.finish_reason, "committed": state.committed,
        "preview_demo_ids": list(state.seen.values()),
        "acquired_demo_ids": [row["id"] for row in state.acquired.values()],
        "context_demo_ids": [row["id"] for row in state.context()] if state.committed else [],
        "tokens_acq": state.tokens_acq, "tokens_ctx": state.tokens_ctx,
        "next_input_tokens": next_input_tokens,
        "steps": state.history, "answering_tokens": answering_tokens, "answer": scored,
        **({"answer_candidates": candidates, "variant": variant} if answer_samples != 1 or variant else {}),
        **reward_components(state, scores, rl_step=rl_step),
    }


@dataclass
class RolloutJob:
    query: dict
    bank: list[dict]
    requested: int | None
    search: Any
    variant: int


def rollout_model_batch(jobs, budgets, backend, cider_context, *, answer_samples, temperature,
                        policy_sampler=None, rl_step=None):
    """Advance each request separately, but share a model forward within each tool round."""
    tokenizer = backend.processor.tokenizer
    states = [start_acquisition(job.query, job.bank, job.requested, budgets, backend, job.search)
              for job in jobs]
    next_sizes = [None] * len(jobs)
    acquisition_turns = [[] for _ in jobs]
    answering_turns = [[] for _ in jobs]

    def sample_turns(ready, limit, sampling_temperature, captured):
        inputs = [encoded for _, encoded, _ in ready]
        if policy_sampler is None:
            return backend.generate_many(inputs, limit, temperature=sampling_temperature)
        turns = policy_sampler(inputs, limit, temperature=sampling_temperature)
        for (i, _, _), turn in zip(ready, turns, strict=True):
            captured[i].append(turn)
        return [(turn.text, len(turn.tokens)) for turn in turns]

    for _ in range(budgets.calls):
        ready = []
        for i, state in enumerate(states):
            if state.finish_reason is not None:
                continue
            encoded, size = backend.prepare(acquisition_messages(state, tokenizer))
            if not state.admit(size):
                next_sizes[i] = size
                state.finish_budget()
                continue
            ready.append((i, encoded, size))
        if not ready:
            break
        generated = sample_turns(ready, budgets.action_tokens, temperature, acquisition_turns)
        for (i, _, size), (output, length) in zip(ready, generated, strict=True):
            states[i].step(output, size, length)
    ready = []
    for i, state in enumerate(states):
        state.finish_budget()
        if state.committed:
            encoded, size = backend.prepare(answering_messages(state.query, state.context()))
            if size + budgets.answer_tokens > budgets.window:
                raise RuntimeError("Committed context exceeds the answering window")
            ready.append((i, encoded, size))
    answers = [[] for _ in states]
    lengths = [[] for _ in states]
    answering_tokens = [None] * len(states)
    for sample in range(answer_samples):
        if not ready:
            break
        answer_temperature = temperature if (sample or policy_sampler is not None) else 0.0
        generated = sample_turns(ready, budgets.answer_tokens, answer_temperature, answering_turns)
        for (i, _, size), (answer, length) in zip(ready, generated, strict=True):
            query = states[i].query
            answers[i].append(score_sample(query, answer, query["dataset"], cider_context))
            lengths[i].append(length)
            answering_tokens[i] = {"input": size, "output": lengths[i][0]}
            if sample:
                answering_tokens[i]["candidate_outputs"] = lengths[i]
    records = [
        record_rollout(state, answers[i], answering_tokens[i], next_sizes[i], policy="model",
                       dry_run=False, variant=jobs[i].variant, answer_samples=answer_samples,
                       rl_step=rl_step)
        for i, state in enumerate(states)
    ]
    return (records, acquisition_turns, answering_turns) if policy_sampler is not None else records

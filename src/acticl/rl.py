"""On-policy joint ActICL objectives over generated tool and answer tokens."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from src.acticl.reward import group_advantages
from src.acticl.rollout import left_pad_inputs

K = 2
M = 2
CLIP_WIDTH = 0.2
LOSS_NORMALIZER = 8192


def visual_input_token_ids(config):
    fields = ("vision_start_token_id", "vision_end_token_id", "vision_token_id",
              "image_token_id", "video_token_id")
    values = (getattr(config, field, None) for field in fields)
    return tuple(sorted({value for value in values if value is not None}))


@dataclass
class PolicyTurn:
    prompt: dict
    tokens: torch.Tensor
    old_logp: torch.Tensor
    text: str


@dataclass
class PolicyGroup:
    records: list[dict]
    acquisition: list[list[PolicyTurn]]
    answering: list[list[PolicyTurn]]
    acquisition_advantages: list[float]
    answering_advantages: list[list[float]]

    @classmethod
    def from_rollout(cls, records, acquisition, answering):
        if not (len(records) == len(acquisition) == len(answering) == K):
            raise ValueError("Expected one complete K=2 rollout group")
        if len({(r["query_id"], r["requested"]) for r in records}) != 1:
            raise ValueError("A group must share a query and request")
        scores = []
        for record, actions, answers in zip(records, acquisition, answering, strict=True):
            candidates = record["answer_candidates"]
            if len(answers) != len(candidates) or len(answers) != (M if record["committed"] else 0):
                raise ValueError("A committed trajectory needs M=2 answers")
            if [len(turn.tokens) for turn in actions] != [s["output_tokens"] for s in record["steps"]]:
                raise ValueError("Acquisition targets must match the sampled tokens")
            if answers and [len(turn.tokens) for turn in answers] != record["answering_tokens"]["candidate_outputs"]:
                raise ValueError("Answer targets must match the sampled tokens")
            scores.append([item["score"] for item in candidates])
        acq, ans = group_advantages([record["reward"] for record in records], scores)
        return cls(records, acquisition, answering, acq, ans)

    def weighted_turns(self, minibatch_groups: int, *, acquisition=True, answering=True):
        normalizer = minibatch_groups * LOSS_NORMALIZER
        if acquisition:
            for turns, advantage in zip(self.acquisition, self.acquisition_advantages, strict=True):
                for turn in turns:
                    if advantage:
                        yield turn, advantage / (normalizer * K)
        if answering:
            for turns, advantages in zip(self.answering, self.answering_advantages, strict=True):
                for turn, advantage in zip(turns, advantages, strict=True):
                    if advantage:
                        yield turn, advantage / (normalizer * K * M)


def make_sampler(model, processor, visual_tokens):
    """Return the exact tokens and behavior log-probabilities from sampling."""
    from transformers import GenerationConfig

    originals = model.generation_config
    pad = processor.tokenizer.pad_token_id
    eos = originals.eos_token_id
    stop = {eos} if isinstance(eos, int) else set(eos or [])

    def sample(inputs, limit, *, temperature):
        if temperature <= 0:
            raise ValueError("RL rollouts require sampling")
        try:
            padded = left_pad_inputs(inputs, pad)
            width = padded["input_ids"].shape[1]
            config = GenerationConfig(
                bos_token_id=originals.bos_token_id, eos_token_id=eos, pad_token_id=pad,
                do_sample=True, temperature=temperature, top_k=0, top_p=1.0,
                max_new_tokens=limit, use_cache=True, return_dict_in_generate=True, output_scores=True,
                suppress_tokens=list(visual_tokens),
            )
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                output = model.generate(
                    **{key: value.to(model.device) for key, value in padded.items()},
                    generation_config=config,
                )
                tokens = output.sequences[:, width:]
                logps = torch.stack([
                    scores.gather(1, tokens[:, i:i + 1]).squeeze(1).float()
                    - torch.logsumexp(scores.float(), dim=-1)
                    for i, scores in enumerate(output.scores)
                ], dim=1)
                tokens, logps = tokens.cpu(), logps.cpu()
        except torch.OutOfMemoryError:
            if len(inputs) == 1:
                raise
        else:
            lengths = [next((i + 1 for i, token in enumerate(row) if token in stop), len(row))
                       for row in tokens.tolist()]
            texts = processor.batch_decode(
                [row[:n] for row, n in zip(tokens, lengths, strict=True)], skip_special_tokens=True
            )
            return [
                PolicyTurn(prompt, token_row[:n], logp_row[:n], text.strip())
                for prompt, token_row, logp_row, n, text in zip(inputs, tokens, logps, lengths, texts, strict=True)
            ]
        torch.cuda.empty_cache()
        middle = len(inputs) // 2
        return (sample(inputs[:middle], limit, temperature=temperature)
                + sample(inputs[middle:], limit, temperature=temperature))

    return sample


def _append_sample(turn: PolicyTurn):
    """Teacher-force the observed token IDs while masking the entire prompt."""
    inputs = dict(turn.prompt)
    prompt = inputs["input_ids"]
    targets = turn.tokens.to(dtype=prompt.dtype).unsqueeze(0)
    inputs["input_ids"] = torch.cat([prompt, targets], dim=1)
    for key, fill in (("attention_mask", 1), ("mm_token_type_ids", 0)):
        if key in inputs:
            prefix = inputs[key]
            inputs[key] = torch.cat([prefix, prefix.new_full(targets.shape, fill)], dim=1)
    labels = torch.cat([torch.full_like(prompt, -100), targets], dim=1)
    return inputs, labels


def token_log_probabilities(model, turns, device, pad_token_id, temperature, visual_tokens):
    inputs, labels = zip(*[_append_sample(turn) for turn in turns], strict=True)
    padded = left_pad_inputs(inputs, pad_token_id)
    width = padded["input_ids"].shape[1]
    shifted = torch.cat([F.pad(label, (width - label.shape[1], 0), value=-100) for label in labels])[:, 1:]
    positions = shifted.ne(-100).any(dim=0).nonzero(as_tuple=True)[0]
    targets = shifted[:, positions].to(device)
    mask = targets.ne(-100)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(
            **{key: value.to(device) for key, value in padded.items()},
            logits_to_keep=positions.to(device), use_cache=False,
        )
        logits = output.logits[mask].float() / temperature
        # Use the same text-only support as generate's suppression processor.
        logits[:, list(visual_tokens)] = -torch.inf
        return logits.gather(1, targets[mask].unsqueeze(1)).squeeze(1) - torch.logsumexp(logits, dim=-1)


def clipped_token_loss(new_logp, old_logp, advantages):
    ratio = (new_logp - old_logp).exp()
    clipped = ratio.clamp(1.0 - CLIP_WIDTH, 1.0 + CLIP_WIDTH)
    return -torch.minimum(ratio * advantages, clipped * advantages).sum()


def backward_turns(model, weighted, device, pad_token_id, temperature, turn_batch_size, visual_tokens):
    total_loss, total_delta, n_tokens = 0.0, 0.0, 0
    for start in range(0, len(weighted), turn_batch_size):
        turns, advantages = zip(*weighted[start:start + turn_batch_size], strict=True)
        current = token_log_probabilities(model, turns, device, pad_token_id, temperature, visual_tokens)
        behavior = torch.cat([turn.old_logp for turn in turns]).to(device)
        coefficients = current.new_tensor(advantages).repeat_interleave(
            torch.tensor([len(turn.tokens) for turn in turns], device=device)
        )
        loss = clipped_token_loss(current, behavior, coefficients)
        loss.backward()
        total_loss += loss.detach().item()
        total_delta += (current.detach() - behavior).abs().sum().item()
        n_tokens += current.numel()
    return total_loss, total_delta, n_tokens

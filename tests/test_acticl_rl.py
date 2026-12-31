import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.acticl.rl import (
    LOSS_NORMALIZER, PolicyGroup, PolicyTurn, _append_sample, clipped_token_loss,
    make_sampler, token_log_probabilities, visual_input_token_ids,
)


class ActICLRLTests(unittest.TestCase):
    def test_clipping_keeps_gradients_only_on_the_correct_side(self):
        logp = torch.tensor([1.3, 0.7, 1.3, 0.7, 1.0]).log().requires_grad_()
        advantages = torch.tensor([1.0, -1.0, -1.0, 1.0, 1.0])
        loss = clipped_token_loss(logp, torch.zeros_like(logp), advantages)
        self.assertAlmostEqual(loss.item(), -1.2 - 0.7 + 1.3 + 0.8 - 1.0, places=6)
        loss.backward()
        torch.testing.assert_close(logp.grad, torch.tensor([0.0, 0.0, 1.3, -0.7, -1.0]))

    def test_failed_trace_contributes_only_to_acquisition(self):
        def record(committed, reward, scores):
            return {
                "query_id": "test", "requested": 4, "committed": committed, "reward": reward,
                "steps": [{"output_tokens": 1}], "answer_candidates": [{"score": s} for s in scores],
                "answering_tokens": {"candidate_outputs": [1, 1]} if committed else None,
            }

        turn = PolicyTurn({}, torch.tensor([7]), torch.tensor([-0.1]), "")
        group = PolicyGroup.from_rollout(
            [record(True, 1.0, [1.0, 1.0]), record(False, -1.0, [])],
            [[turn], [turn]], [[turn, turn], []],
        )
        self.assertEqual(group.acquisition_advantages, [2.0, -2.0])
        self.assertEqual(group.answering_advantages[1], [])
        actual = [w * LOSS_NORMALIZER for _, w in group.weighted_turns(3)]
        for value, expected in zip(actual, [1 / 3, -1 / 3, 0.05 / 12, 0.05 / 12], strict=True):
            self.assertAlmostEqual(value, expected)
        self.assertEqual(
            [w * LOSS_NORMALIZER for _, w in group.weighted_turns(3, acquisition=False)], actual[2:],
        )
        self.assertEqual(
            [w * LOSS_NORMALIZER for _, w in group.weighted_turns(3, answering=False)], actual[:2],
        )

    def test_teacher_forcing_masks_prompt_and_preserves_sampled_tokens(self):
        prompt = {
            "input_ids": torch.tensor([[4, 5]]), "attention_mask": torch.tensor([[1, 1]]),
            "mm_token_type_ids": torch.tensor([[1, 0]]), "pixel_values": torch.ones((1, 2)),
        }
        turn = PolicyTurn(prompt, torch.tensor([7, 8]), torch.tensor([-1.0, -2.0]), "")
        batch, labels = _append_sample(turn)
        self.assertEqual(batch["input_ids"].tolist(), [[4, 5, 7, 8]])
        self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 1, 1]])
        self.assertEqual(batch["mm_token_type_ids"].tolist(), [[1, 0, 0, 0]])
        self.assertIs(batch["pixel_values"], prompt["pixel_values"])
        self.assertEqual(labels.tolist(), [[-100, -100, 7, 8]])

    def test_visual_placeholders_have_zero_probability_in_both_policy_paths(self):
        model_config = SimpleNamespace(image_token_id=4, video_token_id=5)
        visual_tokens = visual_input_token_ids(model_config)
        self.assertEqual(visual_tokens, (4, 5))
        logits = torch.tensor([0.0, 0.1, 0.2, 0.3, 9.0, 8.0], requires_grad=True)

        class Model:
            device = torch.device("cpu")
            generation_config = SimpleNamespace(eos_token_id=2, bos_token_id=1)

            def generate(self, input_ids, generation_config):
                from transformers import SuppressTokensLogitsProcessor

                mask = SuppressTokensLogitsProcessor(generation_config.suppress_tokens, device="cpu")
                scores = mask(input_ids, logits.detach().unsqueeze(0))
                sampled = scores.argmax(dim=-1, keepdim=True)
                return SimpleNamespace(sequences=torch.cat((input_ids, sampled), dim=1), scores=[scores])

            def __call__(self, input_ids, logits_to_keep, use_cache):
                return SimpleNamespace(logits=logits.view(1, 1, -1))

        model = Model()
        processor = SimpleNamespace(
            tokenizer=SimpleNamespace(pad_token_id=0), batch_decode=lambda rows, **kwargs: ["text"],
        )
        with patch("torch.autocast", return_value=nullcontext()):
            turn, = make_sampler(model, processor, visual_tokens)(
                [{"input_ids": torch.tensor([[1, 4]])}], 1, temperature=1.0,
            )
            scoring_logp = token_log_probabilities(model, [turn], model.device, 0, 1.0, visual_tokens)
        self.assertEqual(turn.tokens.tolist(), [3])
        torch.testing.assert_close(scoring_logp, turn.old_logp)
        scoring_logp.sum().backward()
        torch.testing.assert_close(logits.grad[4:], torch.zeros(2))

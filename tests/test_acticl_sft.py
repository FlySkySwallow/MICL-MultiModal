import unittest

import torch

from src.acticl.sft import accepted_answer, add_supervision


class Tokenizer:
    eos_token_id = 5

    def encode(self, text, add_special_tokens=False):
        return [3, 4] if text else []


class SftTests(unittest.TestCase):
    def test_only_response_tokens_are_supervised(self):
        pixels = torch.rand(3, 10)
        batch = {
            "input_ids": torch.tensor([[8, 9, 10]]),
            "attention_mask": torch.ones((1, 3), dtype=torch.int64),
            "mm_token_type_ids": torch.tensor([[0, 1, 0]]),
            "pixel_values": pixels,
        }
        inputs, labels = add_supervision(batch, "response", Tokenizer(), 6)
        self.assertTrue(torch.equal(inputs["input_ids"], torch.tensor([[8, 9, 10, 3, 4, 5]])))
        self.assertTrue(torch.equal(labels, torch.tensor([[-100, -100, -100, 3, 4, 5]])))
        self.assertTrue(torch.equal(inputs["mm_token_type_ids"], torch.tensor([[0, 1, 0, 0, 0, 0]])))
        self.assertIs(inputs["pixel_values"], pixels)
        self.assertEqual(batch["input_ids"].shape[1], 3)
        with self.assertRaisesRegex(ValueError, "does not fit"):
            add_supervision(batch, "response", Tokenizer(), 5)

    def test_acceptance_requires_a_correct_answer_and_nonempty_context(self):
        right = {"score": 1.0, "correct": True, "pred_raw": "pink", "extracted": "pink"}
        wrong = {"score": 0.0, "correct": False, "pred_raw": "red", "extracted": "red"}
        record = {
            "dry_run": False, "committed": True, "context_demo_ids": ["example"],
            "steps": [{"ok": True}], "tokens_ctx": 16, "tokens_acq": 500,
            "budgets": {}, "requested": 1, "answer": wrong, "answer_candidates": [wrong, right],
        }
        query = {"dataset": "vqav2"}
        self.assertIs(accepted_answer(record, query, None), right)
        self.assertIsNone(accepted_answer({**record, "requested": 2}, query, None))
        self.assertIsNone(accepted_answer({**record, "context_demo_ids": []}, query, None))
        self.assertIsNone(accepted_answer({**record, "steps": [{"ok": False}]}, query, None))
        self.assertIsNone(accepted_answer({**record, "dry_run": True}, query, None))


if __name__ == "__main__":
    unittest.main()

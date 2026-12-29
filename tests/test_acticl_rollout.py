import unittest

import numpy as np

from src.acticl.actions import Acquisition, Action, Budgets, SearchGoal, parse_action
from src.acticl.reward import group_advantages, reward_components
from src.acticl.rollout import answering_messages, rollout
from src.acticl.similarity import fuse_rankings


QUERY = {
    "id": "q", "dataset": "vqav2", "image_key": "query.png", "image_abs": "/query.png",
    "question": "What color?", "answer": "blue", "answers": ["blue"],
}
BANK = [
    {"id": f"d{i}", "dataset": "vqav2", "image_key": f"image{i}.png", "image_abs": f"/image{i}.png",
     "question": f"Example question {i}", "answer": f"example-answer-{i}"}
    for i in range(1, 4)
]
GOAL = Action("search", {
    "m": "joint", "alpha": [{"source": "query", "image": 1}], "v": "",
    "ell": "color questions",
})


def fixture_search(goal, seen):
    return [row["id"] for row in BANK if row["id"] not in seen]


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.state = Acquisition(QUERY, BANK, 1, Budgets(), fixture_search, lambda rows: 10 * len(rows))

    def act(self, action):
        self.state.step(action.to_json(), 100, 20)

    def read(self, index):
        self.act(Action("read", {"index": index}))

    def curate(self, add, remove):
        self.act(Action("curate", {"add": add, "remove": remove}))

    def test_rejected_calls_charge_budget_and_preserve_state(self):
        self.act(GOAL)
        self.curate([1], [])
        self.read(1)
        self.read(1)
        self.act(Action("solve", {}))
        self.assertEqual([step["ok"] for step in self.state.history], [True, False, True, False, False])
        self.assertEqual(self.state.tokens_acq, 600)
        self.assertEqual(list(self.state.acquired), [1])
        self.assertEqual(self.state.retained, set())
        self.assertIsNone(self.state.finish_reason)

    def test_atomic_replacement_and_read_order(self):
        self.act(GOAL)
        self.read(2)
        self.read(1)
        self.curate([1], [])
        self.curate([2], [])
        self.assertEqual(self.state.retained, {1})
        self.curate([2], [1])
        self.assertEqual(list(self.state.acquired), [2, 1])
        self.assertEqual([row["id"] for row in self.state.context()], ["d2"])
        self.act(Action("solve", {}))
        self.assertTrue(self.state.committed)

    def test_context_overflow_does_not_remove_previous_example(self):
        self.state = Acquisition(
            QUERY, BANK, 1, Budgets(context=100), fixture_search,
            lambda rows: 101 if rows and rows[0]["id"] == "d2" else 20,
        )
        self.act(GOAL)
        self.read(1)
        self.read(2)
        self.curate([1], [])
        self.curate([2], [1])
        self.assertFalse(self.state.history[-1]["ok"])
        self.assertEqual(self.state.retained, {1})
        self.assertEqual(self.state.tokens_ctx, 20)

    def test_keep_first_read_order_when_curating_several(self):
        self.state = Acquisition(QUERY, BANK, None, Budgets(), fixture_search, lambda rows: 10 * len(rows))
        self.act(GOAL)
        self.read(2)
        self.read(1)
        self.curate([1, 2], [])
        self.assertEqual([row["id"] for row in self.state.context()], ["d2", "d1"])

    def test_budget_commit_and_reward(self):
        self.assertFalse(self.state.admit(8000))
        self.state.finish_budget()
        self.assertEqual(self.state.finish_reason, "budget_failure")
        self.assertEqual(reward_components(self.state, [])["reward"], -1)
        state = Acquisition(QUERY, BANK, None, Budgets(calls=1), fixture_search, lambda rows: 0)
        state.step(GOAL.to_json(), 100, 20)
        self.assertFalse(state.admit(10))
        state.finish_budget()
        self.assertEqual(state.finish_reason, "budget_commit")
        self.assertAlmostEqual(reward_components(state, [1.0])["reward"], 1 - 0.02 * 120 / 8192)
        self.assertEqual(reward_components(state, [1.0], rl_step=100)["reward"], 1)
        self.assertEqual(reward_components(state, [1.0], rl_step=150)["cost_scale"], 0.5)

    def test_parser_rejects_duplicate_keys_and_noninteger_index(self):
        with self.assertRaises(ValueError):
            parse_action('{"name":"read","arguments":{"index":1,"index":2}}')
        parsed = parse_action('<tool_call>{"name":"solve","arguments":{}}</tool_call>')
        self.assertEqual(parsed, Action("solve", {}))
        self.act(GOAL)
        self.read(True)
        self.assertFalse(self.state.history[-1]["ok"])

    def test_search_ranks_stably_and_excludes_seen(self):
        ranked = fuse_rankings(BANK, [np.array([0.5, 0.5, 0.4])], {"d1"})
        self.assertEqual(ranked, ["d2", "d3"])

    def test_group_advantage_preserves_failed_rows(self):
        acq, ans = group_advantages([0.9, -1, 0.2], [[1.0, 1.0], [], [0.0, 0.0]])
        self.assertAlmostEqual(sum(acq), 0.0)
        self.assertAlmostEqual(ans[0][0], 0.05)
        self.assertEqual(ans[1], [])
        self.assertAlmostEqual(ans[2][0], -0.05)


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text)

    def decode(self, tokens, skip_special_tokens=False):
        return "".join(tokens)


class ReplayBackend:
    processor = type("Processor", (), {"tokenizer": FakeTokenizer()})()

    def __init__(self):
        self.outputs = iter([GOAL.to_json(), Action("read", {"index": 1}).to_json(),
                             Action("curate", {"add": [1], "remove": []}).to_json(),
                             Action("solve", {}).to_json(), "blue"])
        self.calls = []

    def prepare(self, messages):
        text = "\n".join(block["text"] for block in messages[0]["content"] if block["type"] == "text")
        return messages, len(text) // 5

    def generate(self, batch, limit):
        self.calls.append(batch)
        value = next(self.outputs)
        return value, len(value)


class RolloutTests(unittest.TestCase):
    def test_preview_hides_answer_and_final_call_has_only_retained_context(self):
        backend = ReplayBackend()
        record = rollout(
            QUERY, BANK, 1, Budgets(), backend, fixture_search, None, policy="model", dry_run=False,
        )
        self.assertEqual(record["finish_reason"], "solve")
        self.assertEqual(record["context_demo_ids"], ["d1"])
        self.assertEqual(record["answer"]["score"], 1.0)
        self.assertNotIn(BANK[0]["answer"], str(backend.calls[1]))
        self.assertIn(BANK[0]["answer"], str(backend.calls[2]))
        self.assertEqual(backend.calls[-1], answering_messages(QUERY, [BANK[0]]))
        self.assertNotIn(QUERY["answer"], str(backend.calls[-1]))
        self.assertEqual(record["tokens_acq"], sum(
            step["input_tokens"] + step["output_tokens"] for step in record["steps"]
        ))


if __name__ == "__main__":
    unittest.main()

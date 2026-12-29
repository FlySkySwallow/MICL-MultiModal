"""ActICL acquisition state and validated tool transitions."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from src.acticl.bank import Row


@dataclass(frozen=True)
class Budgets:
    calls: int = 8
    acquisition: int = 8192
    context: int = 4096
    window: int = 8192
    action_tokens: int = 256
    answer_tokens: int = 48

    def __post_init__(self) -> None:
        if min(self.calls, self.acquisition, self.context, self.action_tokens, self.answer_tokens) < 1:
            raise ValueError("Budgets and generation allowances must be positive")
        if self.window <= self.context + self.answer_tokens:
            raise ValueError("Window must leave room for the query and answering instructions")


@dataclass(frozen=True)
class SearchGoal:
    references: tuple[str, ...]
    visual: str
    textual: str


@dataclass(frozen=True)
class Action:
    name: str
    arguments: dict[str, Any]

    def to_json(self) -> str:
        return json.dumps({"name": self.name, "arguments": self.arguments}, ensure_ascii=False)


def parse_action(output: str) -> Action:
    text = output.strip()
    if text.startswith("<tool_call>") and text.endswith("</tool_call>"):
        text = text[len("<tool_call>"):-len("</tool_call>")].strip()

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"Duplicate key: {key}")
            obj[key] = value
        return obj

    try:
        value = json.loads(text, object_pairs_hook=unique_object)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Emit a single valid JSON tool call") from exc
    if not isinstance(value, dict) or value.keys() != {"name", "arguments"}:
        raise ValueError("Tool call must contain name and arguments")
    if value["name"] not in ("search", "read", "curate", "solve") or not isinstance(value["arguments"], dict):
        raise ValueError("Unknown action or invalid arguments object")
    return Action(value["name"], value["arguments"])


def _indices(value: Any) -> list[int]:
    if not isinstance(value, list) or any(type(i) is not int or i < 1 for i in value):
        raise ValueError("Expected a list of positive integer indices")
    if len(value) != len(set(value)):
        raise ValueError("Repeated indices are invalid")
    return value


class Acquisition:
    def __init__(
        self, query: Row, bank: Sequence[Row], requested: int | None, budgets: Budgets,
        search: Callable[[SearchGoal, set[str]], list[str]],
        context_tokens: Callable[[list[Row]], int],
    ) -> None:
        if requested is not None and (type(requested) is not int or not 0 <= requested <= len(bank)):
            raise ValueError("Requested demonstration count is outside the bank size")
        self.query = query
        self.bank = {row["id"]: row for row in bank}
        self.requested = requested
        self.budgets = budgets
        self.search = search
        self.context_tokens = context_tokens
        self.seen: dict[int, str] = {}
        self.acquired: dict[int, Row] = {}
        self.retained: set[int] = set()
        self.history: list[dict[str, Any]] = []
        self.tokens_acq = 0
        self.tokens_ctx = 0
        self.finish_reason: str | None = None
        self.committed = False

    def context(self) -> list[Row]:
        return [row for index, row in self.acquired.items() if index in self.retained]

    def unread(self) -> list[tuple[int, Row]]:
        return [(idx, self.bank[row_id]) for idx, row_id in self.seen.items() if idx not in self.acquired]

    def admissible(self) -> bool:
        return self.tokens_ctx <= self.budgets.context and (
            self.requested is None or len(self.retained) == self.requested
        )

    def admit(self, input_tokens: int) -> bool:
        return (
            input_tokens >= 0 and self.finish_reason is None and len(self.history) < self.budgets.calls
            and input_tokens + self.budgets.action_tokens <= self.budgets.window
            and self.tokens_acq + input_tokens + self.budgets.action_tokens <= self.budgets.acquisition
        )

    def finish_budget(self) -> None:
        if self.finish_reason is None:
            self.committed = self.admissible()
            self.finish_reason = "budget_commit" if self.committed else "budget_failure"

    def step(self, output: str, input_tokens: int, output_tokens: int) -> None:
        if not self.admit(input_tokens):
            raise ValueError("Acquisition call exceeds resources or is already finished")
        if not 0 <= output_tokens <= self.budgets.action_tokens:
            raise ValueError("Policy returned an invalid generated token count")
        self.tokens_acq += input_tokens + output_tokens
        event: dict[str, Any] = {"input_tokens": input_tokens, "output_tokens": output_tokens}
        try:
            action = parse_action(output)
            event["call"] = {"name": action.name, "arguments": action.arguments}
            event["result"] = self._execute(action)
            event["ok"] = True
        except ValueError as exc:
            event.update(ok=False, error=str(exc))
        self.history.append(event)

    def _execute(self, action: Action) -> dict[str, Any]:
        args = action.arguments
        if action.name == "search" and args.keys() == {"m", "alpha", "v", "ell"}:
            goal = self._search_goal(args)
            previous = set(self.seen.values())
            found = self.search(goal, previous)
            if len(found) > 6 or len(set(found)) != len(found) or set(found) & previous or set(found) - self.bank.keys():
                raise RuntimeError("Retriever returned invalid candidates")
            indices = list(range(len(self.seen) + 1, len(self.seen) + len(found) + 1))
            self.seen.update(zip(indices, found))
            return {"previews": indices}
        if action.name == "read" and args.keys() == {"index"}:
            i = args["index"]
            if type(i) is not int or i not in self.seen or i in self.acquired:
                raise ValueError("Read requires an unread candidate index")
            self.acquired[i] = self.bank[self.seen[i]]
            return {"acquired": i}
        if action.name == "curate" and args.keys() == {"add", "remove"}:
            add = set(_indices(args["add"]))
            remove = set(_indices(args["remove"]))
            if add & self.retained or add - self.acquired.keys() or remove - self.retained:
                raise ValueError("Add acquired unretained indices and remove retained indices")
            proposed = (self.retained - remove) | add
            if self.requested is not None and len(proposed) > self.requested:
                raise ValueError("Retained context exceeds the requested count")
            tokens = self.context_tokens([row for i, row in self.acquired.items() if i in proposed])
            if tokens > self.budgets.context:
                raise ValueError("Retained context exceeds its token budget")
            self.retained = proposed
            self.tokens_ctx = tokens
            return {"retained": [i for i in self.acquired if i in proposed]}
        if action.name == "solve" and not args:
            if not self.admissible():
                raise ValueError("Solve requires the exact requested count and a context within budget")
            self.committed = True
            self.finish_reason = "solve"
            return {"committed": True}
        raise ValueError("Unexpected arguments for this action")

    def _search_goal(self, args: dict[str, Any]) -> SearchGoal:
        mode, refs, visual, textual = (args[key] for key in ("m", "alpha", "v", "ell"))
        if mode not in ("visual", "textual", "joint"):
            raise ValueError("Invalid search mode")
        if not isinstance(refs, list) or not isinstance(visual, str) or not isinstance(textual, str):
            raise ValueError("Invalid search argument types")
        references = []
        # The backend ignores channels outside the selected mode, per Eq. 4.
        for ref in refs if mode != "textual" else ():
            if not isinstance(ref, dict) or type(ref.get("image")) is not int or ref["image"] != 1:
                raise ValueError("Image references must name image position 1")
            if ref.keys() == {"source", "image"} and ref["source"] == "query":
                row = self.query
            elif ref.keys() == {"source", "index", "image"} and ref["source"] == "acquired":
                i = ref["index"]
                if type(i) is not int or i not in self.acquired:
                    raise ValueError("Image reference must name an acquired index")
                row = self.acquired[i]
            else:
                raise ValueError("Image references may refer to the query or acquired examples")
            references.append(row["image_key"])
        goal = SearchGoal(
            tuple(references), visual.strip() if mode != "textual" else "",
            textual.strip() if mode != "visual" else "",
        )
        if not (goal.references or goal.visual or goal.textual):
            raise ValueError("Enable at least one search channel")
        return goal

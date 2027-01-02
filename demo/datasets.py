"""Held-out questions, CPU-only replay, and live dataset inference for the demo."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from urllib.parse import urlencode

from src.acticl.bank import BANK_FILE, BANK_METADATA, file_hash, read_jsonl, rng_for
from src.acticl.actions import Budgets
from src.cider import build_context_from_rows
from src.metrics import score_sample

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/acticl"
IMAGES = ROOT / "output"
RESULTS = ROOT / "results/acticl"
DATASETS = {
    "scienceqa": ("ScienceQA", "科学选择题", "精确匹配"),
    "vqav2": ("VQAv2", "图像问答", "精确匹配"),
    "cifar100": ("CIFAR-100", "图像分类", "类别词召回"),
    "flickr30k": ("Flickr30k", "图像描述", "CIDEr"),
}
STRATEGIES = {
    "adaptive": "ActICL 自适应",
    "fixed": "ActICL 固定数量",
    "retrieve": "相似度检索",
    "random": "随机选例",
    "none": "零样本",
}


class DatasetError(ValueError):
    """A dataset input error suitable for display."""


@dataclass(frozen=True)
class ExampleConfig:
    strategy: str
    count: int | None

    @property
    def active(self) -> bool:
        return self.strategy in ("adaptive", "fixed")

    @property
    def model(self) -> str:
        return "ActICL · 联合 RL" if self.active else "Qwen2.5-VL-7B"

    @classmethod
    def from_request(cls, payload: dict) -> ExampleConfig:
        strategy = payload.get("strategy")
        count = payload.get("count")
        if not isinstance(strategy, str) or strategy not in STRATEGIES:
            raise DatasetError("请选择有效的选例方式。")
        if strategy == "adaptive":
            return cls(strategy, None)
        if strategy == "none":
            return cls(strategy, 0)
        if type(count) is not int or not 1 <= count <= 4:
            raise DatasetError("示例数量需为 1 至 4 条。")
        return cls(strategy, count)


def index_rows(paths, key):
    """Index saved JSONL by byte offset instead of retaining every record."""
    offsets = {}
    for path in paths:
        if not path.is_file():
            continue
        with path.open("rb") as stream:
            offset = stream.tell()
            while line := stream.readline():
                if line.strip():
                    offsets[key(json.loads(line))] = (path, offset)
                offset = stream.tell()
    return offsets


def read_at(location):
    path, offset = location
    with path.open("rb") as stream:
        stream.seek(offset)
        return json.loads(stream.readline())


class DatasetDemo:
    @cached_property
    def questions(self):
        return {row["id"]: row for row in read_jsonl(DATA / "held_out.jsonl")}

    @cached_property
    def question_ids(self):
        groups = defaultdict(list)
        for query_id, row in self.questions.items():
            groups[row["dataset"]].append(query_id)
        return groups

    @cached_property
    def examples(self):
        return {row["id"]: row for row in read_jsonl(DATA / "demo_pool.jsonl")}

    @cached_property
    def bank_offsets(self):
        return index_rows([DATA / BANK_FILE], lambda row: row["query_id"])

    @cached_property
    def replay_offsets(self):
        return index_rows(
            (RESULTS / "evaluation" / f"joint_rl-{shard}.jsonl" for shard in range(3)),
            lambda row: (row["query_id"], row["requested"]),
        )

    @cached_property
    def cider(self):
        return build_context_from_rows([row for row in self.questions.values() if row["dataset"] == "flickr30k"])

    @cached_property
    def bank_metadata(self):
        return json.loads((DATA / BANK_METADATA).read_text())

    @cached_property
    def provenance(self):
        return file_hash(DATA / "sources.json"), self.bank_metadata["banks_sha256"]

    @cached_property
    def goal_search(self):
        from scripts.build_acticl_data import CLIP_PATH, load_prepared
        from src.acticl.similarity import ClipSimilarity, GoalSearch, clip_fingerprint

        questions, pool, _ = load_prepared(DATA)
        hashes = clip_fingerprint(CLIP_PATH)
        if hashes != self.bank_metadata["clip_model_sha256"]:
            raise RuntimeError("The local CLIP configuration differs from the frozen demo banks")
        encoder = ClipSimilarity(CLIP_PATH, IMAGES, ROOT / "data/acticl_cache", hashes, "cpu", 64)
        return GoalSearch(encoder, questions + pool)

    def sample(self, dataset: str, exclude: str = ""):
        if dataset not in DATASETS:
            raise DatasetError("请选择一个数据集。")
        ids = self.question_ids[dataset]
        if not ids:
            raise DatasetError("这个数据集暂时没有可抽取的留出题。")
        if len(ids) > 1 and exclude:
            ids = [query_id for query_id in ids if query_id != exclude]
        return self.public_item(self.questions[random.choice(ids)])

    def image(self, row_id: str) -> Path | None:
        row = self.questions.get(row_id) or self.examples.get(row_id)
        if row is None:
            return None
        path = (IMAGES / row["image_key"]).resolve()
        if not path.is_relative_to(IMAGES.resolve()) or path.suffix != ".png" or not path.is_file():
            return None
        return path

    @staticmethod
    def public_item(row: dict, *, include_answer: bool = False):
        label, task, metric = DATASETS[row["dataset"]]
        item = {
            "id": row["id"], "dataset": row["dataset"], "dataset_label": label, "task": task, "metric": metric,
            "question": row["question"], "image_url": "/api/dataset-image?" + urlencode({"id": row["id"]}),
        }
        if include_answer:
            item["answer"] = row["answer"]
        return item

    def load_bank(self, query):
        location = self.bank_offsets.get(query["id"])
        if location is None:
            raise RuntimeError(f"No frozen example bank for {query['id']}")
        return read_at(location)

    def static_examples(self, query, config):
        if config.strategy == "none":
            return []
        bank = self.load_bank(query)
        if config.strategy == "retrieve":
            return bank["retrieve_demo_ids"][:config.count]
        return rng_for(2026, query["id"]).sample(bank["demo_ids"], config.count)

    @lru_cache(maxsize=12)
    def baseline_rows(self, dataset, strategy):
        count = 0 if strategy == "none" else 4
        path = RESULTS / "baselines" / strategy / f"{dataset}_{strategy}_k{count}.json"
        if not path.is_file():
            return {}
        data = json.loads(path.read_text())
        source_sha, banks_sha = self.provenance
        if (data["dry_run"] or data["sources_sha256"] != source_sha
                or (count and data["banks_sha256"] != banks_sha)):
            return {}
        return {row["id"]: row for row in data["per_sample"]}

    def replay(self, query, config) -> dict | None:
        if config.active and config.count in (None, 4):
            location = self.replay_offsets.get((query["id"], config.count))
            if location:
                row = read_at(location)
                if (row["sources_sha256"], row["banks_sha256"]) == self.provenance and not row["dry_run"]:
                    return row
        elif not config.active and config.count in (0, 4):
            row = self.baseline_rows(query["dataset"], config.strategy).get(query["id"])
            if row is not None:
                return {
                    "answer": row, "context_demo_ids": row["demo_ids"], "finish_reason": "answered",
                    "tokens_acq": 0, "steps": [],
                }
        return None

    def live(self, query, config, model) -> dict:
        from src.acticl.rollout import rollout
        from src.prompt import build_icl_messages, build_zero_shot_messages

        def with_image(row):
            return {**row, "image_abs": str(IMAGES / row["image_key"])}

        query = with_image(query)
        dataset = query["dataset"]
        scoring = self.cider if dataset == "flickr30k" else None
        budgets = Budgets()
        if config.active:
            bank = [with_image(self.examples[row_id]) for row_id in self.load_bank(query)["demo_ids"]]
            search = self.goal_search.for_bank(bank)
            with model.session(use_adapter=True) as backend:
                return rollout(query, bank, config.count, budgets, backend, search, scoring,
                               policy="model", dry_run=False)

        ids = self.static_examples(query, config)
        demos = [with_image(self.examples[row_id]) for row_id in ids]
        zero_shot = build_zero_shot_messages(query, dataset)
        with model.session() as backend:
            batch, query_tokens = backend.prepare(zero_shot)
            prompt_tokens = query_tokens
            if demos:
                batch, prompt_tokens = backend.prepare(build_icl_messages(query, demos, dataset))
            answer, answer_tokens = backend.generate(batch, budgets.answer_tokens)
        return {
            "answer": score_sample(query, answer, dataset, scoring),
            "context_demo_ids": ids, "finish_reason": "answered", "tokens_acq": 0,
            "tokens_ctx": max(0, prompt_tokens - query_tokens), "steps": [],
            "answering_tokens": {"input": prompt_tokens, "output": answer_tokens},
        }

    def answer(self, payload: object, model=None):
        if not isinstance(payload, dict):
            raise DatasetError("请选择题目后再开始作答。")
        query_id = payload.get("query_id")
        if not isinstance(query_id, str) or query_id not in self.questions:
            raise DatasetError("题目不在留出集中，请重新抽题。")
        query = self.questions[query_id]
        config = ExampleConfig.from_request(payload)
        if model is not None:
            source, record = "live", self.live(query, config, model)
        else:
            source, record = "replay", self.replay(query, config)
            if record is None:
                source = "mock"
                record = {
                    "answer": {"pred_raw": query["answer"]},
                    "context_demo_ids": [] if config.active else self.static_examples(query, config),
                    "finish_reason": "mock",
                }
        return self.report(query, config, record, source)

    def report(self, query, config, record, source):
        answer = record["answer"]
        steps = record.get("steps")
        ids = record["context_demo_ids"]
        answer_tokens = record.get("answering_tokens") or {}
        finish = record["finish_reason"]
        return {
            "source": source,
            "configuration": {
                "strategy": config.strategy, "label": STRATEGIES[config.strategy],
                "count": config.count, "model": config.model,
            },
            "query": self.public_item(query),
            "finish_reason": finish,
            "answer": answer["pred_raw"] if answer else None,
            "references": list(dict.fromkeys(query["answers"])),
            "metric": {"label": DATASETS[query["dataset"]][2],
                       "score": None if source == "mock" else (answer["score"] if answer else 0.0)},
            "resources": {
                "retained": None if source == "mock" and config.active else len(ids),
                "calls": None if steps is None else len(steps),
                "rejected": None if steps is None else sum(not step["ok"] for step in steps),
                "acquisition_tokens": record.get("tokens_acq"),
                "context_tokens": record.get("tokens_ctx"),
                "answer_input_tokens": answer_tokens.get("input"),
                "answer_output_tokens": answer_tokens.get("output"),
            },
            "examples": [self.public_item(self.examples[row_id], include_answer=True) for row_id in ids],
            "steps": steps or [],
        }

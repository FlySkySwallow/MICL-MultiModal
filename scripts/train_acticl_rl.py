#!/usr/bin/env python3
"""Train ActICL's multi-turn joint RL objective from the completed SFT adapter."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_acticl_data import CLIP_PATH, load_prepared  # noqa: E402
from scripts.eval_k_ablation import load_vlm  # noqa: E402
from src.acticl.actions import Budgets  # noqa: E402
from src.acticl.bank import BANK_FILE, BANK_METADATA, file_hash, read_jsonl  # noqa: E402
from src.acticl.rl import K, M, PolicyGroup, backward_turns, make_sampler, visual_input_token_ids  # noqa: E402
from src.acticl.rollout import QwenBackend, RolloutJob, rollout_model_batch  # noqa: E402
from src.acticl.similarity import ClipSimilarity, GoalSearch, clip_fingerprint  # noqa: E402
from src.cider import build_context_from_rows  # noqa: E402

LOG = logging.getLogger("train_acticl_rl")
COUNTERS = (
    "nonempty_commits", "committed", "rejected_calls", "calls", "acquisition_signal_groups",
    "answer_signal_trajectories", "answer_count", "reward_sum", "answer_score_sum",
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sft-adapter", type=Path, default=ROOT / "checkpoints/acticl-sft-full")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume-from", type=Path,
                   help="Seed a new run from a saved RL adapter and optimizer state, allowing a new learning rate")
    p.add_argument("--ablation", choices=("without_acquisition", "without_answering", "joint_control", "rl_only"))
    p.add_argument("--acticl-dir", type=Path, default=ROOT / "data/acticl")
    p.add_argument("--data-root", type=Path, default=ROOT / "output")
    p.add_argument("--cache-dir", type=Path, default=ROOT / "data/acticl_cache")
    p.add_argument("--clip-model", type=Path, default=CLIP_PATH)
    p.add_argument("--max-updates", type=int, default=50)
    p.add_argument("--groups-per-rank", type=int, default=3)
    p.add_argument("--updates-per-rollout", type=int, default=2)
    p.add_argument("--rollout-batch-size", type=int, default=6)
    p.add_argument("--turn-batch-size", type=int, default=2)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    if min(args.max_updates, args.groups_per_rank, args.updates_per_rollout,
           args.rollout_batch_size, args.turn_batch_size, args.save_every) < 1:
        p.error("Training limits must be positive")
    if not 0 < args.temperature <= 2 or not 0 < args.lr < 1:
        p.error("Expected positive sampling temperature and learning rate")
    if args.ablation and args.resume_from:
        p.error("Ablations start fresh and only resume their own saved checkpoints")
    return args


def load_data(args, sources_sha, banks_sha, cursor, limit):
    queries, pool, _ = load_prepared(args.acticl_dir)
    rl = [q for q in queries if q["split"] == "rl"]
    if len(rl) != 8000 or sum(q["n_shots"] == 4 for q in rl) != 4000:
        raise ValueError("Expected 8,000 RL queries with a 50/50 count-request split")
    random.Random(args.seed).shuffle(rl)
    selected = rl[cursor:limit]
    ids = {r["id"] for r in selected}
    bank_file = args.acticl_dir / BANK_FILE
    banks = {r["query_id"]: r["demo_ids"] for r in read_jsonl(bank_file) if r["query_id"] in ids}
    if banks.keys() != ids:
        raise ValueError("One or more RL queries are missing frozen banks")
    demos = {r["id"]: r for r in pool}
    for row in selected + [demos[i] for i in {i for bank in banks.values() for i in bank}]:
        row["image_abs"] = str((args.data_root / row["image_key"]).resolve())
    model_hashes = clip_fingerprint(args.clip_model)
    meta = json.loads((args.acticl_dir / BANK_METADATA).read_text())
    if (sources_sha != meta["sources_sha256"] or banks_sha != meta["banks_sha256"]
            or model_hashes != meta["clip_model_sha256"]):
        raise ValueError("Frozen bank or retrieval configuration changed")
    index = GoalSearch(ClipSimilarity(args.clip_model, args.data_root, args.cache_dir,
                                      model_hashes, "cpu", 64), queries + pool)
    cider = build_context_from_rows([q for q in rl if q["dataset"] == "flickr30k"])
    return selected, banks, demos, index, cider


def collect_groups(groups, banks, demos, index, backend, cider, sampler, step, temperature):
    jobs = []
    for query in groups:
        bank = [demos[demo_id] for demo_id in banks[query["id"]]]
        search = index.for_bank(bank)
        jobs.extend(RolloutJob(query, bank, query["n_shots"], search, i) for i in range(K))
    if not jobs:
        return []
    records, actions, answers = rollout_model_batch(
        jobs, Budgets(), backend, cider, answer_samples=M, temperature=temperature,
        policy_sampler=sampler, rl_step=step,
    )
    return [
        PolicyGroup.from_rollout(records[i:i + K], actions[i:i + K], answers[i:i + K])
        for i in range(0, len(jobs), K)
    ]


def rollout_counters(groups):
    rows = [record for group in groups for record in group.records]
    steps = [step for row in rows for step in row["steps"]]
    answers = [answer["score"] for row in rows for answer in row["answer_candidates"]]
    return [
        sum(bool(row["context_demo_ids"]) for row in rows),
        sum(row["committed"] for row in rows),
        sum(not step["ok"] for step in steps),
        len(steps),
        sum(any(abs(a) > 1e-8 for a in g.acquisition_advantages) for g in groups),
        sum(any(abs(a) > 1e-8 for a in aa) for g in groups for aa in g.answering_advantages),
        len(answers),
        math.fsum(r["reward"] for r in rows),
        math.fsum(answers),
    ]


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    import torch
    import torch.distributed as dist
    from bitsandbytes.optim import PagedAdamW8bit
    from filelock import FileLock
    from peft import PeftModel, prepare_model_for_kbit_training

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if not torch.cuda.is_available() or local_rank >= torch.cuda.device_count():
        raise RuntimeError("Each RL worker requires a CUDA device")
    if world == 1 and torch.cuda.device_count() != 1:
        raise RuntimeError("Select one device or launch with torchrun")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)

    args.output.mkdir(parents=True, exist_ok=True)
    # One launch per output, with the lock held across all checkpoints.
    run_lock = FileLock(str(args.output / "run.lock"))
    if rank == 0:
        run_lock.acquire(timeout=0)
    if world > 1:
        dist.barrier()

    try:
        run(args, torch, dist, rank, world, device, PagedAdamW8bit, PeftModel, prepare_model_for_kbit_training)
    finally:
        if rank == 0:
            run_lock.release()
        if world > 1:
            dist.destroy_process_group()


def run(args, torch, dist, rank, world, device, optimizer_class, peft_model, prepare_kbit):
    sft = json.loads((args.sft_adapter / "training.json").read_text())
    sources_sha = file_hash(args.acticl_dir / "sources.json")
    banks_sha = file_hash(args.acticl_dir / BANK_FILE)
    if (sft["sources_sha256"] != sources_sha or sft["banks_sha256"] != banks_sha
            or sft["training_pairs"] != 4000 or len(sft["updates"]) != 534
            or not all(math.isfinite(item["loss"]) for item in sft["updates"])):
        raise ValueError("RL requires the verified formal SFT adapter and matching frozen data")
    checkpoint = sft["checkpoint"]
    groups_per_update = world * args.groups_per_rank
    config = {
        "sft_sha256": file_hash(args.sft_adapter / "adapter_model.safetensors"),
        "sources_sha256": sources_sha, "banks_sha256": banks_sha,
        "seed": args.seed, "lr": args.lr, "temperature": args.temperature,
        "world_size": world, "groups_per_update": groups_per_update,
        "updates_per_rollout": args.updates_per_rollout, "turn_batch_size": args.turn_batch_size,
        "rollout_batch_size": args.rollout_batch_size, "k": K, "m": M,
        "suppress_visual_input_tokens": True,
    }
    if args.ablation:
        config["ablation"] = args.ablation
    if args.ablation == "rl_only":
        del config["sft_sha256"]
        config["lora_config_sha256"] = file_hash(args.sft_adapter / "adapter_config.json")
    progress = args.output / "progress"
    snapshots = sorted(progress.glob("step-*/state.pt"))
    seeding = not snapshots and args.resume_from is not None
    start = snapshots[-1] if snapshots else (args.resume_from / "state.pt" if seeding else None)
    saved = torch.load(start, map_location="cpu", weights_only=True) if start else None
    recovery = None
    if saved is not None:
        previous = saved["config"]
        recovery = saved.get("recovery")
        comparable = previous
        if seeding:
            comparable = {**previous, "lr": args.lr, "suppress_visual_input_tokens": True}
            recovery = {
                "checkpoint": str(start.parent.resolve()),
                "updates": len(saved["updates"]),
                "previous_lr": previous["lr"],
            }
        if comparable != config:
            raise ValueError(f"Resume settings or frozen data changed: {start}")
    updates = [] if saved is None else saved["updates"]
    cursor = 0 if saved is None else saved["queries_consumed"]
    past_peaks = [0.0] * world if saved is None else saved["peaks"]
    limit = min(8000, args.max_updates * groups_per_update)
    if len(updates) >= args.max_updates or cursor >= limit:
        if rank == 0:
            LOG.info("Requested work was already saved at update %d", len(updates))
        return
    queries, banks, demos, index, cider = load_data(args, sources_sha, banks_sha, cursor, limit)
    last_checkpoint = len(updates)
    torch.manual_seed(args.seed + rank)
    base, processor = load_vlm(checkpoint, device_map={"": device.index})
    base = prepare_kbit(base, use_gradient_checkpointing=True,
                        gradient_checkpointing_kwargs={"use_reentrant": False})
    fresh_base = start is None and args.ablation == "rl_only"
    if fresh_base:
        from peft import LoraConfig, get_peft_model

        lora = LoraConfig.from_pretrained(args.sft_adapter)
        lora.inference_mode = False
        model = get_peft_model(base, lora)
    else:
        model = peft_model.from_pretrained(base, start.parent if start else args.sft_adapter, is_trainable=True)
    # Teacher-forced training and sampled behavior need the same policy.
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if (sum(p.numel() for _, p in parameters) != sft["trainable_parameters"]
            or any(".language_model.layers." not in name or ".lora_" not in name for name, _ in parameters)):
        raise RuntimeError("Trainable parameters must match the SFT language-side LoRA")
    trainable = [p for _, p in parameters]
    if fresh_base and world > 1:
        with torch.no_grad():
            for parameter in trainable:
                dist.broadcast(parameter, src=0)
    optimizer = optimizer_class(trainable, lr=args.lr, weight_decay=0.0)
    if saved is not None:
        optimizer.load_state_dict(saved["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = args.lr
        torch.set_rng_state(saved["rank_rng"][rank][0])
        torch.cuda.set_rng_state(saved["rank_rng"][rank][1], device)
        del saved
    elif args.ablation:
        torch.manual_seed(args.seed + rank)
    backend = QwenBackend(processor, model)
    visual_tokens = visual_input_token_ids(model.config)
    if not visual_tokens:
        raise RuntimeError("Expected the visual input tokens in the model configuration")
    raw_sampler = make_sampler(model, processor, visual_tokens)
    pad_token_id = processor.tokenizer.pad_token_id

    def sampler(inputs, token_limit, *, temperature):
        sampled = []
        for offset in range(0, len(inputs), args.rollout_batch_size):
            sampled.extend(raw_sampler(inputs[offset:offset + args.rollout_batch_size], token_limit,
                                       temperature=temperature))
        return sampled

    def reduce(values):
        tensor = torch.tensor(values, dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(tensor)
        return tensor.tolist()

    def snapshot():
        nonlocal last_checkpoint
        peak = max(past_peaks[rank], torch.cuda.max_memory_allocated(device) / 2**30)
        local = (torch.get_rng_state(), torch.cuda.get_rng_state(device), peak)
        ranking = [local]
        if world > 1:
            ranking = [None] * world
            dist.all_gather_object(ranking, local)
        if rank == 0:
            progress.mkdir(parents=True, exist_ok=True)
            name = f"step-{len(updates):06d}"
            with tempfile.TemporaryDirectory(dir=progress) as directory:
                staged = Path(directory) / name
                model.save_pretrained(staged, safe_serialization=True)
                torch.save({
                    "config": config, "queries_consumed": cursor, "updates": updates,
                    "optimizer": optimizer.state_dict(), "rank_rng": ranking,
                    "peaks": [row[2] for row in ranking], "recovery": recovery,
                }, staged / "state.pt")
                staged.rename(progress / name)
            report = {
                **config, "checkpoint": str(progress / name), "queries_consumed": cursor,
                "updates_completed": len(updates), "updates": updates,
                "peak_allocated_per_rank_gib": [row[2] for row in ranking],
                "target_reached": len(updates) >= args.max_updates or cursor == 8000,
                "recovery": recovery,
            }
            staged_report = args.output / ".training.json.tmp"
            staged_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            staged_report.replace(args.output / "training.json")
            LOG.info("Saved update %d, %d queries consumed, peak %.2f GiB",
                     len(updates), cursor, max(row[2] for row in ranking))
        if world > 1:
            dist.barrier()
        last_checkpoint = len(updates)

    if rank == 0:
        LOG.info("Starting at update %d with %d ranks, K=%d M=%d, %d groups per update, %d updates per rollout, LR %.3g",
                 len(updates), world, K, M, groups_per_update, args.updates_per_rollout, args.lr)
        if args.ablation:
            LOG.info("Ablation configuration: %s", args.ablation)
    torch.cuda.reset_peak_memory_stats(device)
    span = groups_per_update * args.updates_per_rollout
    for start_at in range(0, len(queries), span):
        batch = queries[start_at:start_at + span]
        minibatches = [batch[i:i + groups_per_update] for i in range(0, len(batch), groups_per_update)]
        local = [group[rank::world] for group in minibatches]
        step = len(updates)
        collected_at = time.monotonic()
        model.eval()
        groups = collect_groups([q for group in local for q in group], banks, demos, index,
                                backend, cider, sampler, step, args.temperature)
        if rank == 0:
            LOG.info("Collected on-policy rollout for updates %d–%d", step + 1, step + len(minibatches))
        model.train()
        offset = 0
        for minibatch, rank_queries in zip(minibatches, local, strict=True):
            current_groups = groups[offset:offset + len(rank_queries)]
            offset += len(rank_queries)
            stats = dict(zip(COUNTERS, reduce(rollout_counters(current_groups)), strict=True))
            recent = updates[-5:] + [stats]
            calls = sum(item["calls"] for item in recent)
            rejected = sum(item["rejected_calls"] for item in recent)
            if not args.ablation and len(recent) == 6 and calls and rejected / calls > 0.25:
                raise RuntimeError(
                    f"Tool-call rejection rate over six updates exceeded 25% at update {len(updates) + 1}: "
                    f"{int(rejected)}/{int(calls)}"
                )
            weighted = [
                pair for group in current_groups for pair in group.weighted_turns(
                    len(minibatch), acquisition=args.ablation != "without_acquisition",
                    answering=args.ablation != "without_answering",
                )
            ]
            turn_batch = args.turn_batch_size
            while True:
                optimizer.zero_grad(set_to_none=True)
                try:
                    loss, delta, n_tokens = backward_turns(
                        model, weighted, device, pad_token_id, args.temperature, turn_batch, visual_tokens
                    )
                except torch.OutOfMemoryError:
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    oom, loss, delta, n_tokens = 1, 0.0, 0.0, 0
                else:
                    oom = 0
                oom, loss, delta, n_tokens = reduce([oom, loss, delta, n_tokens])
                if not oom:
                    break
                if turn_batch == 1:
                    raise RuntimeError("RL forward exceeds memory with one turn per worker")
                turn_batch = 1
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if rank == 0:
                    LOG.warning("Retrying the current update at one turn per forward")
            if not math.isfinite(loss) or not math.isfinite(delta):
                raise RuntimeError("Nonfinite RL loss or likelihood ratio")
            norm = logprob_delta = 0.0
            # With one loss removed, a whole minibatch can have zero active advantage.
            if n_tokens:
                if world > 1:
                    gradient = torch.cat([
                        torch.zeros_like(p).reshape(-1) if p.grad is None else p.grad.reshape(-1) for p in trainable
                    ])
                    dist.all_reduce(gradient)
                    for p, value in zip(trainable, gradient.split([p.numel() for p in trainable]), strict=True):
                        p.grad = value.view_as(p)
                    del gradient
                norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0).item()
                if not math.isfinite(norm):
                    raise RuntimeError("Nonfinite joint RL gradient")
                optimizer.step()
                logprob_delta = delta / n_tokens
            elif not args.ablation:
                raise RuntimeError("No nonzero-advantage token signal in this update")
            elif rank == 0:
                LOG.info("No active advantage at update %d; consumed the batch without an optimizer step",
                         len(updates) + 1)
            cursor += len(minibatch)
            updates.append({
                **stats, "update": len(updates) + 1, "queries": len(minibatch),
                "rollout_start_update": step, "trajectories": len(minibatch) * K,
                "loss": loss, "gradient_norm": norm, "nonzero_advantage_tokens": int(n_tokens),
                "mean_abs_logprob_delta": logprob_delta,
                "cost_scale": min(1.0, max(0.0, (step - 100) / 100)),
                "turn_batch_size": turn_batch,
            })
            if rank == 0:
                LOG.info("Update %d/%d: commit %d/%d, nonempty %d, rejected %d/%d, acquisition signal %d/%d, answer signal %d, "
                         "reward %.3f, loss %.6f, grad %.5f, logp delta %.4f, rollout/update %.1fs",
                         len(updates), args.max_updates, stats["committed"], len(minibatch) * K,
                         stats["nonempty_commits"], stats["rejected_calls"], stats["calls"],
                         stats["acquisition_signal_groups"], len(minibatch),
                         stats["answer_signal_trajectories"],
                         stats["reward_sum"] / (len(minibatch) * K), loss, norm, logprob_delta,
                         time.monotonic() - collected_at)
        if (last_checkpoint == 0 or len(updates) - last_checkpoint >= args.save_every
                or len(updates) >= args.max_updates or cursor == 8000):
            snapshot()


if __name__ == "__main__":
    main()

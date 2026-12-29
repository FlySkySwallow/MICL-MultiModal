#!/usr/bin/env python3
"""Train a Qwen2.5-VL NF4 adapter on action and answer completions."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_acticl_data import load_prepared  # noqa: E402
from scripts.eval_acticl_baselines import CHECKPOINT  # noqa: E402
from scripts.eval_k_ablation import load_vlm  # noqa: E402
from src.acticl.bank import BANK_FILE, BANK_METADATA, file_hash, read_jsonl  # noqa: E402
from src.acticl.rollout import QwenBackend, left_pad_inputs  # noqa: E402
from src.acticl.sft import encode_trajectory  # noqa: E402

LOG = logging.getLogger("train_acticl_sft")
LANGUAGE_LAYERS = (
    r"model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)


def completion_loss(model, examples, device, pad_token_id):
    import torch
    import torch.nn.functional as F

    batches, labels = zip(*examples, strict=True)
    inputs = left_pad_inputs(batches, pad_token_id) if len(batches) > 1 else batches[0]
    width = inputs["input_ids"].shape[1]
    # A causal LM logit predicts the following token. Use the union of the
    # supervised positions across the batch and omit every masked loss term.
    shifted = torch.cat([F.pad(label, (width - label.shape[1], 0), value=-100)
                         for label in labels])[:, 1:]
    indices = shifted.ne(-100).any(dim=0).nonzero(as_tuple=True)[0]
    targets = shifted[:, indices].to(device)
    mask = targets.ne(-100)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(
            **{key: value.to(device) for key, value in inputs.items()},
            logits_to_keep=indices.to(device), use_cache=False,
        )
        return F.cross_entropy(output.logits[mask].float(), targets[mask], reduction="sum")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--acticl-dir", type=Path, default=ROOT / "data/acticl")
    parser.add_argument("--data-root", type=Path, default=ROOT / "output")
    parser.add_argument("--checkpoint", default=str(CHECKPOINT))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=5, help="Trajectories per optimizer update")
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--turn-batch-size", type=int, default=1)
    parser.add_argument("--save-every", type=int,
                        help="Save restart state after this many updates; full runs default to 25, 0 disables")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()
    if min(args.epochs, args.grad_accum, args.max_length, args.turn_batch_size) < 1 or (
        args.max_updates is not None and args.max_updates < 1
    ) or not 0 < args.lr:
        parser.error("Training counts and learning rate must be positive")
    if args.save_every is not None and args.save_every < 0:
        parser.error("--save-every must be nonnegative")
    save_every = args.save_every if args.save_every is not None else 25 if args.max_updates is None else 0
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    import torch
    import torch.distributed as dist
    from bitsandbytes.optim import PagedAdamW8bit
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available() or not 0 <= local_rank < torch.cuda.device_count():
        raise RuntimeError("Each SFT process needs an accessible CUDA device")
    if world == 1 and torch.cuda.device_count() != 1:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to one GPU, or launch one process per GPU with torchrun")
    torch.cuda.set_device(local_rank)
    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    torch.manual_seed(args.seed)
    randomizer = random.Random(args.seed)
    records = list(read_jsonl(args.sft_data))
    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("SFT data is empty or has duplicate IDs")
    queries, demos, _ = load_prepared(args.acticl_dir)
    source = {row["id"]: row for row in queries if row["split"] == "sft_source"}
    pool = {row["id"]: row for row in demos}
    source_hash = file_hash(args.acticl_dir / "sources.json")
    bank_hash = file_hash(args.acticl_dir / BANK_FILE)
    metadata = json.loads((args.acticl_dir / BANK_METADATA).read_text(encoding="utf-8"))
    if source_hash != metadata["sources_sha256"] or bank_hash != metadata["banks_sha256"]:
        raise ValueError("Frozen bank metadata mismatch")
    required_ids = {r["query_id"] for r in records}
    bank_rows = {r["query_id"]: r["demo_ids"] for r in read_jsonl(args.acticl_dir / BANK_FILE)
                 if r["query_id"] in required_ids}
    if required_ids - source.keys() or bank_rows.keys() != required_ids:
        raise ValueError("Training queries must belong to the frozen SFT source")
    for record in records:
        query_id = record["query_id"]
        if (
            record["sources_sha256"] != source_hash or record["banks_sha256"] != bank_hash
            or record["checkpoint"] != args.checkpoint or record["bank_ids"] != bank_rows[query_id]
            or set(record["preview_demo_ids"]) - set(record["bank_ids"])
            or any(not step["ok"] for step in record["steps"])
        ):
            raise ValueError(f"Invalid or stale SFT pair {record['id']}")
    for row in [source[i] for i in required_ids] + [
        pool[i] for i in {i for record in records for i in record["preview_demo_ids"]}
    ]:
        row["image_abs"] = str((args.data_root / row["image_key"]).resolve())

    sft_hash = file_hash(args.sft_data)
    global_batch = world * args.grad_accum
    run_config = {
        "checkpoint": args.checkpoint, "sft_sha256": sft_hash, "sources_sha256": source_hash,
        "banks_sha256": bank_hash, "seed": args.seed, "lr": args.lr, "world_size": world,
        "grad_accum": args.grad_accum, "max_length": args.max_length, "turn_batch_size": args.turn_batch_size,
    }
    progress = args.output.with_name(args.output.name + "-progress")
    snapshots = sorted(progress.glob("step-*/state.pt"))
    snapshot = snapshots[-1] if save_every and snapshots else None
    saved = torch.load(snapshot, map_location="cpu", weights_only=True) if snapshot else None
    if saved is not None and saved["config"] != run_config:
        raise ValueError(f"Restart snapshot does not match this training run: {snapshot}")

    base, processor = load_vlm(args.checkpoint, device_map={"": local_rank})
    num_layers = base.config.text_config.num_hidden_layers
    base = prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    if snapshot:
        model = PeftModel.from_pretrained(base, snapshot.parent, is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(
            r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM", target_modules=LANGUAGE_LAYERS,
        ))
    trained = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
    if len(trained) != num_layers * 7 * 2 or any(
        ".language_model.layers." not in name or ".lora_" not in name for name, _ in trained
    ):
        raise RuntimeError("Expected trainable LoRA A/B matrices only on seven language projections per layer")
    parameters = [parameter for _, parameter in trained]
    count = sum(parameter.numel() for parameter in parameters)
    device = model.device
    if world > 1:
        # Every rank begins from exactly the same adapter while dropout is sampled locally.
        with torch.no_grad():
            for parameter in parameters:
                dist.broadcast(parameter, src=0)
    torch.manual_seed(args.seed + rank)
    if rank == 0:
        LOG.info("Training %d LoRA parameters with %d GPU(s) across %d accepted pairs",
                 count, world, len(records))
    optimizer = PagedAdamW8bit(parameters, lr=args.lr, weight_decay=0.0)
    backend = QwenBackend(processor)
    pad_token_id = processor.tokenizer.pad_token_id

    def encode(record):
        return encode_trajectory(record, source[record["query_id"]], pool, backend, args.max_length)

    def evaluate_probe(examples):
        model.eval()
        with torch.no_grad():
            total = sum(completion_loss(model, [item], device, pad_token_id).item() for item in examples)
        return total / sum(labels.ne(-100).sum().item() for _, labels in examples)

    probe = encode(records[0]) if rank == 0 else None
    if saved is None:
        initial_loss = evaluate_probe(probe) if rank == 0 else None
        updates = []
        resume_epoch, resume_start = 1, 0
        past_peaks = [0.0] * world
    else:
        initial_loss = saved["initial_probe_loss"]
        updates = saved["updates"]
        resume_epoch, resume_start = saved["cursor"]
        past_peaks = saved["peaks"]
        optimizer.load_state_dict(saved["optimizer"])
        cpu_rng, cuda_rng, _ = saved["rank_states"][rank]
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng, device=device)
        del saved
        if rank == 0:
            LOG.info("Restored %d completed updates from %s", len(updates), snapshot)
    if rank == 0:
        LOG.info("Initial supervised probe loss %.4f", initial_loss)
    torch.cuda.reset_peak_memory_stats()

    def save_progress(epoch: int, start: int) -> None:
        rank_state = (torch.get_rng_state(), torch.cuda.get_rng_state(device),
                      max(past_peaks[rank], torch.cuda.max_memory_allocated() / 2**30))
        rank_states = [rank_state]
        if world > 1:
            rank_states = [None] * world
            dist.all_gather_object(rank_states, rank_state)
        if rank == 0:
            progress.mkdir(parents=True, exist_ok=True)
            name = f"step-{len(updates):06d}"
            with tempfile.TemporaryDirectory(dir=progress) as tmp:
                staged = Path(tmp) / name
                model.save_pretrained(staged, safe_serialization=True)
                torch.save({
                    "config": run_config, "cursor": (epoch, start), "updates": updates,
                    "initial_probe_loss": initial_loss, "optimizer": optimizer.state_dict(),
                    "rank_states": rank_states, "peaks": [item[2] for item in rank_states],
                }, staged / "state.pt")
                staged.rename(progress / name)
            LOG.info("Saved restart snapshot %s", progress / name)
        if world > 1:
            dist.barrier()

    def backprop_group(group, turns_per_batch: int) -> float:
        total_loss = 0.0
        for record in group[rank::world]:
            examples = encode(record)
            target_count = sum(labels.ne(-100).sum().item() for _, labels in examples)
            for offset in range(0, len(examples), turns_per_batch):
                turns = examples[offset:offset + turns_per_batch]
                loss = completion_loss(model, turns, device, pad_token_id) / (target_count * len(group))
                loss.backward()
                total_loss += loss.detach().item()
        return total_loss

    model.train()
    for epoch in range(1, args.epochs + 1):
        order = records[:]
        randomizer.shuffle(order)
        if epoch < resume_epoch:
            continue
        for start in range(resume_start if epoch == resume_epoch else 0, len(order), global_batch):
            if args.max_updates and len(updates) >= args.max_updates:
                break
            group = order[start:start + global_batch]
            turn_batch = args.turn_batch_size
            rng_cpu = torch.get_rng_state()
            rng_cuda = torch.cuda.get_rng_state(device)
            while True:
                optimizer.zero_grad(set_to_none=True)
                group_loss = 0.0
                memory_error = False
                try:
                    group_loss = backprop_group(group, turn_batch)
                except torch.OutOfMemoryError:
                    memory_error = True
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                if world > 1:
                    oom = torch.tensor(int(memory_error), device=device)
                    dist.all_reduce(oom, op=dist.ReduceOp.MAX)
                    memory_error = bool(oom.item())
                if not memory_error:
                    break
                if turn_batch == 1:
                    raise RuntimeError(f"Even a single turn ran out of memory at update {len(updates) + 1}")
                if rank == 0:
                    LOG.warning("Retrying update %d with a single turn per forward", len(updates) + 1)
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                torch.set_rng_state(rng_cpu)
                torch.cuda.set_rng_state(rng_cuda, device=device)
                turn_batch = 1
            if world > 1:
                # Trajectories contain different numbers of turns. Sync once per
                # optimizer update so all ranks call the same collectives.
                gradients = torch.cat([
                    torch.zeros_like(p).view(-1) if p.grad is None else p.grad.reshape(-1)
                    for p in parameters
                ])
                dist.all_reduce(gradients)
                for parameter, grad in zip(parameters, gradients.split([p.numel() for p in parameters])):
                    parameter.grad = grad.view_as(parameter)
                reduced_loss = torch.tensor(group_loss, device=device)
                dist.all_reduce(reduced_loss)
                group_loss = reduced_loss.item()
            norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
            if not torch.isfinite(norm) or not torch.isfinite(torch.tensor(group_loss)):
                raise RuntimeError("Non-finite SFT loss or gradient")
            optimizer.step()
            updates.append({"epoch": epoch, "loss": group_loss, "gradient_norm": norm.item(),
                            "pairs": len(group), "turn_batch_size": turn_batch})
            if rank == 0 and (len(updates) == 1 or len(updates) % 2 == 0):
                LOG.info("Update %d loss %.4f grad_norm %.4f", len(updates), group_loss, norm.item())
            if save_every and len(updates) % save_every == 0:
                save_progress(epoch, min(start + global_batch, len(order)))
            if args.max_updates and len(updates) >= args.max_updates:
                break
        if args.max_updates and len(updates) >= args.max_updates:
            break
    peak_gib = max(past_peaks[rank], torch.cuda.max_memory_allocated() / 2**30)
    peaks = [peak_gib]
    if world > 1:
        peaks = [None] * world
        dist.all_gather_object(peaks, peak_gib)
    if rank != 0:
        dist.barrier()
        dist.destroy_process_group()
        return
    final_loss = evaluate_probe(probe)
    report = {
        "checkpoint": args.checkpoint, "sft_sha256": sft_hash,
        "sources_sha256": source_hash, "banks_sha256": bank_hash, "training_pairs": len(records),
        "unique_queries": len(required_ids), "trainable_parameters": count,
        "seed": args.seed, "lr": args.lr, "epochs_requested": args.epochs, "grad_accum": args.grad_accum,
        "world_size": world, "global_batch": global_batch, "max_length": args.max_length,
        "turn_batch_size": args.turn_batch_size,
        "updates": updates, "initial_probe_loss": initial_loss,
        "final_probe_loss": final_loss, "peak_allocated_gib": max(peaks), "peak_allocated_per_rank_gib": peaks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / args.output.name
        model.save_pretrained(staged, safe_serialization=True)
        (staged / "training.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        staged.rename(args.output)
    LOG.info("Saved %d updates, probe loss %.4f -> %.4f, peak %.2f GiB: %s",
             len(updates), initial_loss, final_loss, max(peaks), args.output)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

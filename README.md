# MICL-MultiModal

A research toolkit for **Multimodal In-Context Learning (MICL)** on ScienceQA, VQAv2, CIFAR-100, and Flickr30k. It evaluates zero-shot and retrieval-augmented VLMs on prepared datasets and reproduces **ActICL**, including active demonstration acquisition, supervised fine-tuning, joint reinforcement learning, and matched held-out evaluation. The local web demo provides free-form chat, dataset questions, and an experiment dashboard.

## What this repository provides

- [MICL baselines](#evaluation) cover zero-shot and retrieval-augmented evaluation, a sweep over demonstration counts, offline CIDEr rescoring, and plots.
- [ActICL reproduction](#acticl-reproduction) covers frozen query splits and candidate banks, tool-based acquisition, SFT, joint RL, and evaluation with training ablations.
- [Web demo](#web-demo) provides free-form chat, a held-out question explorer with PNG export, and an offline experiment dashboard.

The project uses four datasets.

| Dataset | Task | Source |
|---|---|---|
| ScienceQA-IMG | multiple-choice science VQA | [Baidu Netdisk](https://pan.baidu.com/s/1gNz3fIznbEeyzuTriTkSLQ?pwd=nuaa) |
| VQAv2 | open-ended visual QA | [Baidu Netdisk](https://pan.baidu.com/s/1gNz3fIznbEeyzuTriTkSLQ?pwd=nuaa) |
| Flickr30k | image captioning | [Baidu Netdisk](https://pan.baidu.com/s/1gNz3fIznbEeyzuTriTkSLQ?pwd=nuaa) |
| CIFAR-100 | object classification | [Baidu Netdisk](https://pan.baidu.com/s/1gNz3fIznbEeyzuTriTkSLQ?pwd=nuaa) |

## Dataset download

The raw archives are available through the dataset links above with extraction code `nuaa`. This workspace starts from the prepared `output/` directory. Copy it from the existing reproduction workspace if you are setting up another machine. Starting from the raw archives also requires the original W1 converter (`prepare_data.py`), which is absent from this checkout. `build_acticl_data.py` reads the converted JSONL and images.

## Installation

Use Python 3.10 or newer and run commands from the project root. On the reproduction server, activate the existing environment.

```bash
source ~/venvs/main/bin/activate
```

For a new environment, install the packages needed for your workflow in order.

| Workflow | Installation | Used for |
|---|---|---|
| CPU preview and data checks | `python -m pip install numpy Pillow filelock` | Mock demo, ActICL split verification, and baseline smoke tests |
| Qwen checkpoint download | `python -m pip install huggingface-hub` | Standalone download helper on a machine with network access |
| Qwen inference and CLIP features | Install a matching CUDA build of PyTorch and TorchVision, then run `python -m pip install transformers==5.17.0 accelerate==1.15.0 bitsandbytes==0.51.0 qwen-vl-utils==0.0.14 safetensors` | Real baseline runs, bank encoding, rollouts, and live demo |
| LoRA training and adapter inference | `python -m pip install -r requirements-sft.txt` | SFT, RL, full adapter evaluation, and live ActICL dataset questions |
| Legacy MICL text retrieval | `python -m pip install sentence-transformers` | Default MiniLM text encoder in `eval_k_ablation.py` |
| Plotting | `python -m pip install matplotlib` | `plot_curves.py` |

The reproduction server uses Python 3.10, PyTorch 2.5.1 with CUDA 12.4, TorchVision 0.20.1, and PEFT 0.21.3. Its PEFT installation is under `/tmp/acticl-peft` and is imported through `PYTHONPATH`. Use the following in that environment while the directory is available, or install PEFT from [requirements-sft.txt](requirements-sft.txt) into the active virtual environment.

```bash
export PYTHONPATH="/tmp/acticl-peft${PYTHONPATH:+:$PYTHONPATH}"
```

- ActICL uses a local Qwen2.5-VL-7B-Instruct checkpoint and a local `openai/clip-vit-base-patch32` snapshot with `model.safetensors`. Pass `--checkpoint` or `--clip-model` where supported when the model files live outside the default paths below. The CLIP retriever uses Hugging Face Transformers. Legacy MICL can load an offline MiniLM snapshot via `SENTENCE_TRANSFORMERS_LOCAL_MODEL`.
- Real Qwen inference uses CUDA with 4-bit NF4. The training launchers use Bash and `flock` on Linux. GPU auto-selection uses `nvidia-smi`, and the scheduled handoff relies on user-level systemd services.
- Dry runs use gold answers as predictions to check the pipeline on CPU. The ActICL rollout dry run still uses PyTorch, TorchVision, Transformers, and Qwen vision utilities for preprocessing and token counts. It needs the local Qwen processor and matching CLIP snapshot, and uses CPU CLIP for cache misses by default. CIDEr rescoring and Markdown summaries use the standard library. Plotting uses Matplotlib.

## Repository layout

The main source files and local artifacts are organized as follows. Run the evaluation and orchestration commands from the project root.

```
MICL-MultiModal/
├── scripts/                       # MICL and ActICL command-line entry points
│   ├── eval_zero_shot.py, eval_k_ablation.py
│   ├── rescore_flickr_cider.py, plot_curves.py, summarize_w3.py
│   ├── build_acticl_data.py, eval_acticl_baselines.py, run_acticl_rollout.py
│   ├── build_acticl_sft.py, train_acticl_sft.py, train_acticl_rl.py
│   ├── validate_acticl_rl.py, summarize_acticl_stage5.py
│   └── run_acticl_*.sh, finish_acticl_sft.sh
├── src/                           # Shared metrics, prompts, CIDEr, and retrieval
│   └── acticl/                    # Banks, actions, rollouts, SFT filtering, and RL objectives
├── demo/                          # Local HTTP server, three pages, and static assets
│   └── static/vendor/             # Local browser screenshot library and license
├── demo-images/                   # Exported demo screenshots and per-question analysis
│   ├── 自由问答/                  # Free-form chat screenshots
│   ├── 数据集体验/                # 16 question folders with five strategy screenshots each
│   │   └── demo结果解读.md         # Within-question comparisons and links to the original PNGs
│   └── 实验结果/                  # Result dashboards for four datasets and two selection settings
├── tests/                         # Rollout, SFT, and RL unit tests
├── report/                        # Course progress reports
├── output/                        # Prepared dataset inputs
│   └── {scienceqa,vqav2,cifar100,flickr30k}/{demos.jsonl,eval.jsonl,images/}
├── data/                          # Frozen manifests, embedding cache, and downloaded models
│   ├── acticl/                    # sft_source.jsonl, rl.jsonl, held_out.jsonl, demo_pool.jsonl,
│   │                              # sources.json, banks/{records.jsonl,metadata.json}, sft.jsonl
│   ├── acticl_cache/              # CLIP embeddings used by the ActICL bank builder
│   └── hf_cache/                  # Qwen2.5-VL-7B-Instruct/ and local CLIP snapshot
├── checkpoints/                   # Pilot, formal SFT, RL, and ablation adapters and restart states
├── results/                       # Evaluation, training validation, and logs
│   ├── zero_shot/                 # Default MICL zero-shot output
│   ├── w3_k_ablation/             # Default MICL k sweep output, created on demand
│   └── acticl/
│       ├── baselines/, rollout/, sft/, rl/
│       └── evaluation/           # Full matched comparison.json and ablation/
└── result/                        # Earlier local zero-shot runs
```

Code and documents can be copied independently of the large local artifacts. To replay the demo on another machine, also copy the prepared images in `output/`, the frozen ActICL data under `data/acticl/`, and the saved evaluations under `results/acticl/`. Live mode additionally requires the model and adapter files.

## Output format

Each prepared dataset contains `demos.jsonl` (retrieval pool), `eval.jsonl` (evaluation set), and an `images/` folder. Multiple questions can reference the same PNG. Each JSONL line follows the same schema.

```json
{
  "id": "c100_00002",
  "image_path": "images/c100_00002.png",
  "question": "What is the object in the image?",
  "answer": "seal",
  "answers": ["seal"],
  "task_type": "classification",
  "source": "cifar100"
}
```

| Field | Description |
|---|---|
| `id` | Unique sample identifier |
| `image_path` | Image path relative to the dataset output folder |
| `question` | Prompt question (choices are appended for multiple-choice tasks) |
| `answer` | Primary answer string |
| `answers` | List of acceptable answers (e.g. 5 captions for Flickr30k) |
| `task_type` | `classification` / `vqa` / `caption` / subject name |
| `source` | Source dataset name |

## Evaluation

The MICL evaluators read the prepared data under `<data-root>/<dataset>/{eval.jsonl,demos.jsonl,images/}`. The two evaluation scripts use the same task metrics and select the same query set when run with matching dataset, seed, and sample count arguments.

1. **Zero-shot baseline** — one image + question, no demos (`eval_zero_shot.py`).
2. **Retrieval-augmented MICL + k ablation** — zero-shot (`none`, k=0) vs. top-k CLIP demos prepended to the prompt (`retrieve`), `k∈{1,2,4,8}` (`eval_k_ablation.py`).

### Why metrics differ per dataset

A single exact-match metric would be wrong here. Each dataset gets a task-appropriate scorer:

| Dataset | Prompt instruction | Prediction extraction | Metric |
|---|---|---|---|
| ScienceQA | answer with option text only | option letter / option text | normalized exact-match |
| VQAv2 | **answer with a short phrase** | strip prefix; collapse leading yes/no clauses | normalized exact-match over multiple references |
| CIFAR-100 | answer with the class name only | keep descriptive sentence | class-token recall (fraction of class-name tokens present) |
| Flickr30k | describe in one sentence | full caption | **CIDEr** (1–4-gram TF-IDF cosine, averaged over 5 references) |

> The short-answer instruction matters: without it, VQAv2 predictions become
> full descriptive sentences ("The brown thing appears to be...") while the
> references are short phrases ("pepper"), so exact-match scores 0 even when
> the answer is semantically present. This was verified empirically (0.00 →
> 0.65 on a 20-sample probe after adding the instruction).

> **CIDEr details.** `src/cider.py` implements the standard TF-IDF cosine form
> (1–4 grams, equal weights, averaged over all reference captions). IDF is
> estimated once over the evaluated references, with an n-gram counted at most
> once per image. A lightweight lowercase/contraction-splitting tokenizer is
> used instead of PTBTokenizer, so **no Java / CoreNLP dependency is needed**.
> Scores are reported on a 0–1 scale and are not expected to be numerically
> identical to `pycocoevalcap` output.

### Zero-shot baseline

```bash
# Four datasets, 60 fixed-seed queries each, one model load
python scripts/eval_zero_shot.py \
  --data-root output \
  --checkpoint data/hf_cache/Qwen2.5-VL-7B-Instruct \
  --datasets scienceqa vqav2 flickr30k cifar100 \
  --num-samples 60 \
  --output-dir results/zero_shot
```

Smoke test without loading the model (validates data loading, sampling, and scoring; uses gold answers as predictions):

```bash
python scripts/eval_zero_shot.py \
  --data-root output --dry-run --num-samples 10 --output-dir results/zero_shot_smoke
```

(Argument reference: [Script arguments](#script-arguments) → `eval_zero_shot.py`.)

**Outputs.** The evaluator writes `zero_shot_<dataset>.json` with per-question predictions and scores, plus `baseline_table.json` and `baseline_table.md`. The score is the mean per-question metric. For binary metrics this is accuracy and `Correct / N` is the hit count. CIDEr has no binary hit count.

**Reported MICL baseline.** This table records the zero-shot reference used in course progress update 3. The run used Qwen2.5-VL-7B-Instruct (4-bit NF4), 200 queries per dataset sampled with seed 42, and `max_new_tokens=48`. All datasets produced zero empty predictions. The current workspace's `results/zero_shot/baseline_table.md` contains the results of a separate server run.

| Dataset | Metric | Score | Correct / N |
|---|---|---:|---:|
| ScienceQA | normalized exact-match | 0.8700 | 174 / 200 |
| VQAv2 | normalized exact-match | 0.8150 | 163 / 200 |
| Flickr30k | CIDEr | 0.1022 | — |
| CIFAR-100 | class-token recall | 0.3900 | 73 / 200 |

Score is the mean per-sample metric. For CIFAR-100, mean token recall (0.3900) differs from the strict all-tokens-present accuracy (0.3650 = 73/200). CIFAR-100 is the hardest zero-shot case (100 fine-grained classes); this is the task where retrieval-augmented in-context learning is expected to help most. Flickr30k now uses CIDEr instead of CLIP image–text cosine: the previous 0.965 was a cosine-alignment score and is **not comparable** to the CIDEr value above.

### Rescoring Flickr30k only

To change the Flickr30k caption metric on an existing run without reloading the 7B (the saved result keeps `pred_raw` + `id`; the script rebuilds the same 5 reference captions with the same seed):

```bash
python scripts/rescore_flickr_cider.py \
  --data-root output \
  --result-json results/zero_shot/zero_shot_flickr30k.json \
  --output-dir results/zero_shot_cider
```

(Argument reference: [Script arguments](#script-arguments) → `rescore_flickr_cider.py`.)

### Retrieval-augmented MICL + k ablation

Two modes only: **zero-shot** (`none`, k=0) and **retrieval-augmented in-context learning** (`retrieve`, top-k demos prepended to the prompt). The default retrieval policy is **uniform across all four datasets**:

| Dataset | Retrieval similarity (default) | image weight |
|---|---|---:|
| CIFAR-100 | 0.7 × CLIP image + 0.3 × MiniLM text cosine | `0.7` |
| Flickr30k | 0.7 × CLIP image + 0.3 × MiniLM text cosine | `0.7` |
| ScienceQA | 0.7 × CLIP image + 0.3 × MiniLM text cosine | `0.7` |
| VQAv2 | 0.7 × CLIP image + 0.3 × MiniLM text cosine | `0.7` |

CIFAR-100 / Flickr30k use fixed-question templates, so their text cosine is constant and 0.7/0.3 reduces to image-only ranking.

Image and text are encoded into **separate** indices (different embedding spaces) and their cosine scores are fused at query time; both are L2-normalized. The demo pool is encoded **once** at `k=max(ks)` and cached as `.npy` (fingerprint includes the pool content, text model and image weight); smaller k values are truncations of the same ranking, so no re-encoding is needed. This matters for VQAv2, whose demo pool has ~171k entries.

```bash
python scripts/eval_k_ablation.py \
  --data-root output \
  --checkpoint data/hf_cache/Qwen2.5-VL-7B-Instruct \
  --datasets scienceqa vqav2 flickr30k cifar100 \
  --ks 1 2 4 8 --num-samples 200 --seed 42 \
  --output-dir results/w3_k_ablation

python scripts/plot_curves.py \
  --table results/w3_k_ablation/ablation_table.json \
  --output-dir results/w3_k_ablation/figures

python scripts/summarize_w3.py \
  --result-dir results/w3_k_ablation
```

CPU dry-run (no 7B, no CLIP index; sequential demos keep the scaffolding testable — predictions are gold answers, so scores are not meaningful):

```bash
python scripts/eval_k_ablation.py --data-root output --datasets scienceqa vqav2 flickr30k cifar100 \
  --ks 1 2 4 8 --num-samples 10 --dry-run --output-dir results/w3_k_ablation_smoke
```

To force CLIP onto the CPU in a real run (e.g. no free GPU), pass `--device cpu`; note the 7B model itself still needs CUDA via `device_map="auto"`.

If the repo id cannot be reached offline, set `SENTENCE_TRANSFORMERS_LOCAL_MODEL` to a local snapshot path; the retriever loads that snapshot instead.

(Argument reference: [Script arguments](#script-arguments) → `eval_k_ablation.py` / `plot_curves.py`.)

**Outputs.** Per `(dataset, mode, k)` cell: `<dataset>_none.json` and `<dataset>_retrieve_k<k>.json` (per-sample predictions, demo ids, image counts, and summary). Aggregate: `ablation_table.json` / `.md` with a `delta = retrieve − none` column. Figures: `k_curve_<dataset>.png`, `k_curve_combined.png`, and `task_spectrum_k4.png`. `summarize_w3.py` additionally writes `metrics.md` with the two-mode comparison, the full k table, and none→retrieve flip cases.

**Results.** Qwen2.5-VL-7B-Instruct (4-bit NF4), the same 200 fixed-seed queries per dataset as the zero-shot baseline (seed 42), `k∈{1,2,4,8}`. ScienceQA and VQAv2 use exact match, CIFAR-100 uses mean class-token recall, and Flickr30k uses CIDEr. Retrieval uses the default 0.7 image + 0.3 MiniLM text policy on all four datasets.

| Dataset | Metric | none (k=0) | best retrieve | best k | Δ (best − none) |
|---|---|---:|---:|---:|---:|
| ScienceQA | exact-match | 0.8700 | **0.9050** | 8 | +0.0350 |
| VQAv2 | exact-match | 0.8150 | **0.8800** | 4 | +0.0650 |
| CIFAR-100 | class-token recall | 0.3900 | **0.7600** | 8 | +0.3700 |
| Flickr30k | CIDEr | 0.1022 | **0.1122** | 2 | +0.0100 |

Retrieval helps most on the closed-label task (CIFAR-100 improves monotonically with k), followed by short-answer VQA and multiple-choice ScienceQA. Open-ended captioning gains are smaller. The default sweep writes `results/w3_k_ablation/ablation_table.json`. The plotting and summary commands above write the figures and `metrics.md` alongside it.

## ActICL reproduction

The ActICL pipeline adds active demonstration acquisition and joint post-training to the four-dataset MICL project. The recorded run uses Qwen2.5-VL-7B-Instruct, 4-bit NF4 QLoRA on the language layers, and three RTX 4090 GPUs per training run. It evaluates the method with local data, budgets, and hardware. ActICL uses its own seed-2026 split with **8,000 held-out queries**. The earlier 200-query-per-dataset results above use seed 42. [Reproduction plan](ACTICL复现方案-3x4090.md) · [Reproduction handoff](ActICL复现成果交接.md)

Run these commands from the project root with the processed datasets under `output/`, local Qwen and CLIP models available, and the environment from [Installation](#installation) activated.

### Step 1 · Frozen data and baselines

[Data builder](scripts/build_acticl_data.py) · [Split and bank rules](src/acticl/bank.py) · [Baseline evaluator](scripts/eval_acticl_baselines.py)

Split **20,000 queries** by image into 4,000 SFT source queries, 8,000 RL queries, and 8,000 held-out queries. Build a shared pool of **50,000 demonstrations** and freeze a bank of **512 candidates per query**. Candidate banks mix same-task, CLIP-similar, cross-dataset, and random examples. The three query splits have disjoint query IDs and image keys. Held-out image keys are also excluded from the shared pool.

Verify frozen data in an existing workspace. To build from prepared datasets in a fresh workspace, first run `python scripts/build_acticl_data.py --phase all --seed 2026`.

```bash
python scripts/build_acticl_data.py --phase verify
```

For a new baseline run, write results into the per-mode folders used by SFT validation and dataset replay, then merge the three tables for Step 5.

```bash
python scripts/eval_acticl_baselines.py --modes none --batch-size 8 --resume --output-dir results/acticl/baselines/none
for mode in random retrieve; do
  python scripts/eval_acticl_baselines.py --modes "$mode" --batch-size 24 --resume --output-dir "results/acticl/baselines/$mode"
done

python - <<'PY'
import json
from pathlib import Path

root = Path("results/acticl/baselines")
rows = []
for mode in ("none", "random", "retrieve"):
    path = root / mode / "baseline_table.json"
    rows.extend(json.loads(path.read_text(encoding="utf-8")))
staged = root / ".baseline_table.tmp"
staged.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
staged.replace(root / "baseline_table.json")
PY
```

Both 4-shot baselines draw from the same bank for each query. The random baseline draws four distinct examples. The similarity baseline ranks by CLIP image and text cosine similarities with weights 0.7 and 0.3. All three baselines use greedy decoding with a 48-token answer limit.

| Dataset | Held-out queries | Metric | Zero-shot | Random 4-shot | Similarity 4-shot |
|---|---:|---|---:|---:|---:|
| ScienceQA | 827 | normalized exact-match | 85.49% | 86.46% | 85.49% |
| VQAv2 | 3,200 | normalized exact-match | 81.09% | 83.06% | 83.87% |
| CIFAR-100 | 2,373 | class-token recall | 41.09% | 45.15% | 71.20% |
| Flickr30k | 1,600 | CIDEr | 0.0854 | 0.0964 | 0.0925 |

### Step 2 · Active demonstration acquisition

The model issues four structured actions. `search` returns up to six previews, `read` reveals a selected candidate, `curate` changes which examples are retained, and `solve` commits the context. A separate answering call receives the query and the retained examples in read order. The local budgets are **8 tool calls**, **8,192 acquisition tokens**, and **4,096 retained-context tokens**. Fixed 4-shot requires exactly four retained examples. Adaptive selection can also commit an empty context. [Tool protocol](src/acticl/actions.py) · [Rollout implementation](src/acticl/rollout.py)

```bash
# Exercise the tool protocol and scoring without generating VLM answers.
python scripts/run_acticl_rollout.py --split sft_source --per-dataset 3 --shots 4 adaptive --dry-run
```

The scripted check submitted a nonempty context on **21 of 24 requests** with zero rejected calls. It passed **9/12** fixed 4-shot and **12/12** adaptive requests. In a separate 12-request smoke test, the pretrained model submitted no nonempty contexts. Four adaptive requests ended with empty contexts, and eight fixed-count requests failed their budget checks. These runs motivated a pilot SFT stage for the tool protocol.

### Step 3 · Rejection-sampled supervised fine-tuning

The pilot uses scripted acquisition with model-generated answers. Filtering 256 attempts produced 188 pilot training pairs. The resulting adapter collected the formal training data with four acquisition attempts per query and two answers per committed context. Filtering required valid tools, a nonempty context within the budgets, and a qualifying answer. Flickr30k uses a per-query CIDEr threshold based on reference captions. The filter retains the best qualifying answer per trajectory and deduplicates the accepted examples. [Filtering and supervision](src/acticl/sft.py)

The formal SFT runner uses the pilot adapter and saved pilot sampling checks to collect and merge three shards, then trains a fresh LoRA adapter from the base model. For a prepared reproduction workspace with those pilot artifacts, select three available GPUs.

```bash
CUDA_VISIBLE_DEVICES=0,1,2 bash scripts/run_acticl_sft_full.sh
```

Formal SFT retained **4,000 trajectory–answer pairs from 8,296 attempts**, covering 1,787 unique questions. The dataset counts were 468 ScienceQA, 1,655 VQAv2, 886 CIFAR-100, and 991 Flickr30k. Training used LoRA rank 32, alpha 64, learning rate `2e-4`, and two epochs for **534 updates**. Cross-entropy supervises the generated tool actions and answer tokens. Prompts, images, and replayed tool outputs serve as context. [SFT driver](scripts/run_acticl_sft_full.sh) · [SFT trainer](scripts/train_acticl_sft.py)

The SFT check used the same **32 held-out questions** in both modes, with eight questions per dataset. It submitted nonempty contexts on **31/32** fixed 4-shot and **32/32** adaptive requests. There was one budget failure and zero rejected tool calls.

### Step 4 · Joint reinforcement learning

Start from formal SFT and use the separate 8,000-query RL split, half fixed 4-shot and half adaptive. Sample **two acquisition trajectories and two answers per valid context**, with nine query groups per update. The acquisition objective rewards answer quality and penalizes resource use and failed trajectories. The answering objective compares answers within the same context, mixing a fixed reference score into the baseline. The trainer applies a clipped token objective to both stages and ramps the acquisition and context costs between steps 100 and 200. [Reward and advantages](src/acticl/reward.py) · [RL trainer](scripts/train_acticl_rl.py)

```bash
CUDA_VISIBLE_DEVICES=0,1,2 python -m torch.distributed.run --standalone --nproc-per-node=3 \
  scripts/train_acticl_rl.py --output checkpoints/acticl-rl-health --max-updates 50 --lr 5e-5

# Continue from the 50-step check on idle GPUs and run the matched validation.
bash scripts/run_acticl_rl_recovery.sh
```

The first 50 updates yielded **881/900** nonempty submissions. The first full run later lost nonempty submissions from step 95 onward and stopped after a generated image placeholder caused a mismatch during replay. The successful run resumed from step 50, lowered the learning rate from `5e-5` to `2e-6`, and masked visual input-only tokens in sampling and loss calculation.

| Completed training check | Result |
|---|---:|
| Optimizer updates | **889** |
| RL queries covered | **8,000** |
| Nonempty submissions on training rollouts | **15,770 / 16,000 (98.56%)** |
| Rejected tool calls on training rollouts | **69 / 86,677** |
| Peak allocated GPU memory per rank, maximum | **14.16 GiB** |

The final adapter passed validation. On the same 32-question check as SFT, it submitted nonempty contexts on **30/32** fixed 4-shot and **32/32** adaptive requests with zero rejected calls. These figures measure the acquisition workflow and checkpoint readiness. Full-set answer quality and training-stage comparisons are recorded in the [reproduction handoff](ActICL复现成果交接.md). [Recovery driver](scripts/run_acticl_rl_recovery.sh) · [Final validator](scripts/validate_acticl_rl.py)

### Step 5 · Full held-out evaluation and training ablations

The main evaluation uses the same **8,000 held-out questions** as Step 1 and makes **16,000 requests per model**, covering fixed 4-shot and adaptive selection. The launcher verifies Step 4, evaluates the formal SFT and recovered joint RL adapters in shards, then writes `results/acticl/evaluation/comparison.json`.

```bash
bash scripts/run_acticl_stage5.sh
```

The ablation runner compares a fresh joint RL control against `without_acquisition`, `without_answering`, and `rl_only`. Each uses learning rate `2e-6` from its first update. The fresh control provides the matched comparison for these variants. To restrict the queue to physical GPU indices 3–5, use the `rear` mode.

```bash
bash scripts/run_acticl_ablations.sh rear
```

The launcher reuses completed reports. The four variant reports and the aggregate comparison are written under `results/acticl/evaluation/ablation/`.

The five-step reproduction is complete. The main evaluation covers 32,000 requests, and the four ablation groups cover 64,000 requests. Under adaptive selection, joint RL improves VQAv2 by 3.97 percentage points and CIFAR-100 by 1.43 points relative to SFT. ScienceQA and Flickr30k score lower than SFT in both settings. The adaptive joint RL run uses 51.3% fewer acquisition tokens than its fixed 4-shot run. Removing SFT leads to budget failures on all 8,000 fixed 4-shot requests. [Step 5 results](ActICL第五步复现结果.md) · [Overall evaluation](ActICL复现结果解读与评价.md)

A follow-up check found same-question variants in the banks for 449 of 827 ScienceQA held-out questions and one Flickr30k question with an identical image file in its bank. The same-image file check found no matches for VQAv2 and CIFAR-100. The scores above use the original evaluation banks. [Evaluation scope and counts](ActICL第五步复现结果.md#1-评测设置与验收)

## Web demo

```bash
source ~/venvs/main/bin/activate
python -m demo.server --check
python -m demo.server --mode mock --port 7860
```

The service listens on `127.0.0.1:7860` on the server. Open the forwarded port to use the three pages.

| Page | Features |
|---|---|
| Free-form chat (`/`) | Text, an optional image, and follow-up turns. Mock mode provides simulated replies. |
| Dataset explorer (`/datasets`) | Draw a held-out question from one of four datasets, choose a demonstration strategy, and inspect the answer, score, examples, and tool trace. Mock mode replays matching saved evaluations or shows a scoreless sample report. The report flags retained ScienceQA examples with the same question stem and reference answer. |
| Experiment results (`/results`) | Filter baseline, SFT, joint RL, and four completed ablation results by dataset and selection setting. Both modes read the same saved results. |

Use **导出截图** on the dataset page to download a PNG of the page including the current question, settings, and any displayed report. The filename follows `dataset-question-code-selection-strategy.png`, for example `ScienceQA-sqa_06668-ActICL固定4条.png`. The browser renders the PNG using the bundled [html2canvas 1.4.1](https://html2canvas.hertzen.com/configuration).

For SSH port forwarding, mock replay, and live startup on an idle GPU, see the [demo guide](demo/README.md).

## Script arguments

Run `python scripts/<script>.py --help` or `python -m demo.server --help` for the parser help. Paths below are shown relative to the project root. Dataset identifiers are `scienceqa`, `vqav2`, `cifar100`, and `flickr30k`.

The optional [`download.py`](download.py) helper takes no arguments. It uses the mirror configured in that file to download Qwen2.5-VL-7B-Instruct into `data/hf_cache/Qwen2.5-VL-7B-Instruct/`.

### eval_zero_shot.py

| Flag | Default | Meaning |
|---|---|---|
| `--data-root` | required | Root holding `<dataset>/eval.jsonl` |
| `--checkpoint` | `Qwen/Qwen2.5-VL-7B-Instruct` | VLM weights (local dir or HF id) |
| `--datasets` | all four | Subset to evaluate |
| `--num-samples` | `60` | Queries per dataset, fixed-seed sampled; `0` = all |
| `--max-new-tokens` | `48` | Generation budget |
| `--seed` | `42` | Sampling seed |
| `--output-dir` | `./results/zero_shot` | Where JSON + Markdown tables are written |
| `--dry-run` | off | Skip model load; feed gold answers as predictions |

### eval_k_ablation.py

| Flag | Default | Meaning |
|---|---|---|
| `--data-root` | required | Root holding `<dataset>/{eval,demos}.jsonl` |
| `--checkpoint` | `Qwen/Qwen2.5-VL-7B-Instruct` | VLM weights (local dir or HF id) |
| `--datasets` | all four | Subset to evaluate |
| `--ks` | `1 2 4 8` | k values for the retrieval ablation |
| `--num-samples` | `200` | Queries per dataset; `0` = all |
| `--max-new-tokens` | `48` | Generation budget |
| `--seed` | `42` | Sampling seed (shared with the zero-shot baseline) |
| `--max-demos` | `20000` | Demo-pool cap (used for large pools like VQAv2) |
| `--clip-model` | `openai/clip-vit-base-patch32` | CLIP model path or HF id (loaded via transformers) |
| `--text-model` | `sentence-transformers/all-MiniLM-L6-v2` | Sentence encoder for question text (score-level fusion); pass `''` to fall back to the CLIP text tower (old W3 feature-level fusion) |
| `--image-weight` | unset, uses `0.7` | Override the image weight in image/text score fusion |
| `--device` | auto | Force CLIP / text-encoder device (`cpu` / `cuda`) |
| `--output-dir` | `results/w3_k_ablation` | Where per-cell JSON and aggregate tables are written |
| `--dry-run` | off | Skip 7B/CLIP load; feed gold answers as predictions |
| `--skip-none` | off | Reuse an existing `<dataset>_none.json` instead of rerunning zero-shot |

### rescore_flickr_cider.py

| Flag | Default | Meaning |
|---|---|---|
| `--data-root` | required | Root holding `<dataset>/eval.jsonl` |
| `--result-json` | required | Old `zero_shot_flickr30k.json` to rescore |
| `--output-dir` | required | New baseline output directory |
| `--seed` | from result file | Override sampling seed used to rebuild references |
| `--num-samples` | from result file | Override number of samples used to rebuild references |

### plot_curves.py

| Flag | Default | Meaning |
|---|---|---|
| `--table` | required | `ablation_table.json` from `eval_k_ablation.py` |
| `--output-dir` | `results/w3_k_ablation/figures` | Figure output directory |
| `--spectrum-k` | `4` | Which k to use for the task-spectrum Δ figure |

### summarize_w3.py

| Flag | Default | Meaning |
|---|---|---|
| `--result-dir` | required | `eval_k_ablation.py` output dir (holds `<ds>_*.json` + `ablation_table.json`) |
| `--output` | `<result-dir>/metrics.md` | Report path |
| `--primary-k` | `4` | k used for the flip-case analysis and the two-mode comparison column |

### ActICL data and baselines

The ActICL commands use `output/` for the converted data, `data/acticl/` for frozen manifests, and `data/acticl_cache/` for CLIP embeddings by default. The default Qwen directory is `data/hf_cache/Qwen2.5-VL-7B-Instruct/`. The default CLIP directory is the local `models--openai--clip-vit-base-patch32/snapshots/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` under `data/hf_cache/`.

| Entry point | Arguments and defaults |
|---|---|
| [`build_acticl_data.py`](scripts/build_acticl_data.py) | `--phase all` runs split preparation and bank building. Use `prepare`, `banks`, or `verify` to run one operation. `--data-root`, `--out`, `--clip-model`, and `--cache-dir` override paths. `--seed` defaults to `2026`, `--device` to `cuda`, and `--batch-size` to `64`. `--smoke` creates a small test split. Choose a new `--out` to prepare another split. |
| [`eval_acticl_baselines.py`](scripts/eval_acticl_baselines.py) | `--datasets` defaults to all four and `--modes` to `none random retrieve`. `--num-samples 0` uses the entire held-out split. `--batch-size` defaults to `1`, `--max-new-tokens` to `48`, and `--seed` to `2026`. Set paths with `--data-root`, `--acticl-dir`, `--checkpoint`, and `--output-dir`. Output defaults to `results/acticl/baselines/` or `results/acticl/baseline_dry_run/` with `--dry-run`. `--resume` reuses per-dataset results with matching inputs. |

### ActICL rollout and training

| Entry point | Arguments and defaults |
|---|---|
| [`run_acticl_rollout.py`](scripts/run_acticl_rollout.py) | `--split` accepts `sft_source` (default), `rl`, or `held_out`. `--datasets` defaults to all four. `--per-dataset 1` and `--query-offset 0` select queries. `--shots 4 adaptive` runs both requests per query, and `--alternate-shots` alternates among the requested settings. `--policy` defaults to `model` and also accepts `scripted`. `--dry-run` uses scripted acquisition and gold answers. |
| Rollout paths and budgets | Override input paths with `--data-root`, `--acticl-dir`, `--cache-dir`, `--checkpoint`, and `--clip-model`. `--clip-device` defaults to `cpu`. `--adapter` loads a local adapter for real inference. `--acquisition-budget` defaults to `8192`. `--output` defaults to `results/acticl/rollout/<policy>.jsonl`, or `dry_run.jsonl` in that directory for a dry run. |
| Rollout sampling and recovery | `--trajectories 1`, `--answer-samples 1`, `--temperature 0`, and `--seed 2026` control sampling. `--batch-size` defaults to `1`. Batched model inference supports `--resume`. `--num-shards 1` and `--shard-index 0` select a shard. For batched SFT source rollouts, `--accepted-target` and `--sft-max-length 4096` control collection of eligible pairs. |
| [`build_acticl_sft.py`](scripts/build_acticl_sft.py) | `--rollouts` requires one or more JSONL paths. `--out` defaults to `data/acticl/sft.jsonl`. `--target-pairs` optionally sets an exact pair count. `--max-length` defaults to `4096`, `--acquisition-budget` to `8192`, and `--seed` to `2026`. `--acticl-dir` and `--checkpoint` override input paths. |
| [`train_acticl_sft.py`](scripts/train_acticl_sft.py) | Set `--sft-data` and `--output`. `--epochs 2`, `--grad-accum 5`, `--turn-batch-size 1`, `--max-length 4096`, `--lr 2e-4`, and `--seed 2026` are the defaults. `--max-updates` optionally caps training. `--save-every` defaults to `25` for uncapped training and `0` for capped runs. `--acticl-dir`, `--data-root`, and `--checkpoint` override inputs. Incomplete runs can reuse snapshots beside the final output directory. |
| [`train_acticl_rl.py`](scripts/train_acticl_rl.py) | Set `--output`. `--sft-adapter` defaults to `checkpoints/acticl-sft-full/`. `--resume-from` starts a new recovery run from a saved RL state. `--ablation` accepts `joint_control`, `without_acquisition`, `without_answering`, or `rl_only` and can resume its own saved state in `--output`. `--acticl-dir`, `--data-root`, `--cache-dir`, and `--clip-model` override data and CLIP paths. |
| RL training settings | `--max-updates 50`, `--groups-per-rank 3`, `--updates-per-rollout 2`, `--rollout-batch-size 6`, `--turn-batch-size 2`, `--save-every 10`, `--lr 5e-5`, `--temperature 1.0`, and `--seed 2026` are script defaults. Formal recovery and ablation launchers pass `--max-updates 889 --lr 2e-6`. |
| [`validate_acticl_rl.py`](scripts/validate_acticl_rl.py) | Requires completed `--training` and prefix `--health` training JSONs and `--output` for the validation report. Provide both `--held-out` and `--sft-held-out` rollout paths for matched validation. |

### Reproduction launchers and evaluation summaries

| Entry point | Usage |
|---|---|
| [`run_acticl_sft_full.sh`](scripts/run_acticl_sft_full.sh) | With `CUDA_VISIBLE_DEVICES` set, run `--full` (default), `--collection-only`, `--training-only`, or `--shard-only N`. Full and training-only runs require three GPUs, collection accepts one to three, and a single shard needs one GPU and a shard index from 0 to 2. |
| [`finish_acticl_sft.sh`](scripts/finish_acticl_sft.sh) | Server-side continuation for pending SFT work. The optional `--assist-shard-2` mode uses the approved GPU index set in `ACTICL_SHARED_GPU`. The existing handoff can give this shard an exclusive device via `ACTICL_SHARD2_HANDOFF_GPU`. |
| [`run_acticl_rl_recovery.sh`](scripts/run_acticl_rl_recovery.sh) | No arguments. Continues from the verified 50-step health checkpoint on idle GPUs and runs matched validation. |
| [`run_acticl_stage5.sh`](scripts/run_acticl_stage5.sh) | No arguments. Waits for or completes Step 4, reuses completed held-out shards, and calls the main summarizer. This launcher and the RL recovery launcher select GPUs by host-wide idle status. |
| [`run_acticl_ablations.sh`](scripts/run_acticl_ablations.sh) | The optional queue is `serial` (default, idle GPUs), `rear` (all outstanding variants on GPUs 3–5), `first` (GPUs 0–2), `second` (GPUs 3–5), or `parallel` (server-specific handoff across both trios). |
| [`summarize_acticl_stage5.py`](scripts/summarize_acticl_stage5.py) | No options builds the main comparison. `--ablation <variant>` validates and summarizes the three evaluation shards for one variant. `--ablation-summary` compares the four completed variants against the matched joint RL control. These modes read existing outputs and use no GPU. |

### Demo server and HTTP API

| Flag | Default | Meaning |
|---|---|---|
| `--mode` | `mock` | `mock` uses simulation and saved evaluations. `live` loads the model on the first inference request. `--enable-model` is an alias for `--mode live`. |
| `--port` | `7860` | Port on the server's loopback interface |
| `--gpu` | required for `live` | Index among visible GPUs, starting at 0 |
| `--checkpoint` | `data/hf_cache/Qwen2.5-VL-7B-Instruct` | Local base model directory |
| `--adapter` | `checkpoints/acticl-rl-recovered/progress/step-000889` | Local joint RL adapter for adaptive and fixed-count ActICL questions |
| `--check` | off | Check the delivered pages, data, replay samples, and summaries before serving. Live mode also checks local model and dependency files. |

POST requests use `Content-Type: application/json`. The demo frontend calls the following endpoints.

| Method and path | Input | Response |
|---|---|---|
| `GET /api/status` | None | `mode` reports `preview` or `live` |
| `GET /api/dataset-sample` | `dataset` and optional `exclude` (previous question ID) | Random held-out question, task metric, and image URL |
| `GET /api/dataset-image` | `id` of a question or example | PNG image |
| `POST /api/chat` | `messages` array with alternating user and assistant turns, ending with a user turn. Each turn has `role` and `text`. User turns may include an `image` data URL. | `mode` and `reply` |
| `POST /api/dataset-answer` | `query_id` and `strategy` of `adaptive`, `fixed`, `retrieve`, `random`, or `none`. Set `count` to 1–4 for `fixed`, `retrieve`, and `random`. | Answer, references, task score, retained examples, resource use, and tool log, with source `live`, `replay`, or `mock` |
| `GET /api/results` | None | Saved metrics by dataset and selection mode, baseline scores, and ablation status or scores |

## Demo walkthroughs

- The free-form chat gallery shows example conversations in the multimodal interface. [Free-form chat screenshots](demo-images/自由问答/)
- The dataset explorer walkthrough compares five answering modes for each of 16 held-out questions. Each table links the original screenshot for every mode. [Per-question walkthrough and screenshots](demo-images/数据集体验/demo结果解读.md)
- The results gallery shows the four datasets in adaptive and fixed 4-shot settings, including task scores, acquisition costs, and training ablations. [Experiment dashboard screenshots](demo-images/实验结果/)

## License

MIT

The vendored html2canvas distribution includes its [MIT license](demo/static/vendor/html2canvas-LICENSE.txt).
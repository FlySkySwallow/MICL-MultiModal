# MICL-MultiModal

A portable toolkit for **retrieval-augmented Multimodal In-Context Learning (MICL)** research. It (1) converts four public multimodal datasets into a unified JSONL schema, (2) provides a task-aware evaluation framework for zero-shot vision–language inference, and (3) evaluates retrieval-augmented MICL with a k ablation (zero-shot vs. retrieved in-context demos).

## What this repository provides

- `prepare_data.py` — a **self-contained** converter (no external project modules required). It extracts the raw ZIP archives once, then converts the local files into JSONL. Multi-volume archives are supported.
- `scripts/eval_zero_shot.py` — evaluation framework + **zero-shot baseline** on the four datasets. Loads the VLM once (4-bit NF4), samples a fixed number of queries per dataset with a fixed seed, scores predictions with dataset-appropriate metrics, and writes per-dataset JSON plus an aggregate baseline table.
- `scripts/rescore_flickr_cider.py` — recomputes CIDEr from saved predictions without reloading the 7B (useful when changing only the caption metric).
- `scripts/eval_k_ablation.py` — **retrieval-augmented MICL** evaluation: zero-shot (`none`) vs. CLIP-retrieved in-context demos (`retrieve`), with a k ablation over `k∈{1,2,4,8}` on all four datasets.
- `scripts/plot_curves.py` — plots accuracy–k (CIDEr–k for Flickr30k) curves and the task-spectrum (net gain Δ vs. task openness) figure from the ablation table.
- `scripts/summarize_w3.py` — aggregates all per-cell results into `metrics.md`: two-mode comparison, full k table, and none→retrieve flip cases.
- `src/` — scoring, prompt, and retrieval modules used by the evaluators:
  - `metrics.py` — task-aware answer extraction and scoring (pure Python, unit-testable without a GPU).
  - `prompt.py` — zero-shot and multi-image ICL message construction (real chat template).
  - `cider.py` — CIDEr caption scorer (1–4-gram TF-IDF cosine, pure Python, no Java dependency).
  - `retriever.py` — demo retriever: CLIP image + MiniLM text cosine top-k (0.7/0.3), `.npy` index cache.
- `datasets/` — local directory for raw downloads (not tracked by git).
- `results/` — evaluation outputs (not tracked by git).

The converter supports four datasets:

| Dataset | Task | Source |
|---|---|---|
| ScienceQA-IMG | multiple-choice science VQA | [Baidu Netdisk](https://pan.baidu.com/s/1gNz3fIznbEeyzuTriTkSLQ?pwd=nuaa) |
| VQAv2 | open-ended visual QA | [Baidu Netdisk](https://pan.baidu.com/s/1gNz3fIznbEeyzuTriTkSLQ?pwd=nuaa) |
| Flickr30k | image captioning | [Baidu Netdisk](https://pan.baidu.com/s/1gNz3fIznbEeyzuTriTkSLQ?pwd=nuaa) |
| CIFAR-100 | object classification | [Baidu Netdisk](https://pan.baidu.com/s/1gNz3fIznbEeyzuTriTkSLQ?pwd=nuaa) |

## Dataset download

All raw dataset archives are distributed through one Baidu Netdisk link:

- URL: https://pan.baidu.com/s/1gNz3fIznbEeyzuTriTkSLQ?pwd=nuaa
- Extraction code: `nuaa`

After downloading, place the ZIP files (or extracted directories) under `datasets/` using the layout shown below. No manual extraction is required: the script extracts the needed members once into `datasets/<name>/_extracted/` (using sequential I/O, which is much faster than random reads from a split archive) and reuses them on later runs. Multi-volume sets such as `VQAv2.z01 ... VQAv2.z10 + VQAv2.zip` and `Flickr30k.zip.001/.002` are supported.

## Installation

Dependencies are grouped by workflow — install only what the stage you need requires. Python 3.10+ is recommended throughout.

| Workflow | Command | Needed for |
|---|---|---|
| Data preparation | `pip install pandas pyarrow pillow` | `prepare_data.py` (`pandas + pyarrow` only for the ScienceQA parquet reader; `pillow` for image decode/dedupe) |
| VLM evaluation | `pip install torch transformers accelerate bitsandbytes qwen-vl-utils pillow numpy sentence-transformers` | `eval_zero_shot.py`, `eval_k_ablation.py`, `rescore_flickr_cider.py` (7B 4-bit NF4 inference + scoring) |
| Sentence encoder (default) | included above | `eval_k_ablation.py` uses `sentence-transformers/all-MiniLM-L6-v2` by default for question text (0.7 image + 0.3 text) |
| Plotting | `pip install matplotlib` | `plot_curves.py` (CPU only; any Python env with matplotlib works) |

Install everything at once if you plan to run the full pipeline:

```bash
pip install pandas pyarrow pillow numpy \
  torch transformers accelerate bitsandbytes qwen-vl-utils \
  sentence-transformers matplotlib
```

Notes:

- The default sentence encoder (`sentence-transformers/all-MiniLM-L6-v2`) is downloaded from HuggingFace on first use. In an offline environment, set `SENTENCE_TRANSFORMERS_LOCAL_MODEL=/path/to/local/snapshot` and the retriever will load that snapshot instead.
- The CLIP retriever uses HuggingFace **`transformers.CLIPModel` / `CLIPProcessor`** (already covered by the VLM evaluation line). **`open-clip-torch` is not needed.**
- CIDEr scoring is pure Python (lowercase + contraction-splitting tokenizer). **No Java / CoreNLP / PTBTokenizer dependency.**
- `--dry-run` modes need **none** of the model dependencies: they skip both the 7B and CLIP, and feed gold answers as predictions to validate the data/scoring/plotting scaffolding on CPU.
- A CUDA GPU is expected for real 7B inference (`device_map="auto"`, 4-bit NF4). Data preparation and plotting are CPU-only.

## Data layout

All paths default to being **relative to this script's directory**, so the repo is portable across machines:

```
MICL-MultiModal/
├── prepare_data.py
├── datasets/            # <- put raw downloads here (NOT tracked by git)
│   ├── ScienceQA/       # ScienceQA.zip
│   ├── VQAv2/           # VQAv2.z01 ... .z10 + VQAv2.zip
│   ├── Flickr30k/       # Flickr30k.zip.001 / .002
│   └── CIFAR-100/       # CIFAR-100.zip
│   # each <name>/_extracted/ is created by the script (NOT tracked by git)
├── scripts/             # eval_zero_shot.py, eval_k_ablation.py,
│                        # rescore_flickr_cider.py, plot_curves.py
├── src/                 # metrics.py, prompt.py, cider.py, retriever.py
└── output/              # generated, NOT tracked by git
    ├── scienceqa/{demos.jsonl, eval.jsonl, images/}
    ├── vqav2/{demos.jsonl, eval.jsonl, images/}
    ├── flickr30k/{demos.jsonl, eval.jsonl, images/}
    └── cifar100/{demos.jsonl, eval.jsonl, images/}
```

> **Note:** Raw datasets are large (several GB) and are **not** included in this repository. Download them from the Baidu Netdisk link above and place them under `datasets/<name>/`. The `.gitignore` excludes `datasets/`, `output/` and `results/` so no large files or generated artifacts are committed.

## Data preparation

```bash
# Convert one dataset (uses ./datasets/<name> by default)
python prepare_data.py --dataset scienceqa

# Convert all four datasets
python prepare_data.py --dataset all

# Smoke test: limit to the first N samples
python prepare_data.py --dataset cifar100 --max-samples 32

# Custom paths (useful when raw data lives elsewhere)
python prepare_data.py --dataset vqav2 \
  --root /path/to/VQAv2 --out-root /path/to/output

# Skip extraction and convert an already-extracted directory directly
python prepare_data.py --dataset vqav2 --root /path/to/extracted --no-extract
```

(Argument reference: [Script arguments](#script-arguments) → `prepare_data.py`.)

## Output format

Each dataset produces `demos.jsonl` (retrieval pool) and `eval.jsonl` (evaluation set), plus an `images/` folder. Images are deduplicated: when several questions share the same source image (e.g. VQAv2 has ~10 questions per COCO image), only one PNG is written and every sample references it. Every line follows the same schema:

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

The evaluators consume the W1 output layout (`<data-root>/<dataset>/{eval.jsonl,demos.jsonl,images/}`). Two milestones share the **same fixed-seed query set and the same task-aware metrics**, so any difference is attributable to the retrieved demos:

1. **Zero-shot baseline** — one image + question, no demos (`eval_zero_shot.py`).
2. **Retrieval-augmented MICL + k ablation** — zero-shot (`none`, k=0) vs. top-k CLIP demos prepended to the prompt (`retrieve`), `k∈{1,2,4,8}` (`eval_k_ablation.py`).

### Why metrics differ per dataset

A single exact-match metric would be wrong here. Each dataset gets a task-appropriate scorer:

| Dataset | Prompt instruction | Prediction extraction | Metric |
|---|---|---|---|
| ScienceQA | answer with option text only | option letter / option text | normalized exact-match |
| VQAv2 | **answer with a short phrase** | strip prefix; collapse leading yes/no clauses | normalized exact-match over multiple references |
| CIFAR-100 | answer with the class name only | keep descriptive sentence | class-token recall (all class-name tokens present) |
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
  --data-root D:/path/to/output \
  --checkpoint /path/to/Qwen2.5-VL-7B-Instruct \
  --datasets scienceqa vqav2 flickr30k cifar100 \
  --num-samples 60 \
  --output-dir D:/path/to/results/zero_shot
```

Smoke test without loading the model (validates data loading, sampling, and scoring; uses gold answers as predictions):

```bash
python scripts/eval_zero_shot.py \
  --data-root D:/path/to/output --dry-run --num-samples 10
```

(Argument reference: [Script arguments](#script-arguments) → `eval_zero_shot.py`.)

**Outputs.** For each dataset: `zero_shot_<dataset>.json` (per-sample predictions/scores plus summary), plus `baseline_table.json` and `baseline_table.md` aggregating all four. In the table, **Score** is the mean per-sample metric; for binary metrics it equals accuracy and `Correct / N` is the hit count. For CIDEr, `Correct / N` is not applicable (`—`). Raw data, model weights, and generated outputs are git-ignored.

**Baseline results.** Qwen2.5-VL-7B-Instruct (4-bit NF4), 200 queries per dataset sampled with seed 42, `max_new_tokens=48`. No in-context demos and no retrieval. All datasets produced zero empty predictions.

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
  --data-root D:/path/to/output \
  --result-json D:/path/to/results/zero_shot_old/zero_shot_flickr30k.json \
  --output-dir D:/path/to/results/zero_shot_cider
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
  --data-root D:/path/to/output/_full_all \
  --checkpoint /path/to/Qwen2.5-VL-7B-Instruct \
  --datasets scienceqa vqav2 flickr30k cifar100 \
  --ks 1 2 4 8 --num-samples 200 --seed 42 \
  --output-dir D:/path/to/results/w3

python scripts/plot_curves.py \
  --table D:/path/to/results/w3/ablation_table.json \
  --output-dir D:/path/to/results/w3/figures

python scripts/summarize_w3.py \
  --result-dir D:/path/to/results/w3
```

CPU dry-run (no 7B, no CLIP index; sequential demos keep the scaffolding testable — predictions are gold answers, so scores are not meaningful):

```bash
python scripts/eval_k_ablation.py --data-root D:/path/to/output/_full_all \
  --datasets scienceqa vqav2 flickr30k cifar100 --ks 1 2 4 8 --num-samples 10 --dry-run
```

To force CLIP onto the CPU in a real run (e.g. no free GPU), pass `--device cpu`; note the 7B model itself still needs CUDA via `device_map="auto"`.

If the repo id cannot be reached offline, set `SENTENCE_TRANSFORMERS_LOCAL_MODEL` to a local snapshot path; the retriever loads that snapshot instead.

(Argument reference: [Script arguments](#script-arguments) → `eval_k_ablation.py` / `plot_curves.py`.)

**Outputs.** Per `(dataset, mode, k)` cell: `<dataset>_none.json` and `<dataset>_retrieve_k<k>.json` (per-sample predictions, demo ids, image counts, and summary). Aggregate: `ablation_table.json` / `.md` with a `delta = retrieve − none` column. Figures: `k_curve_<dataset>.png`, `k_curve_combined.png`, and `task_spectrum_k4.png`. `summarize_w3.py` additionally writes `metrics.md` with the two-mode comparison, the full k table, and none→retrieve flip cases.

**Results.** Qwen2.5-VL-7B-Instruct (4-bit NF4), the same 200 fixed-seed queries and seed-42 split as the zero-shot baseline, `k∈{1,2,4,8}`. Scores are accuracy for the three classification/VQA datasets and CIDEr for Flickr30k. Retrieval uses the default 0.7 image + 0.3 MiniLM text policy on all four datasets.

| Dataset | Metric | none (k=0) | best retrieve | best k | Δ (best − none) |
|---|---|---:|---:|---:|---:|
| ScienceQA | exact-match | 0.8700 | **0.9050** | 8 | +0.0350 |
| VQAv2 | exact-match | 0.8150 | **0.8800** | 4 | +0.0650 |
| CIFAR-100 | class-token recall | 0.3900 | **0.7600** | 8 | +0.3700 |
| Flickr30k | CIDEr | 0.1022 | **0.1122** | 2 | +0.0100 |

Retrieval helps most on the closed-label task (CIFAR-100 improves monotonically with k), then short-answer VQA and multiple-choice ScienceQA; open-ended captioning gains only marginally. On CIFAR-100 / Flickr30k the question is a fixed template, so the text cosine is constant and 0.7/0.3 is equivalent to image-only ranking. The full per-k table, figures, and per-sample flip cases are in `results/w3/metrics.md` (generated, git-ignored).

## ActICL reproduction

The ActICL pipeline adds active demonstration acquisition and joint post-training to the four-dataset MICL project. The recorded run uses Qwen2.5-VL-7B-Instruct, 4-bit NF4 QLoRA on the language layers, and three RTX 4090 GPUs per training run. It evaluates the method with local data, budgets, and hardware. ActICL uses its own seed-2026 split with **8,000 held-out queries**. The earlier 200-query-per-dataset results above use seed 42. [Reproduction plan](ACTICL复现方案-3x4090.md) · [Reproduction handoff](ActICL复现成果交接.md)

Run these commands from the repository root with the processed datasets under `output/` and local Qwen and CLIP models available. SFT and RL also require the PEFT dependency in [requirements-sft.txt](requirements-sft.txt). On the reproduction server, activate the existing environment with `source ~/venvs/main/bin/activate`.

### Step 1 · Frozen data and baselines

[Data builder](scripts/build_acticl_data.py) · [Split and bank rules](src/acticl/bank.py) · [Baseline evaluator](scripts/eval_acticl_baselines.py)

Split **20,000 queries** by image into 4,000 SFT source queries, 8,000 RL queries, and 8,000 held-out queries. Build a shared pool of **50,000 demonstrations** and freeze a bank of **512 candidates per query**. Candidate banks mix same-task, CLIP-similar, cross-dataset, and random examples. The three query splits have disjoint query IDs and image keys. Held-out image keys are also excluded from the shared pool.

```bash
# Build the frozen splits and banks once, then verify them.
python scripts/build_acticl_data.py --phase all --seed 2026
python scripts/build_acticl_data.py --phase verify

# Evaluate the full held-out split. Use --phase verify alone for existing data.
python scripts/eval_acticl_baselines.py --modes none --batch-size 8 --resume --output-dir results/acticl/baselines/none
for mode in random retrieve; do
  python scripts/eval_acticl_baselines.py --modes "$mode" --batch-size 24 --resume --output-dir "results/acticl/baselines/$mode"
done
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

## Script arguments

All flags for every entry point, in one place. Defaults reflect the current code; `0` for `--num-samples` means "all samples".

### prepare_data.py

| Flag | Default | Meaning |
|---|---|---|
| `--dataset` | `all` | One of `scienceqa`, `vqav2`, `flickr30k`, `cifar100`, `all` |
| `--root` | `./datasets/<name>` | Override the raw dataset root for a single dataset |
| `--out-root` | `./output` | Output directory |
| `--max-samples` | unlimited | Cap the number of samples (for smoke tests) |
| `--eval-ratio` | `0.2` | Fraction of samples reserved for evaluation |
| `--seed` | `42` | Shuffle seed for reproducible demo/eval splits |
| `--no-extract` | off | Skip extraction; read directly from an already-extracted directory |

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
| `--image-weight` | `0.7` | Image weight (0.7 image + 0.3 text, default on all datasets); image/text indices are weight-independent and cached across weights |
| `--device` | auto | Force CLIP / text-encoder device (`cpu` / `cuda`) |
| `--output-dir` | `./results/w3` | Where per-cell JSON + aggregate tables are written |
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
| `--output-dir` | `results/w3/figures` | Figure output directory |
| `--spectrum-k` | `4` | Which k to use for the task-spectrum Δ figure |

### summarize_w3.py

| Flag | Default | Meaning |
|---|---|---|
| `--result-dir` | required | `eval_k_ablation.py` output dir (holds `<ds>_*.json` + `ablation_table.json`) |
| `--output` | `<result-dir>/metrics.md` | Report path |
| `--primary-k` | `4` | k used for the flip-case analysis and the two-mode comparison column |

## License

MIT

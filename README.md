# MICL-MultiModal

A portable toolkit for **retrieval-augmented Multimodal In-Context Learning (MICL)** research. It (1) converts four public multimodal datasets into a unified JSONL schema, and (2) provides a task-aware evaluation framework for zero-shot vision–language inference on those datasets.

## What this repository provides

- `prepare_data.py` — a **self-contained** converter (no external project modules required). It extracts the raw ZIP archives once, then converts the local files into JSONL. Multi-volume archives are supported.
- `scripts/eval_zero_shot.py` — evaluation framework + **zero-shot baseline** on the four datasets. Loads the VLM once (4-bit NF4), samples a fixed number of queries per dataset with a fixed seed, scores predictions with dataset-appropriate metrics, and writes per-dataset JSON plus an aggregate baseline table.
- `scripts/rescore_flickr_cider.py` — recomputes CIDEr from saved predictions without reloading the 7B (useful when changing only the caption metric).
- `src/` — scoring and prompt modules used by the evaluator:
  - `metrics.py` — task-aware answer extraction and scoring (pure Python, unit-testable without a GPU).
  - `prompt.py` — zero-shot message construction (one image + question, real chat template).
  - `cider.py` — CIDEr caption scorer (1–4-gram TF-IDF cosine, pure Python, no Java dependency).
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

```bash
pip install pandas pyarrow pillow
```

Python 3.10+ recommended. GPU is **not** required — the script reads archives/parquet files, decodes images and writes JSONL.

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
└── output/              # generated, NOT tracked by git
    ├── scienceqa/{demos.jsonl, eval.jsonl, images/}
    ├── vqav2/{demos.jsonl, eval.jsonl, images/}
    ├── flickr30k/{demos.jsonl, eval.jsonl, images/}
    └── cifar100/{demos.jsonl, eval.jsonl, images/}
```

> **Note:** Raw datasets are large (several GB) and are **not** included in this repository. Download them from the Baidu Netdisk link above and place them under `datasets/<name>/`. The `.gitignore` excludes `datasets/` and `output/` so no large files or generated artifacts are committed.

## Usage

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

### Arguments

| Flag | Default | Meaning |
|---|---|---|
| `--dataset` | `all` | One of `scienceqa`, `vqav2`, `flickr30k`, `cifar100`, `all` |
| `--root` | `./datasets/<name>` | Override the raw dataset root for a single dataset |
| `--out-root` | `./output` | Output directory |
| `--max-samples` | unlimited | Cap the number of samples (for smoke tests) |
| `--eval-ratio` | `0.2` | Fraction of samples reserved for evaluation |
| `--seed` | `42` | Shuffle seed for reproducible demo/eval splits |
| `--no-extract` | off | Skip extraction; read directly from an already-extracted directory |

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

## Zero-shot evaluation

The evaluator consumes the W1 output layout (`<data-root>/<dataset>/{eval.jsonl,demos.jsonl,images/}`) and runs **zero-shot inference only** (no in-context demos, no retrieval). This is the first evaluation milestone; retrieval-augmented modes can be layered on later using the same scoring interface.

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

### Install

```bash
pip install torch transformers accelerate bitsandbytes qwen-vl-utils pillow numpy
```

A CUDA GPU is expected for the 7B model (4-bit NF4). Caption scoring is pure Python; no external caption scorer or CLIP model is loaded.

### Run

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

To change only the Flickr30k caption metric on an existing run (no 7B reload):

```bash
python scripts/rescore_flickr_cider.py \
  --data-root D:/path/to/output \
  --result-json D:/path/to/results/zero_shot_old/zero_shot_flickr30k.json \
  --output-dir D:/path/to/results/zero_shot_cider
```

### Arguments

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

### Outputs

For each dataset: `zero_shot_<dataset>.json` (per-sample predictions/scores plus summary), plus `baseline_table.json` and `baseline_table.md` aggregating all four. In the table, **Score** is the mean per-sample metric; for binary metrics it equals accuracy and `Correct / N` is the hit count. For CIDEr, `Correct / N` is not applicable (`—`). Raw data, model weights, and generated outputs are git-ignored.

### Baseline results

Zero-shot baseline on the four datasets. Setup: Qwen2.5-VL-7B-Instruct (4-bit NF4), 200 queries per dataset sampled with seed 42, `max_new_tokens=48`. No in-context demos and no retrieval are used. All datasets produced zero empty predictions.

| Dataset | Metric | Score | Correct / N |
|---|---|---:|---:|
| ScienceQA | normalized exact-match | 0.8700 | 174 / 200 |
| VQAv2 | normalized exact-match | 0.8150 | 163 / 200 |
| Flickr30k | CIDEr | 0.1022 | — |
| CIFAR-100 | class-token recall | 0.3900 | 73 / 200 |

Score is the mean per-sample metric. For CIFAR-100, mean token recall (0.3900) differs from the strict all-tokens-present accuracy (0.3650 = 73/200). CIFAR-100 is the hardest zero-shot case (100 fine-grained classes); this is the task where retrieval-augmented in-context learning is expected to help most. Flickr30k now uses CIDEr instead of CLIP image–text cosine: the previous 0.965 was a cosine-alignment score and is **not comparable** to the CIDEr value above.

## License

MIT

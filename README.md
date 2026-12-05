# MICL-MultiModal

A portable data-preparation utility for **retrieval-augmented Multimodal In-Context Learning (MICL)** research. It converts four public multimodal datasets into a single, unified JSONL schema that can be consumed directly by a MICL retriever and a vision–language model.

## What this repository provides

- `prepare_real_data.py` — a **self-contained** converter (no external project modules required).
- `datasets/README.md` — download links and expected on-disk layout for each source dataset.

The converter supports four datasets:

| Dataset | Task | Source |
|---|---|---|
| ScienceQA-IMG | multiple-choice science VQA | [lmms-lab/ScienceQA-IMG](https://huggingface.co/datasets/lmms-lab/ScienceQA-IMG) |
| VQAv2 | open-ended visual QA | [visualqa.org](https://visualqa.org/download.html) / [lmms-lab/VQAv2](https://huggingface.co/datasets/lmms-lab/VQAv2) |
| Flickr30k | image captioning | [BryanPlummer/flickr30k_entities](https://github.com/BryanPlummer/flickr30k_entities) / [WhereIsAI/flickr30k-v2](https://huggingface.co/datasets/WhereIsAI/flickr30k-v2) |
| CIFAR-100 | object classification | [cifar.cs.toronto.edu](https://www.cs.toronto.edu/~kriz/cifar.html) |

## Installation

```bash
pip install pandas pyarrow pillow
```

Python 3.10+ recommended. GPU is **not** required — this script only reads parquet files, resizes images and writes JSONL.

## Data layout

All paths default to being **relative to this script's directory**, so the repo is portable across machines:

```
MICL-MultiModal/
├── prepare_real_data.py
├── datasets/            # <- put raw downloads here (NOT tracked by git)
│   ├── ScienceQA-IMG/
│   ├── VQAv2/
│   ├── flickr30k/
│   └── cifar100/
└── output/              # generated, NOT tracked by git
    ├── scienceqa/{demos.jsonl, eval.jsonl, images/}
    ├── vqav2/{demos.jsonl, eval.jsonl, images/}
    ├── flickr30k/{demos.jsonl, eval.jsonl, images/}
    └── cifar100/{demos.jsonl, eval.jsonl, images/}
```

> **Note:** Raw datasets are large (several GB) and are **not** included in this repository. Download them from the links in `datasets/README.md` and place them under `datasets/<name>/`. The `.gitignore` excludes `datasets/` and `output/` so no large files or generated artifacts are committed.

## Usage

```bash
# Convert one dataset (uses ./datasets/<name> by default)
python prepare_real_data.py --dataset scienceqa

# Convert all four datasets
python prepare_real_data.py --dataset all

# Smoke test: limit to the first N samples
python prepare_real_data.py --dataset cifar100 --max-samples 32

# Custom paths (useful when raw data lives elsewhere)
python prepare_real_data.py --dataset vqav2 \
  --root /path/to/VQAv2 --out-root /path/to/output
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

## Output format

Each dataset produces `demos.jsonl` (retrieval pool) and `eval.jsonl` (evaluation set), plus an `images/` folder. Every line follows the same schema:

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

## Design notes

- **Self-contained**: utility functions (logging, JSONL I/O, directory creation) are inlined in the script; there are no imports from other project modules.
- **Parquet-first**: each dataset is read once per parquet file; images embedded in parquet are decoded and saved as PNG. Official JSON/token formats are supported as fallbacks.
- **Reproducible splits**: `demos.jsonl` / `eval.jsonl` are produced by shuffling with a fixed seed.
- **Portable paths**: defaults resolve relative to the script location; no machine-specific absolute paths are hardcoded.

## License

MIT

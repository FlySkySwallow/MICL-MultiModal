# MICL-MultiModal

A portable data-preparation utility for **retrieval-augmented Multimodal In-Context Learning (MICL)** research. It converts four public multimodal datasets into a single, unified JSONL schema that can be consumed directly by a MICL retriever and a vision–language model.

## What this repository provides

- `prepare_data.py` — a **self-contained** converter (no external project modules required). It reads the raw downloads directly, including single-volume and split ZIP archives, as well as already-extracted directories.
- `datasets/` — local directory for raw downloads (not tracked by git).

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

After downloading, place the ZIP files (or extracted directories) under `datasets/` using the layout shown below. No manual extraction is required: the script opens the archives directly, including multi-volume sets such as `VQAv2.z01 ... VQAv2.z10 + VQAv2.zip` and `Flickr30k.zip.001/.002`.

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

# Force reading an already-extracted directory instead of a ZIP
python prepare_data.py --dataset vqav2 --root /path/to/extracted --no-archive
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
| `--no-archive` | off | Ignore ZIP archives and read only extracted files |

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

## License

MIT

"""Prompt construction for zero-shot vision-language evaluation.

A zero-shot prompt has no in-context demos: it contains exactly one image
(the query) followed by the question. The real chat template is applied at
the call site with ``add_generation_prompt=True``.
"""

from __future__ import annotations

from typing import Any


# Short-answer instruction is essential for VQAv2: without it the model
# produces full descriptive sentences ("The brown thing in the picture
# appears to be ...") while the references are short phrases ("pepper"),
# making exact-match score 0 even when the answer is semantically present.
_TASK_INSTRUCTION = {
    "vqav2": "Answer with a short phrase (a few words only).",
    "cifar100": "Answer with the object class name only.",
    "scienceqa": "Answer with the option text only.",
    "flickr30k": "Describe the image in one sentence.",
}


def build_zero_shot_messages(record: dict[str, Any], dataset: str = "") -> list[dict[str, Any]]:
    """Build the Qwen2.5-VL user message for a single query image.

    ``record['image_abs']`` must be an absolute/accessible image path;
    ``record['question']`` is the task question (choices already appended
    for multiple-choice datasets by prepare_data.py). ``dataset`` selects
    the short-answer instruction that keeps predictions comparable to the
    references.
    """
    question = str(record.get("question", "")).strip()
    instruction = _TASK_INSTRUCTION.get(dataset, "")
    prompt = f"{question}\n{instruction}\nAnswer:" if instruction else f"{question}\nAnswer:"
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": record["image_abs"]},
                {"type": "text", "text": prompt},
            ],
        }
    ]

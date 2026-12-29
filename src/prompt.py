"""Prompt construction for zero-shot and retrieval-augmented (MICL) evaluation.

Zero-shot: exactly one image (the query) followed by the question.
MICL: k demonstration (image, question, answer) triples followed by the query
image/question. The real chat template is applied at the call site with
``add_generation_prompt=True``.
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


def build_icl_messages(
    record: dict[str, Any],
    demos: list[dict[str, Any]],
    dataset: str = "",
) -> list[dict[str, Any]]:
    """Build a multi-image Qwen2.5-VL user message with k demos + the query.

    Each demo is an (image, question, answer) triple rendered as a short
    exemplar block; the query image and question come last. This mirrors the
    standard MICL layout: k demonstration images then 1 query image.

    ``demos[i]['image_abs']`` and ``record['image_abs']`` must be accessible
    paths. Returns a single user turn; the chat template is applied by caller.
    """
    instruction = _TASK_INSTRUCTION.get(dataset, "")
    parts: list[dict[str, Any]] = []

    for i, demo in enumerate(demos, 1):
        q = str(demo.get("question", "")).strip()
        a = str(demo.get("answer", "")).strip()
        parts.append({"type": "text", "text": f"Example {i}:"})
        parts.append({"type": "image", "image": demo["image_abs"]})
        ex_text = f"Question: {q}\nAnswer: {a}"
        demo_instruction = _TASK_INSTRUCTION.get(demo.get("dataset", dataset), "")
        if demo_instruction:
            ex_text += f"\n({demo_instruction})"
        parts.append({"type": "text", "text": ex_text})

    # Query block: image first, then its question + answer prompt (same shape
    # as a zero-shot query). The query image is the last image in the message.
    parts.append({"type": "text", "text": "Now answer the new question."})
    parts.append({"type": "image", "image": record["image_abs"]})
    query_q = str(record.get("question", "")).strip()
    prompt = query_q
    if instruction:
        prompt += f"\n{instruction}"
    prompt += "\nAnswer:"
    parts.append({"type": "text", "text": prompt})

    return [{"role": "user", "content": parts}]

"""Serve the ActICL demo locally. Inference is opt-in and loaded on first use."""

from __future__ import annotations

import argparse
import base64
import binascii
import io
import json
import logging
import re
from contextlib import contextmanager
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from PIL import Image, ImageOps, UnidentifiedImageError

from demo.datasets import DATASETS, DatasetDemo, DatasetError
from demo.results import MODES, load_results

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CHECKPOINT = ROOT / "data/hf_cache/Qwen2.5-VL-7B-Instruct"
ADAPTER = ROOT / "checkpoints/acticl-rl-recovered/progress/step-000889"
IMAGE_BYTES = 4 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
HISTORY_MESSAGES = 9
REQUEST_BYTES = 28 * 1024 * 1024
VISUAL_PIXELS = 512 * 28**2
PROMPT_TOKENS = 6144
ANSWER_TOKENS = 384
IMAGE_HEADER = re.compile(r"data:image/(png|jpeg|webp);base64")
STATIC = {
    "/": (HERE / "index.html", "text/html; charset=utf-8"),
    "/datasets": (HERE / "datasets.html", "text/html; charset=utf-8"),
    "/results": (HERE / "results.html", "text/html; charset=utf-8"),
    "/static/styles.css": (HERE / "static/styles.css", "text/css; charset=utf-8"),
    "/static/datasets.css": (HERE / "static/datasets.css", "text/css; charset=utf-8"),
    "/static/results.css": (HERE / "static/results.css", "text/css; charset=utf-8"),
    "/static/common.js": (HERE / "static/common.js", "text/javascript; charset=utf-8"),
    "/static/app.js": (HERE / "static/app.js", "text/javascript; charset=utf-8"),
    "/static/datasets.js": (HERE / "static/datasets.js", "text/javascript; charset=utf-8"),
    "/static/results.js": (HERE / "static/results.js", "text/javascript; charset=utf-8"),
    "/static/vendor/html2canvas-1.4.1.min.js": (
        HERE / "static/vendor/html2canvas-1.4.1.min.js", "text/javascript; charset=utf-8",
    ),
    "/static/vendor/html2canvas-LICENSE.txt": (
        HERE / "static/vendor/html2canvas-LICENSE.txt", "text/plain; charset=utf-8",
    ),
    "/assets/example.png": (ROOT / "output/flickr30k/images/f30k_15325.png", "image/png"),
}
LOG = logging.getLogger("demo")


class RequestError(ValueError):
    """An actionable error that can be shown in the interface."""


def decode_image(data: str) -> Image.Image:
    if not isinstance(data, str):
        raise RequestError("图片格式有误。")
    header, _, encoded = data.partition(",")
    match = IMAGE_HEADER.fullmatch(header)
    if not match or not encoded:
        raise RequestError("请选择 PNG、JPG 或 WebP 图片。")
    if len(encoded) > 4 * ((IMAGE_BYTES + 2) // 3):
        raise RequestError("图片需小于或等于 4 MB。")
    try:
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) > IMAGE_BYTES:
            raise RequestError("图片需小于或等于 4 MB。")
        with Image.open(io.BytesIO(raw)) as image:
            if image.format != match[1].upper():
                raise RequestError("图片实际格式与文件类型不符。")
            if image.width * image.height > MAX_IMAGE_PIXELS or max(image.size) > 200 * min(image.size):
                raise RequestError("图片尺寸过大或比例过于狭长，请缩放或裁剪后再试。")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (binascii.Error, UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise RequestError("图片无法读取，请换一张再试。") from exc


def build_messages(payload: object) -> list[dict]:
    """Validate the browser transcript and build Qwen text and image messages."""
    turns = payload.get("messages") if isinstance(payload, dict) else None
    if not isinstance(turns, list) or not 1 <= len(turns) <= HISTORY_MESSAGES or len(turns) % 2 == 0:
        raise RequestError("对话需要以一条新问题结尾。")
    messages = []
    for index, turn in enumerate(turns):
        role = "assistant" if index % 2 else "user"
        if not isinstance(turn, dict) or turn.get("role") != role or not isinstance(turn.get("text"), str):
            raise RequestError("对话顺序或内容有误，请重新发送。")
        text = turn["text"].strip()
        if len(text) > (3000 if role == "user" else 8000):
            raise RequestError("消息太长，请精简后重试。")
        content = []
        if turn.get("image") is not None:
            if role != "user":
                raise RequestError("图片需要附在用户问题中。")
            content.append({"type": "image", "image": decode_image(turn["image"]), "max_pixels": VISUAL_PIXELS})
        if not text and not content:
            raise RequestError("请输入问题或上传图片。")
        content.append({"type": "text", "text": text or "请描述这张图片。"})
        messages.append({"role": role, "content": content})
    return messages


class LocalModel:
    """Reuse the project's Qwen backend on one explicitly selected GPU."""

    def __init__(self, checkpoint: Path, gpu: int, adapter: Path = ADAPTER) -> None:
        self.checkpoint = checkpoint
        self.gpu = gpu
        self.adapter = adapter
        self.backend = None
        self.adapter_loaded = False
        self.lock = Lock()

    @contextmanager
    def session(self, *, use_adapter: bool = False):
        # Preview requests never construct a LocalModel or import torch.
        import torch

        with self.lock:
            if self.backend is None and not 0 <= self.gpu < torch.cuda.device_count():
                raise RuntimeError(f"GPU {self.gpu} is outside the visible CUDA devices")
            with torch.cuda.device(self.gpu):
                if self.backend is None:
                    from scripts.eval_k_ablation import load_vlm
                    from src.acticl.rollout import QwenBackend

                    model, processor = load_vlm(str(self.checkpoint), device_map={"": self.gpu})
                    self.backend = QwenBackend(processor, model)
                if use_adapter and not self.adapter_loaded:
                    from peft import PeftModel

                    self.backend.model = PeftModel.from_pretrained(self.backend.model, self.adapter).eval()
                    self.adapter_loaded = True
                if self.adapter_loaded and not use_adapter:
                    with self.backend.model.disable_adapter():
                        yield self.backend
                else:
                    yield self.backend

    def __call__(self, messages: list[dict]) -> str:
        with self.session() as backend:
            batch, input_tokens = backend.prepare(messages)
            if input_tokens > PROMPT_TOKENS:
                raise RequestError("对话上下文太长。请缩短问题，或开启新对话后重试。")
            answer, _ = backend.generate(batch, ANSWER_TOKENS)
            if not answer:
                raise RuntimeError("The model returned an empty answer")
            return answer


class DemoHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, datasets: DatasetDemo, answerer: LocalModel | None = None, **kwargs) -> None:
        self.datasets = datasets
        self.answerer = answerer
        super().__init__(*args, **kwargs)

    @property
    def mode(self) -> str:
        return "live" if self.answerer is not None else "preview"

    def send_content(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status: int, payload: dict) -> None:
        self.send_content(status, json.dumps(payload, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        route = url.path
        if route == "/api/status":
            self.send_json(HTTPStatus.OK, {"mode": self.mode})
            return
        if route == "/api/results":
            try:
                result = load_results()
            except (OSError, ValueError, KeyError, TypeError):
                LOG.exception("Evaluation summaries unavailable")
                self.send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "评测汇总暂不可用，请刷新后重试。"})
            else:
                self.send_json(HTTPStatus.OK, result)
            return
        if route in ("/api/dataset-sample", "/api/dataset-image"):
            params = parse_qs(url.query)
            try:
                if route == "/api/dataset-sample":
                    self.send_json(HTTPStatus.OK, self.datasets.sample(
                        params.get("dataset", [""])[0], params.get("exclude", [""])[0],
                    ))
                else:
                    image = self.datasets.image(params.get("id", [""])[0])
                    if image is None:
                        self.send_error(HTTPStatus.NOT_FOUND)
                    else:
                        self.send_content(HTTPStatus.OK, image.read_bytes(), "image/png")
            except DatasetError as exc:
                self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except OSError:
                LOG.exception("Dataset assets unavailable")
                self.send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "留出数据暂不可用，请检查本地数据。"})
            return
        entry = STATIC.get(route)
        if entry is None or not entry[0].is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        path, content_type = entry
        self.send_content(HTTPStatus.OK, path.read_bytes(), content_type)

    def do_POST(self) -> None:
        route = urlsplit(self.path).path
        if route not in ("/api/chat", "/api/dataset-answer"):
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "接口不存在。"})
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "请求内容须为 JSON。"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length > REQUEST_BYTES:
            self.send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "对话里的图片太大，请开启新对话后重试。"})
            return
        if length <= 0:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "请求内容为空。"})
            return

        try:
            payload = json.loads(self.rfile.read(length))
            if route == "/api/dataset-answer":
                result = self.datasets.answer(payload, self.answerer)
            else:
                messages = build_messages(payload)
                if self.answerer is None:
                    has_image = any(part["type"] == "image" for part in messages[-1]["content"])
                    received = "图片和问题已收到。" if has_image else "问题已收到。"
                    reply = received + "\n\n当前为预览模式。这条回复用于验证页面交互，尚未执行模型推理。"
                else:
                    reply = self.answerer(messages)
                result = {"mode": self.mode, "reply": reply}
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "请求内容无法读取。"})
        except (RequestError, DatasetError) as exc:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception:
            LOG.exception("Chat request failed")
            self.send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "推理服务暂不可用，请查看服务器日志后重试。"})
        else:
            self.send_json(HTTPStatus.OK, result)


def make_server(port: int, answerer: LocalModel | None = None) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), partial(DemoHandler, datasets=DatasetDemo(), answerer=answerer))


def check_demo(answerer: LocalModel | None) -> None:
    for path, _ in STATIC.values():
        if not path.is_file():
            raise FileNotFoundError(f"缺少页面资源 {path.relative_to(ROOT)}")
    datasets = DatasetDemo()
    data = load_results()
    if data["queries"] != len(datasets.questions) or data["queries"] is None:
        raise ValueError("主评测汇总与留出数据覆盖不一致")
    reports = [*data["models"].values(), *(run["modes"] for run in data["ablations"].values())]
    if any(set(report.get(mode, {})) != set(DATASETS) for report in reports for mode in MODES):
        raise ValueError("主评测或消融汇总缺少数据集或选例设置")

    for dataset in DATASETS:
        ids = datasets.question_ids[dataset]
        if not ids or datasets.image(ids[0]) is None:
            raise ValueError(f"{dataset} 缺少留出题或配图")
        for strategy, count in (("adaptive", None), ("fixed", 4), ("none", 0), ("random", 4), ("retrieve", 4)):
            payload = {"query_id": ids[0], "strategy": strategy, "count": count}
            if datasets.answer(payload)["source"] != "replay":
                raise ValueError(f"{dataset} 缺少 {strategy} 的离线回放记录")

    if answerer is not None:
        for package in ("torch", "torchvision", "transformers", "accelerate", "bitsandbytes", "qwen_vl_utils", "peft"):
            if find_spec(package) is None:
                raise ValueError(f"真实推理缺少 Python 模块 {package}")
        index = answerer.checkpoint / "model.safetensors.index.json"
        weights = {"model.safetensors"}
        if index.is_file():
            weights = set(json.loads(index.read_text())["weight_map"].values())
        model_files = [answerer.checkpoint / name for name in sorted(weights | {"config.json"})]
        for path in (*model_files, answerer.adapter / "adapter_model.safetensors"):
            if not path.is_file():
                raise FileNotFoundError(f"缺少本地模型文件 {path}")
        from scripts.build_acticl_data import CLIP_PATH
        from src.acticl.similarity import clip_fingerprint

        if clip_fingerprint(CLIP_PATH) != datasets.bank_metadata["clip_model_sha256"]:
            raise ValueError("本地 CLIP 与冻结候选库使用的模型不一致")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--adapter", type=Path, default=ADAPTER, help="Joint RL adapter for ActICL dataset questions")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mode", choices=("mock", "live"), default="mock", help="Answering mode, defaults to mock")
    mode.add_argument("--enable-model", dest="mode", action="store_const", const="live", help="Alias for --mode live")
    parser.add_argument("--gpu", type=int, help="Explicit index among the visible CUDA devices")
    parser.add_argument("--check", action="store_true", help="Check the delivered demo files without starting inference")
    args = parser.parse_args()
    if args.mode == "live" and (args.gpu is None or args.gpu < 0 or not args.checkpoint.is_dir()):
        parser.error("--mode live requires a nonnegative --gpu and an existing local checkpoint")
    if args.mode == "live" and not (args.adapter / "adapter_config.json").is_file():
        parser.error("--mode live requires an existing local ActICL adapter")
    if args.gpu is not None and args.mode != "live":
        parser.error("--gpu requires --mode live")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    answerer = LocalModel(args.checkpoint.resolve(), args.gpu, args.adapter.resolve()) if args.mode == "live" else None
    if args.check:
        try:
            check_demo(answerer)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.exit(1, f"Demo 检查失败。{exc}\n")
        print("Demo 检查通过。页面资源、四个数据集的抽题与回放、主评测和消融汇总均可读取。")
        if answerer is not None:
            print("真实模式所需的本地依赖和模型文件检查通过。")
        return
    with make_server(args.port, answerer) as server:
        print(f"ActICL demo ({'live' if answerer else 'preview'}) at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

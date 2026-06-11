#!/usr/bin/env python3
"""Run numind/NuExtract3 locally with the official Transformers interface."""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault(
    "HF_HOME",
    str(Path(__file__).resolve().parent / ".cache" / "huggingface"),
)

import fitz
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "numind/NuExtract3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run NuExtract3 locally using its original Transformers model."
    )
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument(
        "--refresh-model",
        action="store_true",
        help="Check Hugging Face for a newer model revision instead of using only the cache.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "mps", "cuda", "cpu"),
        default="auto",
        help="Inference device. auto prefers CUDA, then Apple MPS, then CPU.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=4096,
        help="Maximum generated tokens.",
    )
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Enable reasoning mode for difficult documents.",
    )
    parser.add_argument(
        "--show-reasoning",
        action="store_true",
        help="Print the reasoning trace when thinking mode is enabled.",
    )
    parser.add_argument(
        "--pdf-dpi",
        type=int,
        default=150,
        help="PDF rendering resolution.",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=10,
        help="Maximum PDF pages to load in one request.",
    )
    parser.add_argument(
        "--max-image-pixels",
        type=int,
        default=1_500_000,
        help="Downscale each page/image above this pixel count to limit MPS memory.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    extract = subparsers.add_parser("extract", help="Extract structured JSON.")
    add_input_arguments(extract)
    extract.add_argument(
        "--template",
        required=True,
        type=Path,
        help="Path to a NuExtract JSON template.",
    )
    extract.add_argument(
        "--instructions",
        help="Optional extraction instructions.",
    )

    markdown = subparsers.add_parser(
        "markdown", help="Convert an image or PDF to Markdown."
    )
    markdown.add_argument("file", type=Path)

    template = subparsers.add_parser(
        "template", help="Generate an extraction template."
    )
    add_input_arguments(template)

    return parser.parse_args()


def add_input_arguments(parser: argparse.ArgumentParser) -> None:
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Literal document text.")
    source.add_argument("--text-file", type=Path, help="UTF-8 document text file.")
    source.add_argument("--file", type=Path, help="Image or PDF document.")


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def choose_dtype(device: str) -> torch.dtype:
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device == "mps":
        return torch.bfloat16
    return torch.float32


def cached_model_available(model_id: str) -> bool:
    if Path(model_id).exists():
        return True

    cache_name = f"models--{model_id.replace('/', '--')}"
    snapshots = Path(os.environ["HF_HOME"]) / "hub" / cache_name / "snapshots"
    return any(
        (snapshot / "config.json").is_file()
        and (snapshot / "model.safetensors").is_file()
        for snapshot in snapshots.glob("*")
    )


def load_model(
    model_id: str,
    device: str,
    refresh_model: bool,
) -> tuple[Any, Any]:
    dtype = choose_dtype(device)
    local_files_only = cached_model_available(model_id) and not refresh_model
    print(
        f"Loading {model_id} on {device} ({str(dtype).removeprefix('torch.')})...",
        file=sys.stderr,
    )
    if local_files_only:
        print("Using cached model files without contacting Hugging Face.", file=sys.stderr)
    processor = AutoProcessor.from_pretrained(
        model_id,
        local_files_only=local_files_only,
        trust_remote_code=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=dtype,
        device_map=device,
        local_files_only=local_files_only,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).eval()
    return processor, model


def resize_for_inference(image: Image.Image, max_pixels: int) -> Image.Image:
    image = image.convert("RGB")
    pixel_count = image.width * image.height
    if pixel_count <= max_pixels:
        return image

    scale = (max_pixels / pixel_count) ** 0.5
    size = (
        max(1, round(image.width * scale)),
        max(1, round(image.height * scale)),
    )
    print(
        f"Downscaling image from {image.width}x{image.height} "
        f"to {size[0]}x{size[1]} for memory.",
        file=sys.stderr,
    )
    return image.resize(size, Image.Resampling.LANCZOS)


def render_pdf(
    path: Path,
    dpi: int,
    max_pages: int,
    max_image_pixels: int,
) -> list[Image.Image]:
    images: list[Image.Image] = []
    with fitz.open(path) as document:
        if len(document) > max_pages:
            raise ValueError(
                f"{path} has {len(document)} pages; --max-pages is {max_pages}. "
                "Split the PDF or raise the limit."
            )
        for page in document:
            pixmap = page.get_pixmap(dpi=dpi, alpha=False)
            with Image.open(io.BytesIO(pixmap.tobytes("png"))) as image:
                images.append(resize_for_inference(image, max_image_pixels))
    return images


def load_file_content(
    path: Path,
    dpi: int,
    max_pages: int,
    max_image_pixels: int,
) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".pdf":
        images = render_pdf(path, dpi, max_pages, max_image_pixels)
    else:
        with Image.open(path) as image:
            images = [resize_for_inference(image, max_image_pixels)]
    return [{"type": "image", "image": image} for image in images]


def input_content(args: argparse.Namespace) -> list[dict[str, Any]]:
    if getattr(args, "text", None) is not None:
        return [{"type": "text", "text": args.text}]
    if getattr(args, "text_file", None) is not None:
        text = args.text_file.read_text(encoding="utf-8")
        return [{"type": "text", "text": text}]
    return load_file_content(
        args.file,
        args.pdf_dpi,
        args.max_pages,
        args.max_image_pixels,
    )


def run_model(
    processor: Any,
    model: Any,
    messages: list[dict[str, Any]],
    max_new_tokens: int,
    **chat_template_kwargs: Any,
) -> str:
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        **chat_template_kwargs,
    ).to(model.device)

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    generated_ids = generated_ids[:, inputs.input_ids.shape[1] :]
    return processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()


def strip_reasoning(result: str) -> str:
    if "</think>" in result:
        return result.split("</think>", 1)[1].strip()
    return result


def main() -> int:
    args = parse_args()
    device = choose_device(args.device)

    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is not available in this PyTorch installation.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    if args.command == "markdown":
        content = load_file_content(
            args.file,
            args.pdf_dpi,
            args.max_pages,
            args.max_image_pixels,
        )
        chat_kwargs = {
            "mode": "markdown",
            "enable_thinking": args.thinking,
        }
    elif args.command == "template":
        content = input_content(args)
        chat_kwargs = {"mode": "template-generation"}
    else:
        content = input_content(args)
        raw_template = args.template.read_text(encoding="utf-8")
        template = json.dumps(
            json.loads(raw_template),
            indent=2,
            ensure_ascii=False,
        )
        chat_kwargs = {
            "template": template,
            "enable_thinking": args.thinking,
        }
        if args.instructions:
            chat_kwargs["instructions"] = args.instructions

    processor, model = load_model(args.model, device, args.refresh_model)
    messages = [{"role": "user", "content": content}]
    result = run_model(
        processor,
        model,
        messages,
        args.max_new_tokens,
        **chat_kwargs,
    )
    print(result if args.show_reasoning else strip_reasoning(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

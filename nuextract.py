#!/usr/bin/env python3
"""Run numind/NuExtract3 locally with Transformers or MLX-VLM."""

from __future__ import annotations

import argparse
import io
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("PYTORCH_MPS_PREFER_METAL", "1")
os.environ.setdefault(
    "HF_HOME",
    str(Path(__file__).resolve().parent / ".cache" / "huggingface"),
)

import fitz
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, TextStreamer

MODEL_ID = "numind/NuExtract3"
MLX_MODEL_IDS = {
    4: "numind/NuExtract3-mlx-4bits",
    8: "numind/NuExtract3-mlx-8bits",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run NuExtract3 locally using Transformers or MLX-VLM."
    )
    parser.add_argument(
        "--backend",
        choices=("transformers", "mlx"),
        default="transformers",
        help="Inference backend. Transformers remains the default.",
    )
    parser.add_argument(
        "--model",
        help=(
            f"Model path or Hugging Face ID. Defaults to {MODEL_ID} for Transformers "
            "and the matching official NuExtract3 MLX checkpoint for MLX."
        ),
    )
    parser.add_argument(
        "--mlx-bits",
        type=int,
        choices=tuple(MLX_MODEL_IDS),
        default=4,
        help="Official MLX checkpoint quantization. Defaults to 4-bit.",
    )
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
        "--no-stream",
        action="store_true",
        help="Wait for generation to finish before printing output.",
    )
    parser.add_argument(
        "--no-stats",
        action="store_true",
        help="Do not print performance and memory diagnostics to stderr.",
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
    return cached_model_snapshot(model_id) is not None


def cached_model_snapshot(model_id: str) -> Path | None:
    model_path = Path(model_id)
    if model_path.exists():
        return model_path

    cache_name = f"models--{model_id.replace('/', '--')}"
    cache_root = Path(os.environ["HF_HOME"]) / "hub" / cache_name
    snapshots = cache_root / "snapshots"
    candidates: list[Path] = []
    main_ref = cache_root / "refs" / "main"
    if main_ref.is_file():
        candidates.append(snapshots / main_ref.read_text(encoding="utf-8").strip())
    candidates.extend(
        sorted(
            snapshots.glob("*"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
    )
    for snapshot in candidates:
        if (snapshot / "config.json").is_file() and any(
            snapshot.glob("*.safetensors")
        ):
            return snapshot
    return None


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


def load_mlx_model(
    model_id: str,
    refresh_model: bool,
) -> tuple[Any, Any]:
    try:
        import mlx.core as mx
        from mlx_vlm import load as mlx_load
    except (ImportError, RuntimeError) as error:
        raise RuntimeError(
            "The MLX backend requires Apple Silicon with Metal and the mlx-vlm "
            "dependency. Run `uv sync` on the Mac, outside a virtualized session."
        ) from error

    snapshot = cached_model_snapshot(model_id)
    source = model_id
    if snapshot is not None and not refresh_model:
        source = str(snapshot)
        print("Using cached model files without contacting Hugging Face.", file=sys.stderr)

    print(f"Loading {model_id} with MLX...", file=sys.stderr)
    load_kwargs = {"force_download": True} if refresh_model else {}
    model, processor = mlx_load(source, **load_kwargs)
    mx.synchronize()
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


def synchronize(device: torch.device | str) -> None:
    if str(device).startswith("mps"):
        torch.mps.synchronize()
    elif str(device).startswith("cuda"):
        torch.cuda.synchronize()


def bytes_to_gib(value: int) -> str:
    return f"{value / (1024**3):.2f} GiB"


def process_rss_bytes() -> int:
    # ru_maxrss is bytes on macOS and KiB on Linux.
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def input_summary(content: list[dict[str, Any]]) -> str:
    images = [
        item["image"]
        for item in content
        if item.get("type") == "image" and isinstance(item.get("image"), Image.Image)
    ]
    text_chars = sum(
        len(str(item.get("text", "")))
        for item in content
        if item.get("type") == "text"
    )
    image_sizes = ", ".join(f"{image.width}x{image.height}" for image in images)
    details = [f"images={len(images)}", f"text_chars={text_chars}"]
    if image_sizes:
        details.append(f"image_sizes={image_sizes}")
    return " ".join(details)


def mps_memory_summary() -> str | None:
    if not torch.backends.mps.is_available():
        return None
    return " ".join(
        [
            f"tensor={bytes_to_gib(torch.mps.current_allocated_memory())}",
            f"driver={bytes_to_gib(torch.mps.driver_allocated_memory())}",
            f"recommended={bytes_to_gib(torch.mps.recommended_max_memory())}",
        ]
    )


class TimedTextStreamer(TextStreamer):
    def __init__(
        self,
        tokenizer: Any,
        *,
        device: torch.device | str,
        enabled: bool,
    ) -> None:
        super().__init__(
            tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        self.device = device
        self.enabled = enabled
        self.first_token_at: float | None = None

    def put(self, value: torch.Tensor) -> None:
        is_prompt = self.skip_prompt and self.next_tokens_are_prompt
        if not is_prompt and self.first_token_at is None:
            synchronize(self.device)
            self.first_token_at = time.perf_counter()
        super().put(value)

    def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
        if self.enabled:
            print(text, end="\n" if stream_end else "", flush=True)


def run_model(
    processor: Any,
    model: Any,
    messages: list[dict[str, Any]],
    max_new_tokens: int,
    stream: bool,
    **chat_template_kwargs: Any,
) -> tuple[str, dict[str, float | int]]:
    tokenize_started = time.perf_counter()
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        **chat_template_kwargs,
    ).to(model.device)
    synchronize(model.device)
    tokenize_seconds = time.perf_counter() - tokenize_started
    prompt_tokens = inputs.input_ids.shape[1]

    generation_started = time.perf_counter()
    streamer = TimedTextStreamer(
        processor.tokenizer,
        device=model.device,
        enabled=stream,
    )
    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            streamer=streamer,
        )
    synchronize(model.device)
    generation_finished = time.perf_counter()

    generated_ids = generated_ids[:, inputs.input_ids.shape[1] :]
    result = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()
    generated_tokens = generated_ids.shape[1]
    generation_seconds = generation_finished - generation_started
    first_token_seconds = (
        streamer.first_token_at - generation_started
        if streamer.first_token_at is not None
        else generation_seconds
    )
    decode_seconds = max(
        generation_finished - (streamer.first_token_at or generation_started),
        0.0,
    )
    decode_token_count = max(generated_tokens - 1, 0)
    metrics: dict[str, float | int] = {
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "tokenize_seconds": tokenize_seconds,
        "generation_seconds": generation_seconds,
        "first_token_seconds": first_token_seconds,
        "decode_seconds": decode_seconds,
        "generation_tokens_per_second": (
            generated_tokens / generation_seconds if generation_seconds else 0.0
        ),
        "decode_tokens_per_second": (
            decode_token_count / decode_seconds if decode_seconds else 0.0
        ),
    }
    return result, metrics


def run_mlx_model(
    processor: Any,
    model: Any,
    messages: list[dict[str, Any]],
    content: list[dict[str, Any]],
    max_new_tokens: int,
    stream: bool,
    **chat_template_kwargs: Any,
) -> tuple[str, dict[str, float | int]]:
    import mlx.core as mx
    from mlx_vlm import apply_chat_template, stream_generate

    images = [
        item["image"]
        for item in content
        if item.get("type") == "image" and isinstance(item.get("image"), Image.Image)
    ]
    prompt_started = time.perf_counter()
    prompt = apply_chat_template(
        processor,
        model.config,
        messages,
        num_images=len(images),
        **chat_template_kwargs,
    )
    prompt_seconds = time.perf_counter() - prompt_started

    generation_started = time.perf_counter()
    first_token_at: float | None = None
    pieces: list[str] = []
    last_response: Any = None
    for response in stream_generate(
        model,
        processor,
        prompt,
        image=images or None,
        max_tokens=max_new_tokens,
        temperature=0.0,
        skip_special_tokens=True,
    ):
        if first_token_at is None and response.generation_tokens:
            mx.synchronize()
            first_token_at = time.perf_counter()
        pieces.append(response.text)
        if stream and response.text:
            print(response.text, end="", flush=True)
        last_response = response
    mx.synchronize()
    generation_finished = time.perf_counter()
    if stream:
        print()

    result = "".join(pieces).strip()
    generation_seconds = generation_finished - generation_started
    generated_tokens = (
        int(last_response.generation_tokens) if last_response is not None else 0
    )
    prompt_tokens = int(last_response.prompt_tokens) if last_response is not None else 0
    first_token_seconds = (
        first_token_at - generation_started
        if first_token_at is not None
        else generation_seconds
    )
    decode_seconds = max(
        generation_finished - (first_token_at or generation_started),
        0.0,
    )
    decode_token_count = max(generated_tokens - 1, 0)
    metrics: dict[str, float | int] = {
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "tokenize_seconds": prompt_seconds,
        "generation_seconds": generation_seconds,
        "first_token_seconds": first_token_seconds,
        "decode_seconds": decode_seconds,
        "generation_tokens_per_second": (
            generated_tokens / generation_seconds if generation_seconds else 0.0
        ),
        "decode_tokens_per_second": (
            decode_token_count / decode_seconds if decode_seconds else 0.0
        ),
        "prompt_tokens_per_second": (
            float(last_response.prompt_tps) if last_response is not None else 0.0
        ),
        "backend_generation_tokens_per_second": (
            float(last_response.generation_tps) if last_response is not None else 0.0
        ),
        "peak_memory_gb": (
            float(last_response.peak_memory) if last_response is not None else 0.0
        ),
    }
    return result, metrics


def print_stats(
    *,
    device: str,
    dtype: torch.dtype,
    content: list[dict[str, Any]],
    load_seconds: float,
    prepare_seconds: float,
    total_seconds: float,
    metrics: dict[str, float | int],
) -> None:
    env = {
        "fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0"),
        "fast_math": os.environ.get("PYTORCH_MPS_FAST_MATH", "0"),
        "prefer_metal": os.environ.get("PYTORCH_MPS_PREFER_METAL", "0"),
    }
    print(
        "[stats] runtime "
        f"device={device} dtype={str(dtype).removeprefix('torch.')} "
        f"fallback={env['fallback']} fast_math={env['fast_math']} "
        f"prefer_metal={env['prefer_metal']}",
        file=sys.stderr,
    )
    print(f"[stats] input {input_summary(content)}", file=sys.stderr)
    print(
        "[stats] tokens "
        f"prompt={metrics['prompt_tokens']} generated={metrics['generated_tokens']}",
        file=sys.stderr,
    )
    print(
        "[stats] timing "
        f"prepare={prepare_seconds:.3f}s load={load_seconds:.3f}s "
        f"tokenize={metrics['tokenize_seconds']:.3f}s "
        f"first_token={metrics['first_token_seconds']:.3f}s "
        f"generation={metrics['generation_seconds']:.3f}s "
        f"total={total_seconds:.3f}s",
        file=sys.stderr,
    )
    print(
        "[stats] throughput "
        f"overall={metrics['generation_tokens_per_second']:.2f} tok/s "
        f"decode={metrics['decode_tokens_per_second']:.2f} tok/s",
        file=sys.stderr,
    )
    memory = mps_memory_summary()
    if memory:
        print(
            f"[stats] memory {memory} process_peak={bytes_to_gib(process_rss_bytes())}",
            file=sys.stderr,
        )


def print_mlx_stats(
    *,
    model_id: str,
    quantization: str,
    content: list[dict[str, Any]],
    load_seconds: float,
    prepare_seconds: float,
    total_seconds: float,
    metrics: dict[str, float | int],
) -> None:
    print(
        f"[stats] runtime backend=mlx device=metal model={model_id} "
        f"quantization={quantization}",
        file=sys.stderr,
    )
    print(f"[stats] input {input_summary(content)}", file=sys.stderr)
    print(
        "[stats] tokens "
        f"prompt={metrics['prompt_tokens']} generated={metrics['generated_tokens']}",
        file=sys.stderr,
    )
    print(
        "[stats] timing "
        f"prepare={prepare_seconds:.3f}s load={load_seconds:.3f}s "
        f"prompt_format={metrics['tokenize_seconds']:.3f}s "
        f"first_token={metrics['first_token_seconds']:.3f}s "
        f"generation={metrics['generation_seconds']:.3f}s "
        f"total={total_seconds:.3f}s",
        file=sys.stderr,
    )
    print(
        "[stats] throughput "
        f"overall={metrics['generation_tokens_per_second']:.2f} tok/s "
        f"decode={metrics['decode_tokens_per_second']:.2f} tok/s "
        f"mlx_prefill={metrics['prompt_tokens_per_second']:.2f} tok/s "
        f"mlx_decode={metrics['backend_generation_tokens_per_second']:.2f} tok/s",
        file=sys.stderr,
    )
    print(
        "[stats] memory "
        f"mlx_peak={metrics['peak_memory_gb']:.2f} GB "
        f"process_peak={bytes_to_gib(process_rss_bytes())}",
        file=sys.stderr,
    )


def strip_reasoning(result: str) -> str:
    if "</think>" in result:
        return result.split("</think>", 1)[1].strip()
    return result


def mlx_quantization_summary(model: Any) -> str:
    config = getattr(model, "config", None)
    quantization = getattr(config, "quantization", None)
    if not isinstance(quantization, dict):
        return "none"

    bits = quantization.get("bits")
    mode = quantization.get("mode")
    group_size = quantization.get("group_size")
    details = []
    if bits is not None:
        details.append(f"{bits}bit")
    if mode:
        details.append(str(mode))
    if group_size is not None:
        details.append(f"group{group_size}")
    return ",".join(details) or "configured"


def main() -> int:
    total_started = time.perf_counter()
    args = parse_args()
    model_id = args.model or (
        MLX_MODEL_IDS[args.mlx_bits] if args.backend == "mlx" else MODEL_ID
    )
    device = "mps" if args.backend == "mlx" else choose_device(args.device)

    if args.backend == "mlx" and args.device not in ("auto", "mps"):
        raise ValueError("The MLX backend only supports Apple Metal; use --device auto.")
    if (
        args.backend == "transformers"
        and device == "mps"
        and not torch.backends.mps.is_available()
    ):
        raise RuntimeError("Apple MPS is not available in this PyTorch installation.")
    if (
        args.backend == "transformers"
        and device == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError("CUDA is not available.")

    prepare_started = time.perf_counter()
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

    prepare_seconds = time.perf_counter() - prepare_started
    load_started = time.perf_counter()
    if args.backend == "mlx":
        processor, model = load_mlx_model(model_id, args.refresh_model)
    else:
        processor, model = load_model(model_id, device, args.refresh_model)
        synchronize(model.device)
    load_seconds = time.perf_counter() - load_started
    messages = [{"role": "user", "content": content}]
    stream = not args.no_stream and (not args.thinking or args.show_reasoning)
    if not args.no_stream and not stream:
        print(
            "Streaming is disabled to avoid displaying hidden reasoning. "
            "Use --show-reasoning to stream it.",
            file=sys.stderr,
        )
    if args.backend == "mlx":
        result, metrics = run_mlx_model(
            processor,
            model,
            messages,
            content,
            args.max_new_tokens,
            stream,
            **chat_kwargs,
        )
    else:
        result, metrics = run_model(
            processor,
            model,
            messages,
            args.max_new_tokens,
            stream,
            **chat_kwargs,
        )
    if not stream:
        print(result if args.show_reasoning else strip_reasoning(result))
    if not args.no_stats:
        if args.backend == "mlx":
            print_mlx_stats(
                model_id=model_id,
                quantization=mlx_quantization_summary(model),
                content=content,
                load_seconds=load_seconds,
                prepare_seconds=prepare_seconds,
                total_seconds=time.perf_counter() - total_started,
                metrics=metrics,
            )
        else:
            print_stats(
                device=device,
                dtype=choose_dtype(device),
                content=content,
                load_seconds=load_seconds,
                prepare_seconds=prepare_seconds,
                total_seconds=time.perf_counter() - total_started,
                metrics=metrics,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

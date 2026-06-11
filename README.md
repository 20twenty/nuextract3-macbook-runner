# NuExtract3 locally on Apple Silicon

This project runs [`numind/NuExtract3`](https://huggingface.co/numind/NuExtract3)
through the direct `transformers` path documented by NuMind. It uses the original
BF16 safetensor model and NuExtract chat template, not a GGUF conversion.

The model is about 9.3 GB on disk. On this 24 GB M4 Pro, it runs through Apple's
MPS backend. The first invocation downloads the model from Hugging Face.
Images are downscaled to at most 1.5 megapixels by default because the portable
attention path can otherwise exceed the machine's unified memory.

After the first download, the runner uses only the cached snapshot and does not
contact Hugging Face. To check for and download a newer model revision:

```bash
.venv/bin/python nuextract.py --refresh-model extract \
  --text "Invoice A-104, total USD 42.50." \
  --template examples/invoice-template.json
```

## Install

Use Python 3.12 because the Homebrew Python 3.14 installation is newer than the
supported range of some ML dependencies:

```bash
UV_CACHE_DIR=.uv-cache UV_PYTHON_INSTALL_DIR=.uv-python \
  uv sync --python 3.12
```

Verify the CLI and MPS:

```bash
.venv/bin/python nuextract.py --help
.venv/bin/python -c \
  'import torch; print("MPS available:", torch.backends.mps.is_available())'
```

## Structured extraction

Extract from text:

```bash
.venv/bin/python nuextract.py extract \
  --text "Invoice A-104, dated 2026-06-10, total USD 42.50." \
  --template examples/invoice-template.json
```

Extract from an image:

```bash
.venv/bin/python nuextract.py extract \
  --file receipt.png \
  --template examples/invoice-template.json
```

PDFs are rendered to one image per page, matching NuMind's documented approach:

```bash
.venv/bin/python nuextract.py extract \
  --file invoice.pdf \
  --template examples/invoice-template.json
```

## Document to Markdown

```bash
.venv/bin/python nuextract.py markdown document.png
.venv/bin/python nuextract.py markdown document.pdf
```

Output streams as it is generated. Timing, token throughput, processed image
dimensions, and memory diagnostics are written to stderr. Use `--no-stream` to
wait for the complete result or `--no-stats` to suppress diagnostics:

```bash
.venv/bin/python nuextract.py --no-stream --no-stats markdown document.png
```

The diagnostics also report whether these optional MPS settings are active:

```bash
PYTORCH_MPS_FAST_MATH=1 .venv/bin/python nuextract.py markdown document.png
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python nuextract.py markdown document.png
```

`PYTORCH_MPS_PREFER_METAL=1` is enabled by default because it reduced image
prefill latency in local benchmarks without changing the generated output.
Override it with `PYTORCH_MPS_PREFER_METAL=0` to use the MPS Graph matmul path.

## Generate a template

```bash
.venv/bin/python nuextract.py template \
  --text "Create a template for a rental contract."
```

## Reasoning mode

NuMind recommends starting without reasoning for extraction. Enable it only for
difficult layouts or ambiguous fields:

```bash
.venv/bin/python nuextract.py --thinking extract \
  --file complex-form.png \
  --template examples/invoice-template.json
```

Global options such as `--thinking`, `--max-new-tokens`, and `--device` must
appear before the subcommand.

For small text or difficult scans, adjust the image cap before the subcommand:

```bash
.venv/bin/python nuextract.py --max-image-pixels 1000000 markdown scan.png
```

## vLLM versus this setup

NuMind serves the Hugging Face Space with vLLM on an NVIDIA A100. Their vLLM
command requires a CUDA/Linux machine. Direct Transformers inference is also an
officially documented NuExtract route and is the appropriate original-weight
path on Apple Silicon.

LM Studio with a GGUF can still use the NuExtract chat template and may be much
faster or use less memory, depending on quantization. It is not byte-for-byte
the same model execution: GGUF changes the weight representation, and LM
Studio/llama.cpp is a different inference engine.

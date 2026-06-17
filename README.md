# Spinny Pay — OCR Pipeline

Image intelligence layer for fuel transaction fraud detection on Spinny Pay.

---

## What it does

Every fuel transaction on Spinny Pay produces three proof images. This pipeline runs three checks on the **receipt image**:

| Check | Method | LLM cost |
|---|---|---|
| **Blur detection** — is the image readable? | OpenCV Laplacian variance + docling OCR confidence | 0 calls |
| **Is it a fuel receipt** — correct image type? | Qwen3-VL-8B-Thinking (vision LLM) | shared |
| **Photo-of-screen** — direct photo or re-photograph? | Qwen3-VL-8B-Thinking (vision LLM) | 1 call total |

**1 LLM call per image.** Both vision questions are combined into a single structured-output request.

---

## Prerequisites

- Python 3.9+
- A running vLLM server with a multimodal model (see below)
- Internet access to download images from Spinny CDN

---

## Setup

### 1. Create a virtual environment

```bash
cd /Users/pushpakruhil/Spinny_data/OCR-pipeline
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> `docling` and `opencv-python-headless` are the heavy packages. `docling` pulls ~1–2 GB of model weights on first run (EasyOCR/Tesseract backends). Subsequent runs use the cached models.

### 3. Start your vLLM server

```bash
vllm serve Qwen3-VL-8B-Thinking --port 8000
```

The pipeline talks to vLLM via the OpenAI-compatible API at `http://localhost:8000/v1`. The model name and URL are configurable (see Configuration below).

### 4. Add your images to `config/urls.yaml`

```yaml
images:
  - id: "txn_001"
    url: "https://mda.spinny.com/..."
  - id: "txn_002"
    url: "https://mda.spinny.com/..."
```

### 5. Run

```bash
python main.py
```

Results are written to `output/results_<timestamp>.json` and a summary table is printed to stdout.

---

## Configuration

All settings live in `config/settings.yaml`. No values are hardcoded in source.

```yaml
vlm:
  provider: "vllm"                      # LLM provider to use
  base_url: "http://localhost:8000/v1"  # vLLM OpenAI-compatible endpoint
  model: "Qwen3-VL-8B-Thinking"        # model name as registered in vLLM
  timeout_seconds: 60                   # per-request timeout
  enable_thinking: false                # true = include <think> tokens (debug, costs more)
  temperature: 0                        # deterministic output
  max_tokens: 256                       # JSON response is small; keep this low

blur:
  laplacian_threshold: 100.0            # Laplacian variance below this → blurry
  ocr_confidence_threshold: 0.55        # mean OCR confidence below this → blurry

pipeline:
  temp_dir: "/tmp/spinny_ocr"           # where downloaded images are staged
  output_dir: "output"                  # where JSON results are written
  max_download_retries: 3               # retry count for image downloads
  download_timeout_seconds: 15          # per-download HTTP timeout
```

### Overriding via environment variables

Every setting can be overridden at runtime using `SPINNY_` prefixed env vars with `__` as the delimiter:

```bash
# Change the model at runtime
SPINNY_VLM__MODEL=other-model python main.py

# Point to a remote vLLM server
SPINNY_VLM__BASE_URL=http://gpu-server:8000/v1 python main.py

# Tighten the blur threshold for stricter detection
SPINNY_BLUR__LAPLACIAN_THRESHOLD=150.0 python main.py

# Enable thinking tokens for debugging
SPINNY_VLM__ENABLE_THINKING=true python main.py
```

---

## Output format

`output/results_<ISO_timestamp>.json`:

```json
{
  "run_id": "uuid4",
  "processed_at": "2026-06-16T19:00:00+00:00",
  "provider": "vllm",
  "model": "Qwen3-VL-8B-Thinking",
  "settings_snapshot": { ... },
  "total_images": 3,
  "success_count": 3,
  "error_count": 0,
  "results": [
    {
      "id": "txn_001",
      "url": "https://mda.spinny.com/...",
      "is_blur": false,
      "laplacian_variance": 309.12,
      "ocr_mean_confidence": 0.87,
      "ocr_raw_text": "HPCL\nPetrol ...",
      "is_fuel_receipt": true,
      "is_fuel_receipt_reason": "Receipt header shows HPCL brand with fuel quantity and amount",
      "is_photo_of_screen": false,
      "is_photo_of_screen_reason": "Direct photograph of thermal paper receipt, no screen artifacts",
      "processing_time_ms": 2134,
      "error": null
    }
  ]
}
```

If an image fails at any step, `error` is set and boolean fields default to `false`. The batch never aborts — all remaining images are still processed.

---

## Project structure

```
OCR-pipeline/
├── config/
│   ├── settings.yaml          # all configuration
│   └── urls.yaml              # input image list
├── src/
│   └── ocr_pipeline/
│       ├── config.py          # pydantic-settings loader (YAML + env vars)
│       ├── exceptions.py      # SpinnyOCRError → DownloadError, VLMError, OCRError
│       ├── models.py          # Pydantic schemas: ImageInput, VLMOutput, ImageResult, PipelineRun
│       ├── downloader.py      # HTTP download with retry → temp file
│       ├── blur_detector.py   # OpenCV Laplacian + docling OCR confidence
│       ├── prompts.py         # LLM prompt text (shared across all providers)
│       ├── pipeline.py        # per-image orchestration + batch runner
│       └── llm/
│           ├── base.py        # BaseLLMClient ABC
│           ├── factory.py     # LLMClientFactory (decorator-based registry)
│           └── providers/
│               └── vllm.py    # VLLMClient — the active provider
├── output/                    # JSON results written here
├── main.py                    # entry point
├── requirements.txt
└── pyproject.toml
```

---

## How blur detection works

Two independent signals feed the final verdict — both run on every image:

1. **OpenCV Laplacian variance** (fast pre-screen)
   - Converts image to grayscale, computes the Laplacian, measures variance
   - High variance = sharp edges present = clear image
   - Configurable threshold: `blur.laplacian_threshold` (default 100)

2. **docling OCR confidence** (deeper signal)
   - Runs the full docling OCR pipeline on the image
   - Collects confidence score for every detected text block
   - Low mean confidence = text is unreadable = likely blurry or faded
   - Configurable threshold: `blur.ocr_confidence_threshold` (default 0.55)
   - Also yields the raw extracted text for the audit trail

The image is flagged blurry if **either** signal falls below its threshold.

---

## Swapping the LLM provider

The LLM layer uses a factory pattern. Adding a new provider (Claude, Gemini, OpenAI) takes three steps and zero changes to existing code:

**Step 1:** Create `src/ocr_pipeline/llm/providers/claude.py`:

```python
from ..base import BaseLLMClient
from ..factory import LLMClientFactory
from ...models import VLMOutput

@LLMClientFactory.register("claude")
class ClaudeClient(BaseLLMClient):
    def __init__(self, settings):
        ...

    def classify_image(self, image_path) -> VLMOutput:
        # call Anthropic API here
        ...
```

**Step 2:** Register it in `src/ocr_pipeline/llm/__init__.py`:

```python
from .providers import claude as _claude  # noqa: F401
```

**Step 3:** Update `config/settings.yaml`:

```yaml
vlm:
  provider: "claude"
  model: "claude-sonnet-4-6"
```

Or override at runtime: `SPINNY_VLM__PROVIDER=claude python main.py`

---

## Structured output

The VLM is constrained to return valid JSON using vLLM's `response_format` with a JSON schema derived from the `VLMOutput` Pydantic model. This means:

- The model **cannot** return free text or malformed JSON
- No brittle string parsing in application code
- If the response fails Pydantic validation, a `VLMError` is raised (not a silent wrong value)

The schema sent to vLLM:

```json
{
  "type": "json_schema",
  "json_schema": {
    "name": "ImageClassification",
    "strict": true,
    "schema": {
      "type": "object",
      "required": ["is_fuel_receipt", "is_fuel_receipt_reason", "is_photo_of_screen", "is_photo_of_screen_reason"],
      "properties": {
        "is_fuel_receipt": { "type": "boolean" },
        "is_fuel_receipt_reason": { "type": "string" },
        "is_photo_of_screen": { "type": "boolean" },
        "is_photo_of_screen_reason": { "type": "string" }
      }
    }
  }
}
```

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'docling'`**
Run `pip install -r requirements.txt` inside your virtual environment.

**`Connection refused` on vLLM API call**
Your vLLM server isn't running. Start it with:
```bash
vllm serve Qwen3-VL-8B-Thinking --port 8000
```

**`VLMError: Failed to parse vLLM structured output`**
The model returned something outside the JSON schema. Try setting `enable_thinking: true` in `settings.yaml` to see the model's reasoning, then adjust the prompt in `src/ocr_pipeline/prompts.py`.

**All images flagged as blurry**
Lower the thresholds in `settings.yaml`:
```yaml
blur:
  laplacian_threshold: 50.0
  ocr_confidence_threshold: 0.3
```

**Slow on first run**
docling downloads OCR model weights (~1–2 GB) on first use. Subsequent runs use the local cache.

---

## Token cost reference

| Component | Approx tokens per image |
|---|---|
| System + user prompt | ~130 tokens |
| Image (Qwen3-VL at typical receipt size) | ~500–1,000 tokens |
| JSON response | ~80–100 tokens |
| **Total per image** | **~710–1,230 tokens** |

With `enable_thinking: false` (default). Enabling thinking can add 500–2,000 tokens per image — use for debugging only.

# Google GenAI Image Generation Pipeline

> Generate, upscale, and edit images using Google's Imagen and Gemini models through the official GenAI Python SDK.

## Overview

### What is this?

A ready-to-use pipeline for creating images from text descriptions, increasing their resolution, and applying edits like inpainting and outpainting — all powered by Google's Imagen family of models. It wraps the `google-genai` SDK into organized, reusable modules with command-line entry points.

### Why use this?

Working with Google's image generation APIs involves configuring clients, assembling reference images for edits, managing mask parameters, and handling response objects with safety filtering. This pipeline encapsulates those details behind clean interfaces so you can focus on prompts and creative output rather than API plumbing.

### When to use this?

Use this pipeline when you need to:

- Generate images from text prompts (marketing visuals, concept art, product mockups)
- Upscale low-resolution images to 2x or 4x their original size
- Edit existing images with inpainting (insert/remove objects) or outpainting (extend borders)
- Chain these operations: generate an image, upscale it, then apply edits

**Example use cases:**

- Generate product visualization images from descriptions
- Upscale AI-generated artwork for print-quality output
- Remove or replace objects in photographs using inpainting
- Extend image boundaries with outpainting for wider compositions

---

## Quick Start

### Prerequisites

- Python 3.10+
- A Google API key ([get one here](https://aistudio.google.com/apikey)) for basic image generation
- A Google Cloud project with Vertex AI enabled (required for upscaling and editing)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-googleapis-python-genai-image-generation-pipeline.git
cd workflow-googleapis-python-genai-image-generation-pipeline
pip install -r requirements.txt
```

### Basic Usage

```bash
# Set your API key
export GOOGLE_API_KEY="your-api-key"

# Generate an image from a text prompt
python scripts/generate.py --prompt "A serene mountain lake at sunset with reflections"

# Output is saved to the output/ directory
```

---

## Project Structure

```
workflow-googleapis-python-genai-image-generation-pipeline/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Default pipeline configuration
├── scripts/
│   ├── generate.py               # Generate images from text prompts
│   ├── upscale.py                # Upscale images (Vertex AI)
│   ├── edit.py                   # Edit images with inpainting/outpainting (Vertex AI)
│   └── pipeline.py               # Run chained generate → upscale → edit
├── src/
│   ├── __init__.py
│   ├── client/
│   │   ├── __init__.py
│   │   └── factory.py            # Client initialization (Gemini / Vertex AI)
│   ├── generation/
│   │   ├── __init__.py
│   │   └── generator.py          # Image generation from prompts
│   ├── upscaling/
│   │   ├── __init__.py
│   │   └── upscaler.py           # Image resolution upscaling
│   ├── editing/
│   │   ├── __init__.py
│   │   └── editor.py             # Image editing (inpaint, outpaint)
│   ├── processing/
│   │   ├── __init__.py
│   │   └── results.py            # Save, display, and extract images
│   └── utils/
│       ├── __init__.py
│       └── config_loader.py      # YAML config loading
└── examples/                     # (placeholder for sample images)
```

**Why this structure?** Each image operation (generation, upscaling, editing) is a distinct concern with its own model, parameters, and constraints. Separating them into modules makes it straightforward to use any operation independently or compose them into custom pipelines. The `scripts/` directory provides immediate CLI access to each operation.

---

## Configuration

Configuration can be provided via YAML files, command-line arguments, or environment variables.

### Environment Variables

| Variable | Description |
|----------|-------------|
| `GOOGLE_API_KEY` | API key for Gemini Developer API |
| `GOOGLE_CLOUD_PROJECT` | GCP project ID (for Vertex AI) |
| `GOOGLE_CLOUD_LOCATION` | GCP region (for Vertex AI, default: `us-central1`) |

### Key Parameters

#### Image Generation

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--prompt` | Text description of the image | (required) |
| `--model` | Imagen model ID | `imagen-4.0-generate-001` |
| `--num-images` | Number of images to generate (1-4) | `1` |
| `--aspect-ratio` | Output aspect ratio | `None` (model default) |
| `--output-format` | MIME type (`image/png` or `image/jpeg`) | `image/png` |
| `--negative-prompt` | Things to avoid | `None` |

#### Image Upscaling (Vertex AI only)

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--input` | Path to image file | (required) |
| `--factor` | Upscale multiplier (`x2` or `x4`) | `x2` |
| `--model` | Upscale model ID | `imagen-4.0-upscale-preview` |

#### Image Editing (Vertex AI only)

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--input` | Path to source image | (required) |
| `--prompt` | Edit instruction | (required) |
| `--edit-mode` | Operation type | `EDIT_MODE_INPAINT_INSERTION` |
| `--mask-mode` | Auto-mask target | `MASK_MODE_FOREGROUND` |
| `--mask-dilation` | Mask boundary expansion (0.0-1.0) | `0.06` |

---

## Detailed Usage

### Generate Images

```bash
# Basic generation
python scripts/generate.py --prompt "A photorealistic red fox in a snowy forest"

# Multiple images with specific aspect ratio
python scripts/generate.py \
  --prompt "Abstract geometric art in vibrant colors" \
  --num-images 4 \
  --aspect-ratio 16:9

# With negative prompt
python scripts/generate.py \
  --prompt "A clean modern kitchen" \
  --negative-prompt "people, clutter, text"
```

### Upscale Images (Vertex AI)

```bash
# Upscale to 2x resolution
python scripts/upscale.py \
  --input output/generated_000.png \
  --factor x2 \
  --project my-gcp-project

# Upscale to 4x resolution
python scripts/upscale.py \
  --input output/generated_000.png \
  --factor x4 \
  --project my-gcp-project
```

### Edit Images (Vertex AI)

```bash
# Inpaint - insert an object
python scripts/edit.py \
  --input photo.png \
  --prompt "Add a golden retriever sitting on the grass" \
  --edit-mode EDIT_MODE_INPAINT_INSERTION \
  --project my-gcp-project

# Inpaint - remove an object
python scripts/edit.py \
  --input photo.png \
  --prompt "Remove the person from the image" \
  --edit-mode EDIT_MODE_INPAINT_REMOVAL \
  --mask-mode MASK_MODE_FOREGROUND \
  --project my-gcp-project

# Outpaint - extend the image
python scripts/edit.py \
  --input photo.png \
  --prompt "Extend the landscape with more mountains" \
  --edit-mode EDIT_MODE_OUTPAINT \
  --project my-gcp-project
```

### Full Pipeline

```bash
# Generate only (Gemini API)
python scripts/pipeline.py \
  --prompt "A watercolor painting of a Japanese garden" \
  --steps generate

# Generate + Upscale (Vertex AI)
python scripts/pipeline.py \
  --prompt "A watercolor painting of a Japanese garden" \
  --steps generate upscale \
  --backend vertex \
  --project my-gcp-project

# Generate + Upscale + Edit (Vertex AI)
python scripts/pipeline.py \
  --prompt "A watercolor painting of a Japanese garden" \
  --edit-prompt "Add cherry blossom petals falling" \
  --steps generate upscale edit \
  --backend vertex \
  --project my-gcp-project
```

### Programmatic Usage

```python
from src.client import create_client
from src.generation import generate_images
from src.upscaling import upscale_image
from src.processing import save_images, get_images_from_response

# Initialize client
client = create_client(backend="gemini", api_key="your-key")

# Generate
response = generate_images(client, "A sunset over the ocean")
save_images(response, output_dir="my_output")

# Get the Image object for further processing
images = get_images_from_response(response)
first_image = images[0]
```

---

## API Backend Comparison

| Feature | Gemini Developer API | Vertex AI |
|---------|---------------------|-----------|
| Image generation | Yes | Yes |
| Image upscaling | No | Yes |
| Image editing | No | Yes |
| Authentication | API key | GCP credentials |
| Setup | Minimal | GCP project required |

---

## References

- [Google GenAI Python SDK](https://github.com/googleapis/python-genai) — the underlying SDK
- [Imagen on Vertex AI](https://cloud.google.com/vertex-ai/generative-ai/docs/image/overview) — model documentation
- [Gemini API documentation](https://ai.google.dev/gemini-api/docs) — developer API reference

---

## License

Apache 2.0

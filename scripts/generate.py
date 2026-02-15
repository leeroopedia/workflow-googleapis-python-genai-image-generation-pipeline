#!/usr/bin/env python3
"""Generate images from text prompts using Google Imagen models.

Usage:
    python scripts/generate.py --prompt "A serene mountain lake at sunset"
    python scripts/generate.py --prompt "A futuristic city" --num-images 4 --aspect-ratio 16:9
    python scripts/generate.py --prompt "A cat" --config config/default.yaml
    python scripts/generate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client import create_client
from src.generation import generate_images
from src.processing import save_images, display_images

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--prompt", required=True, help="Text description of the image to generate"
    )
    parser.add_argument(
        "--model", default="imagen-4.0-generate-001", help="Imagen model ID"
    )
    parser.add_argument(
        "--num-images", type=int, default=1, help="Number of images to generate (1-4)"
    )
    parser.add_argument(
        "--aspect-ratio",
        choices=["1:1", "16:9", "9:16", "4:3", "3:4"],
        default=None,
        help="Output aspect ratio",
    )
    parser.add_argument(
        "--output-format",
        choices=["image/png", "image/jpeg"],
        default="image/png",
        help="Output image format",
    )
    parser.add_argument(
        "--negative-prompt", default=None, help="Things to avoid in the image"
    )
    parser.add_argument(
        "--output-dir", default="output", help="Directory to save generated images"
    )
    parser.add_argument(
        "--display", action="store_true", help="Display images after generation"
    )
    parser.add_argument(
        "--backend",
        choices=["gemini", "vertex"],
        default="gemini",
        help="API backend to use",
    )
    parser.add_argument("--api-key", default=None, help="Gemini API key")
    parser.add_argument("--project", default=None, help="GCP project (for Vertex AI)")
    parser.add_argument("--location", default=None, help="GCP location (for Vertex AI)")

    args = parser.parse_args()

    logger.info("Starting image generation pipeline")

    client = create_client(
        backend=args.backend,
        api_key=args.api_key,
        project=args.project,
        location=args.location,
    )

    response = generate_images(
        client,
        args.prompt,
        model=args.model,
        number_of_images=args.num_images,
        aspect_ratio=args.aspect_ratio,
        output_mime_type=args.output_format,
        negative_prompt=args.negative_prompt,
    )

    saved = save_images(response, output_dir=args.output_dir)
    if saved:
        logger.info("Saved %d image(s) to %s", len(saved), args.output_dir)
    else:
        logger.warning("No images were generated.")
        sys.exit(1)

    if args.display:
        display_images(response)

    logger.info("Image generation complete")


if __name__ == "__main__":
    main()

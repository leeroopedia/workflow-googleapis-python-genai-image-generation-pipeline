#!/usr/bin/env python3
"""Run the full image generation pipeline: generate, upscale, and/or edit.

Chains multiple operations together in sequence. Use --steps to control
which stages execute.

Usage:
    # Generate only
    python scripts/pipeline.py --prompt "A serene lake" --steps generate

    # Generate then upscale (requires Vertex AI)
    python scripts/pipeline.py --prompt "A serene lake" --steps generate upscale --backend vertex

    # Full pipeline (requires Vertex AI)
    python scripts/pipeline.py --prompt "A serene lake" --edit-prompt "Add a boat" --steps generate upscale edit --backend vertex

    python scripts/pipeline.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client import create_client
from src.generation import generate_images
from src.upscaling import upscale_image
from src.editing import edit_image
from src.processing import save_images, get_images_from_response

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
        "--prompt", required=True, help="Text prompt for image generation"
    )
    parser.add_argument(
        "--edit-prompt",
        default=None,
        help="Text prompt for the edit step (required if 'edit' is in --steps)",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=["generate", "upscale", "edit"],
        default=["generate"],
        help="Pipeline steps to execute in order",
    )
    parser.add_argument(
        "--backend",
        choices=["gemini", "vertex"],
        default="gemini",
        help="API backend (upscale/edit require vertex)",
    )
    parser.add_argument("--output-dir", default="output", help="Output directory")
    parser.add_argument("--api-key", default=None, help="Gemini API key")
    parser.add_argument("--project", default=None, help="GCP project (for Vertex AI)")
    parser.add_argument("--location", default=None, help="GCP location (for Vertex AI)")

    args = parser.parse_args()

    # Validate step dependencies
    if ("upscale" in args.steps or "edit" in args.steps) and args.backend != "vertex":
        logger.error("Upscale and edit steps require --backend vertex")
        sys.exit(1)

    if "edit" in args.steps and not args.edit_prompt:
        logger.error("Edit step requires --edit-prompt")
        sys.exit(1)

    logger.info("Starting pipeline with steps: %s", ", ".join(args.steps))

    client = create_client(
        backend=args.backend,
        api_key=args.api_key,
        project=args.project,
        location=args.location,
    )

    current_image = None

    # Step 1: Generate
    if "generate" in args.steps:
        logger.info("=== Step: Generate ===")
        gen_response = generate_images(client, args.prompt)
        images = get_images_from_response(gen_response)
        if not images:
            logger.error("Generation produced no images. Stopping pipeline.")
            sys.exit(1)
        current_image = images[0]
        save_images(gen_response, output_dir=args.output_dir, filename_prefix="01_generated")

    # Step 2: Upscale
    if "upscale" in args.steps:
        if current_image is None:
            logger.error("Upscale step requires a generated image from a prior step.")
            sys.exit(1)
        logger.info("=== Step: Upscale ===")
        up_response = upscale_image(client, current_image)
        images = get_images_from_response(up_response)
        if images:
            current_image = images[0]
        save_images(up_response, output_dir=args.output_dir, filename_prefix="02_upscaled")

    # Step 3: Edit
    if "edit" in args.steps:
        if current_image is None:
            logger.error("Edit step requires an image from a prior step.")
            sys.exit(1)
        logger.info("=== Step: Edit ===")
        edit_response = edit_image(client, args.edit_prompt, current_image)
        save_images(edit_response, output_dir=args.output_dir, filename_prefix="03_edited")

    logger.info("Pipeline complete. Results saved to %s/", args.output_dir)


if __name__ == "__main__":
    main()

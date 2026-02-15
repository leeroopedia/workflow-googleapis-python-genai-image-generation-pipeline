#!/usr/bin/env python3
"""Upscale an image to higher resolution using Google Imagen models.

Requires Vertex AI backend.

Usage:
    python scripts/upscale.py --input image.png --factor x2
    python scripts/upscale.py --input image.png --factor x4 --output-dir upscaled/
    python scripts/upscale.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from google.genai import types

from src.client import create_client
from src.upscaling import upscale_image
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
        "--input", required=True, help="Path to the image file to upscale"
    )
    parser.add_argument(
        "--factor",
        choices=["x2", "x4"],
        default="x2",
        help="Upscale factor",
    )
    parser.add_argument(
        "--model",
        default="imagen-4.0-upscale-preview",
        help="Imagen upscale model ID",
    )
    parser.add_argument(
        "--output-dir", default="output", help="Directory to save upscaled image"
    )
    parser.add_argument(
        "--output-format",
        choices=["image/png", "image/jpeg"],
        default=None,
        help="Output image format",
    )
    parser.add_argument(
        "--display", action="store_true", help="Display image after upscaling"
    )
    parser.add_argument("--project", default=None, help="GCP project ID")
    parser.add_argument("--location", default=None, help="GCP location")

    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        logger.error("Input file not found: %s", args.input)
        sys.exit(1)

    logger.info("Starting image upscaling pipeline")

    client = create_client(
        backend="vertex",
        project=args.project,
        location=args.location,
    )

    image = types.Image.from_file(location=str(input_path))

    response = upscale_image(
        client,
        image,
        model=args.model,
        upscale_factor=args.factor,
        output_mime_type=args.output_format,
    )

    saved = save_images(
        response,
        output_dir=args.output_dir,
        filename_prefix=f"upscaled_{input_path.stem}",
    )
    if saved:
        logger.info("Saved upscaled image to %s", saved[0])
    else:
        logger.warning("Upscaling did not produce output.")
        sys.exit(1)

    if args.display:
        display_images(response)

    logger.info("Image upscaling complete")


if __name__ == "__main__":
    main()

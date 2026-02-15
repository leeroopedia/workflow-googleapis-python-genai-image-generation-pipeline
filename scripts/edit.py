#!/usr/bin/env python3
"""Edit an image using Google Imagen capability models.

Supports inpainting (insertion/removal) and outpainting. Requires Vertex AI backend.

Usage:
    python scripts/edit.py --input photo.png --prompt "Replace the background with a beach"
    python scripts/edit.py --input photo.png --prompt "Remove the person" --edit-mode EDIT_MODE_INPAINT_REMOVAL
    python scripts/edit.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from google.genai import types

from src.client import create_client
from src.editing import edit_image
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
        "--input", required=True, help="Path to the source image to edit"
    )
    parser.add_argument(
        "--prompt", required=True, help="Text description of the desired edit"
    )
    parser.add_argument(
        "--model",
        default="imagen-3.0-capability-001",
        help="Imagen edit model ID",
    )
    parser.add_argument(
        "--edit-mode",
        choices=[
            "EDIT_MODE_INPAINT_INSERTION",
            "EDIT_MODE_INPAINT_REMOVAL",
            "EDIT_MODE_OUTPAINT",
        ],
        default="EDIT_MODE_INPAINT_INSERTION",
        help="Type of edit operation",
    )
    parser.add_argument(
        "--mask-mode",
        choices=["MASK_MODE_FOREGROUND", "MASK_MODE_BACKGROUND"],
        default="MASK_MODE_FOREGROUND",
        help="Automatic mask generation mode",
    )
    parser.add_argument(
        "--mask-dilation",
        type=float,
        default=0.06,
        help="Mask boundary expansion (0.0 to 1.0)",
    )
    parser.add_argument(
        "--num-images", type=int, default=1, help="Number of edit variants"
    )
    parser.add_argument(
        "--negative-prompt", default=None, help="Things to avoid in the edit"
    )
    parser.add_argument(
        "--output-dir", default="output", help="Directory to save edited images"
    )
    parser.add_argument(
        "--display", action="store_true", help="Display images after editing"
    )
    parser.add_argument("--project", default=None, help="GCP project ID")
    parser.add_argument("--location", default=None, help="GCP location")

    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        logger.error("Input file not found: %s", args.input)
        sys.exit(1)

    logger.info("Starting image editing pipeline")

    client = create_client(
        backend="vertex",
        project=args.project,
        location=args.location,
    )

    source_image = types.Image.from_file(location=str(input_path))

    response = edit_image(
        client,
        args.prompt,
        source_image,
        model=args.model,
        edit_mode=args.edit_mode,
        mask_mode=args.mask_mode,
        mask_dilation=args.mask_dilation,
        number_of_images=args.num_images,
        negative_prompt=args.negative_prompt,
    )

    saved = save_images(
        response,
        output_dir=args.output_dir,
        filename_prefix=f"edited_{input_path.stem}",
    )
    if saved:
        logger.info("Saved %d edited image(s) to %s", len(saved), args.output_dir)
    else:
        logger.warning("Editing did not produce output.")
        sys.exit(1)

    if args.display:
        display_images(response)

    logger.info("Image editing complete")


if __name__ == "__main__":
    main()

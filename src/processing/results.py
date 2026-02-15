"""Result processing utilities for generated, upscaled, and edited images.

Handles extracting Image objects from API responses, saving to disk,
and displaying in supported environments.
"""

import logging
import os
from pathlib import Path
from typing import Optional, Union

from google.genai import types

logger = logging.getLogger(__name__)

# Response types that carry generated images
_ImageResponse = Union[
    types.GenerateImagesResponse,
    types.EditImageResponse,
    types.UpscaleImageResponse,
]


def get_images_from_response(response: _ImageResponse) -> list[types.Image]:
    """Extract Image objects from any image API response.

    Args:
        response: A GenerateImagesResponse, EditImageResponse,
            or UpscaleImageResponse.

    Returns:
        List of Image objects from the response (may be empty if
        results were filtered by safety policies).
    """
    images: list[types.Image] = []
    generated = getattr(response, "generated_images", None)
    if generated:
        for gen_image in generated:
            if gen_image.image:
                images.append(gen_image.image)
    return images


def save_images(
    response: _ImageResponse,
    output_dir: str = "output",
    filename_prefix: str = "generated",
    mime_type: Optional[str] = None,
) -> list[str]:
    """Save all images from a response to disk.

    Args:
        response: An image API response object.
        output_dir: Directory to save images to (created if needed).
        filename_prefix: Prefix for output filenames.
        mime_type: Override MIME type for determining file extension.

    Returns:
        List of saved file paths.
    """
    images = get_images_from_response(response)
    if not images:
        logger.warning("No images to save.")
        return []

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    for i, image in enumerate(images):
        ext = _extension_for_mime(mime_type or image.mime_type)
        filename = f"{filename_prefix}_{i:03d}{ext}"
        filepath = os.path.join(output_dir, filename)
        image.save(filepath)
        saved_paths.append(filepath)
        logger.info("Saved image to %s", filepath)

    return saved_paths


def display_images(response: _ImageResponse) -> None:
    """Display all images from a response.

    In a Jupyter notebook, images are displayed inline. In other
    environments, the system image viewer is opened.

    Args:
        response: An image API response object.
    """
    images = get_images_from_response(response)
    if not images:
        logger.warning("No images to display.")
        return

    for image in images:
        image.show()


def _extension_for_mime(mime_type: Optional[str]) -> str:
    """Map a MIME type to a file extension."""
    mapping = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/webp": ".webp",
    }
    return mapping.get(mime_type or "", ".png")

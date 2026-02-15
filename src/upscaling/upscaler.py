"""Image upscaling using Imagen upscale models.

Wraps client.models.upscale_image() for increasing image resolution.
Requires Vertex AI backend.
"""

import logging
from typing import Optional

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "imagen-4.0-upscale-preview"


def upscale_image(
    client: genai.Client,
    image: types.Image,
    *,
    model: str = DEFAULT_MODEL,
    upscale_factor: str = "x2",
    output_mime_type: Optional[str] = None,
    enhance_input_image: Optional[bool] = None,
) -> types.UpscaleImageResponse:
    """Upscale an image to a higher resolution.

    This operation is only available on Vertex AI.

    Args:
        client: Initialized GenAI client (must use Vertex AI backend).
        image: Input Image object to upscale.
        model: Upscale model ID (default: imagen-4.0-upscale-preview).
        upscale_factor: Resolution multiplier ("x2" or "x4").
        output_mime_type: Output format ("image/png" or "image/jpeg").
        enhance_input_image: Whether to enhance the image during upscaling.

    Returns:
        UpscaleImageResponse with the upscaled image.

    Raises:
        ValueError: If upscale_factor is not valid.
    """
    valid_factors = ("x2", "x4")
    if upscale_factor not in valid_factors:
        raise ValueError(
            f"upscale_factor must be one of {valid_factors}, got '{upscale_factor}'"
        )

    config_kwargs: dict = {}
    if output_mime_type:
        config_kwargs["output_mime_type"] = output_mime_type
    if enhance_input_image is not None:
        config_kwargs["enhance_input_image"] = enhance_input_image

    config = types.UpscaleImageConfig(**config_kwargs) if config_kwargs else None

    logger.info("Upscaling image with model=%s, factor=%s", model, upscale_factor)

    response = client.models.upscale_image(
        model=model,
        image=image,
        upscale_factor=upscale_factor,
        config=config,
    )

    logger.info("Upscaling complete")
    return response

"""Image generation from text prompts using Imagen models.

Wraps client.models.generate_images() with configuration handling
and result validation.
"""

import logging
from typing import Optional

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "imagen-4.0-generate-001"


def generate_images(
    client: genai.Client,
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    number_of_images: int = 1,
    aspect_ratio: Optional[str] = None,
    output_mime_type: Optional[str] = None,
    negative_prompt: Optional[str] = None,
    include_rai_reason: bool = True,
    safety_filter_level: Optional[str] = None,
    enhance_prompt: Optional[bool] = None,
) -> types.GenerateImagesResponse:
    """Generate images from a text prompt.

    Args:
        client: Initialized GenAI client.
        prompt: Text description of the image(s) to generate.
        model: Imagen model ID (default: imagen-4.0-generate-001).
        number_of_images: Number of images to generate (1-4).
        aspect_ratio: Aspect ratio (e.g. "1:1", "16:9", "9:16", "4:3", "3:4").
        output_mime_type: Output format ("image/png" or "image/jpeg").
        negative_prompt: Things to avoid in the generated image.
        include_rai_reason: Whether to include RAI filter reasons.
        safety_filter_level: Safety filter level string.
        enhance_prompt: Whether to let the model enhance the prompt.

    Returns:
        GenerateImagesResponse containing the generated images.

    Raises:
        ValueError: If prompt is empty.
    """
    if not prompt.strip():
        raise ValueError("Prompt must not be empty.")

    config_kwargs: dict = {
        "number_of_images": number_of_images,
        "include_rai_reason": include_rai_reason,
    }
    if aspect_ratio:
        config_kwargs["aspect_ratio"] = aspect_ratio
    if output_mime_type:
        config_kwargs["output_mime_type"] = output_mime_type
    if negative_prompt:
        config_kwargs["negative_prompt"] = negative_prompt
    if safety_filter_level:
        config_kwargs["safety_filter_level"] = safety_filter_level
    if enhance_prompt is not None:
        config_kwargs["enhance_prompt"] = enhance_prompt

    config = types.GenerateImagesConfig(**config_kwargs)

    logger.info(
        "Generating %d image(s) with model=%s, prompt='%s'",
        number_of_images, model, prompt[:80],
    )

    response = client.models.generate_images(
        model=model,
        prompt=prompt,
        config=config,
    )

    num_results = len(response.generated_images) if response.generated_images else 0
    logger.info("Received %d generated image(s)", num_results)

    if num_results == 0:
        logger.warning(
            "No images returned. The prompt may have been filtered by safety policies."
        )

    return response

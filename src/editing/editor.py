"""Image editing using Imagen capability models.

Wraps client.models.edit_image() for inpainting, outpainting, and other
edit operations. Requires Vertex AI backend.
"""

import logging
from typing import Optional

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "imagen-3.0-capability-001"


def build_reference_images(
    source_image: types.Image,
    *,
    mask_mode: str = "MASK_MODE_FOREGROUND",
    mask_dilation: float = 0.06,
    mask_image: Optional[types.Image] = None,
    source_reference_id: int = 1,
    mask_reference_id: int = 2,
) -> list:
    """Build the reference images list for an edit operation.

    Args:
        source_image: The base image to edit.
        mask_mode: Mask mode (e.g. "MASK_MODE_FOREGROUND",
            "MASK_MODE_BACKGROUND").
        mask_dilation: Boundary expansion of the mask (0.0 to 1.0).
        mask_image: Optional explicit mask image. If not provided,
            the model generates a mask based on mask_mode.
        source_reference_id: Reference ID for the source image.
        mask_reference_id: Reference ID for the mask image.

    Returns:
        List of reference image objects for the edit_image API call.
    """
    raw_ref = types.RawReferenceImage(
        reference_id=source_reference_id,
        reference_image=source_image,
    )

    mask_config = types.MaskReferenceConfig(
        mask_mode=mask_mode,
        mask_dilation=mask_dilation,
    )

    mask_ref = types.MaskReferenceImage(
        reference_id=mask_reference_id,
        reference_image=mask_image,
        config=mask_config,
    )

    return [raw_ref, mask_ref]


def edit_image(
    client: genai.Client,
    prompt: str,
    source_image: types.Image,
    *,
    model: str = DEFAULT_MODEL,
    edit_mode: str = "EDIT_MODE_INPAINT_INSERTION",
    mask_mode: str = "MASK_MODE_FOREGROUND",
    mask_dilation: float = 0.06,
    mask_image: Optional[types.Image] = None,
    number_of_images: int = 1,
    include_rai_reason: bool = True,
    negative_prompt: Optional[str] = None,
) -> types.EditImageResponse:
    """Edit an image using inpainting, outpainting, or other edit modes.

    This operation is only available on Vertex AI.

    Args:
        client: Initialized GenAI client (must use Vertex AI backend).
        prompt: Text description of the desired edit.
        source_image: The base image to edit.
        model: Edit model ID (default: imagen-3.0-capability-001).
        edit_mode: Edit operation type (e.g. "EDIT_MODE_INPAINT_INSERTION",
            "EDIT_MODE_INPAINT_REMOVAL", "EDIT_MODE_OUTPAINT").
        mask_mode: Mask mode for auto-generated masks (e.g.
            "MASK_MODE_FOREGROUND", "MASK_MODE_BACKGROUND").
        mask_dilation: Mask boundary expansion (0.0 to 1.0).
        mask_image: Optional explicit mask image.
        number_of_images: Number of edited variants to produce.
        include_rai_reason: Whether to include RAI filter reasons.
        negative_prompt: Things to avoid in the edit result.

    Returns:
        EditImageResponse with the edited images.

    Raises:
        ValueError: If prompt is empty.
    """
    if not prompt.strip():
        raise ValueError("Edit prompt must not be empty.")

    reference_images = build_reference_images(
        source_image,
        mask_mode=mask_mode,
        mask_dilation=mask_dilation,
        mask_image=mask_image,
    )

    config_kwargs: dict = {
        "edit_mode": edit_mode,
        "number_of_images": number_of_images,
        "include_rai_reason": include_rai_reason,
    }
    if negative_prompt:
        config_kwargs["negative_prompt"] = negative_prompt

    config = types.EditImageConfig(**config_kwargs)

    logger.info(
        "Editing image with model=%s, mode=%s, prompt='%s'",
        model, edit_mode, prompt[:80],
    )

    response = client.models.edit_image(
        model=model,
        prompt=prompt,
        reference_images=reference_images,
        config=config,
    )

    num_results = len(response.generated_images) if response.generated_images else 0
    logger.info("Received %d edited image(s)", num_results)

    return response

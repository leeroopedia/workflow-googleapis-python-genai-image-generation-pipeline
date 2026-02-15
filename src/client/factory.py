"""Factory for creating Google GenAI client instances.

Handles initialization for both the Gemini Developer API (API key)
and Vertex AI (project/location credentials) backends.
"""

import logging
import os
from typing import Optional

from google import genai

logger = logging.getLogger(__name__)


def create_client(
    *,
    backend: str = "gemini",
    api_key: Optional[str] = None,
    project: Optional[str] = None,
    location: Optional[str] = None,
) -> genai.Client:
    """Create a Google GenAI client.

    Args:
        backend: Either "gemini" for Gemini Developer API or "vertex"
            for Vertex AI. Upscaling and editing require "vertex".
        api_key: API key for Gemini Developer API. Falls back to
            GOOGLE_API_KEY environment variable.
        project: GCP project ID (required for Vertex AI).
        location: GCP region (required for Vertex AI, e.g. "us-central1").

    Returns:
        Configured genai.Client instance.

    Raises:
        ValueError: If required credentials are missing for the chosen backend.
    """
    if backend == "vertex":
        project = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
        location = location or os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
        if not project:
            raise ValueError(
                "Vertex AI backend requires a GCP project. Set 'project' argument "
                "or GOOGLE_CLOUD_PROJECT environment variable."
            )
        logger.info("Initializing Vertex AI client (project=%s, location=%s)", project, location)
        client = genai.Client(vertexai=True, project=project, location=location)
    else:
        api_key = api_key or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "Gemini Developer API requires an API key. Set 'api_key' argument "
                "or GOOGLE_API_KEY environment variable."
            )
        logger.info("Initializing Gemini Developer API client")
        client = genai.Client(api_key=api_key)

    return client

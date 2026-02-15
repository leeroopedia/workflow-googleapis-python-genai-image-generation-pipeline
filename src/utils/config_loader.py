"""YAML configuration loader.

Loads pipeline configuration from YAML files with support
for environment variable overrides.
"""

import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict[str, Any]:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ImportError: If PyYAML is not installed.
    """
    try:
        import yaml
    except ImportError:
        raise ImportError(
            "PyYAML is required to load config files. Install it with: "
            "pip install pyyaml"
        )

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path) as f:
        config = yaml.safe_load(f) or {}

    logger.info("Loaded configuration from %s", config_path)

    # Apply environment variable overrides
    if os.environ.get("GOOGLE_API_KEY"):
        config.setdefault("client", {})["api_key"] = os.environ["GOOGLE_API_KEY"]
    if os.environ.get("GOOGLE_CLOUD_PROJECT"):
        config.setdefault("client", {})["project"] = os.environ["GOOGLE_CLOUD_PROJECT"]
    if os.environ.get("GOOGLE_CLOUD_LOCATION"):
        config.setdefault("client", {})["location"] = os.environ["GOOGLE_CLOUD_LOCATION"]

    return config

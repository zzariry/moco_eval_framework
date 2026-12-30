"""Read the local paths and session lists from a JSON file.

The file is config.json, next to this script. Another file can be used by
setting the environment variable PROCESSING_CONFIG to its path.
Start from config.example.json.
"""

import json
import os
from types import SimpleNamespace


def load_config():
    """Return the content of the JSON file; each key becomes an attribute."""
    default_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    config_path = os.environ.get("PROCESSING_CONFIG", default_path)
    with open(config_path) as file:
        return SimpleNamespace(**json.load(file))

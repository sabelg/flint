"""Offline authoring tools for Flint."""

import os
from pathlib import Path


def interpreter(value):
    # Preserve virtualenv symlinks when changing the provider's working directory.
    return Path(value).expanduser().absolute() if os.sep in value else value

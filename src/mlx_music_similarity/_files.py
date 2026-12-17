"""The checks made on a file before anything tries to read it.

They are here, below every folder of the package, so that a track is turned away for the
same reasons and with the same errors wherever it is looked at.
"""

import os
from pathlib import Path


def is_readable(path: Path) -> bool:
    """Say whether the current user may read what is at `path`, without opening it."""
    return os.access(path, os.R_OK)


def check_file(location: Path) -> None:
    """Check that a track could be read from `location`, without opening anything.

    Raises:
        FileNotFoundError: If there is nothing at `location`.
        IsADirectoryError: If `location` is a directory.
        PermissionError: If the current user may not read the file.
    """
    if not location.exists():
        raise FileNotFoundError(f"there is no file at {location}")
    if location.is_dir():
        raise IsADirectoryError(f"{location} is a directory, not a file")
    if not is_readable(location):
        raise PermissionError(f"{location} cannot be read by the current user")

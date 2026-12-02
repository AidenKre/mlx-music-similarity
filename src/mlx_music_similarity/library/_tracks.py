"""Checks on the key and the path that identify a track."""

import os
from pathlib import Path


def validate_key(key: object) -> None:
    """Check that `key` can be used as a track key.

    Raises:
        TypeError: If `key` is not a `str` or an `int`. A `bool` counts as neither here.
    """
    if isinstance(key, bool) or not isinstance(key, str | int):
        raise TypeError(f"a key must be a str or an int, not {type(key).__name__}")


def normalise_path(path: str | os.PathLike[str]) -> Path:
    """Return the form of `path` that a library stores: absolute, with symlinks followed.

    Raises:
        TypeError: If `path` is not a `str` or an `os.PathLike`.
    """
    if not isinstance(path, str | os.PathLike):
        raise TypeError(f"a path must be a str or an os.PathLike, not {type(path).__name__}")
    return Path(path).expanduser().resolve()


def default_key(path: str | os.PathLike[str]) -> str:
    """Return the key of a track that is added without one: the text of `path`, unchanged."""
    return str(path)

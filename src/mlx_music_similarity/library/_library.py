"""The library: the object that a caller registers tracks with."""

import os
from pathlib import Path

from mlx_music_similarity.errors import DuplicateKeyError, DuplicatePathError
from mlx_music_similarity.library._tracks import (
    TrackTable,
    default_key,
    normalise_path,
    validate_key,
)


def _is_readable(path: Path) -> bool:
    """Say whether the current user may read what is at `path`, without opening it."""
    return os.access(path, os.R_OK)


class Library:
    """A collection of music tracks, each with a key and the path of its audio file."""

    def __init__(self) -> None:
        """Start with no tracks."""
        self._tracks = TrackTable()

    def add_track(self, path: str | os.PathLike[str], *, key: str | int | None = None) -> str | int:
        """Register one track. The file is looked for but not opened, and no audio is read.

        Whether the file holds audio that can be decoded is not looked at here. The problems
        listed under Raises are looked for in that order, and the first one found is raised.
        When one is raised, the library is left as it was.

        Args:
            path: Where the audio file is.
            key: The key to give the track. When it is left out, the key is the text of
                `path`, exactly as it was passed.

        Returns:
            The key of the new track: `key` if one was given, otherwise the text of `path`.

        Raises:
            TypeError: If `key` is not a `str`, an `int` or `None` (a `bool` is not accepted
                as an `int`), or if `path` is not a `str` or an `os.PathLike`. The key is
                looked at first.
            DuplicateKeyError: If a track in the library has this key.
            DuplicatePathError: If a track in the library has this file, however the path
                to it was written.
            FileNotFoundError: If there is nothing at `path`.
            IsADirectoryError: If `path` leads to a directory.
            PermissionError: If the current user may not read the file.
        """
        if key is not None:
            validate_key(key)
        location = normalise_path(path)
        if key is None:
            key = default_key(path)
        # Nothing is stored until every check has passed, so a failure needs no undoing.
        if self._has_key(key):
            raise DuplicateKeyError(f"the key {key!r} is already in the library")
        holder = self._tracks.by_path(location)
        if holder is not None:
            raise DuplicatePathError(
                f"{location} is already in the library, under the key {holder.key!r}"
            )
        if not location.exists():
            raise FileNotFoundError(f"there is no file at {location}")
        if location.is_dir():
            raise IsADirectoryError(f"{location} is a directory, not a file")
        if not _is_readable(location):
            raise PermissionError(f"{location} cannot be read by the current user")
        self._tracks.add(key, location)
        return key

    def _has_key(self, key: str | int) -> bool:
        """Say whether a track in the library has this key."""
        try:
            self._tracks.by_key(key)
        except KeyError:
            return False
        return True

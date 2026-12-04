"""The tracks of a library: checks on the key and path of a track, and the table that holds them."""

import errno
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from mlx_music_similarity.errors import DuplicateKeyError, DuplicatePathError


def validate_key(key: object) -> None:
    """Check that `key` can be used as a track key.

    Raises:
        TypeError: If `key` is not a `str` or an `int`. A `bool` counts as neither here.
    """
    if isinstance(key, bool) or not isinstance(key, str | int):
        raise TypeError(f"a key must be a str or an int, not {type(key).__name__}")


def normalise_path(path: str | os.PathLike[str]) -> Path:
    """Return the form of `path` that a library stores: absolute, with symlinks followed.

    The path is read as `pathlib.Path` reads it, which drops a leading `./`. A first part
    `~` or `~user` then stands for a home folder. A `~name` that names no user is left as
    it is, so a file whose own name starts with `~` can be given by that name.

    Raises:
        TypeError: If `path` is not a `str` or an `os.PathLike`, or is an `os.PathLike`
            that does not give its path as a `str`.
        OSError: If `pathlib` refuses to follow the path to its end: with `errno.EINVAL`
            when it has a character in it that no path can have, such as a null character,
            and with `errno.ELOOP` when its symlinks lead round in a circle. Python 3.12
            refuses such a circle. Later versions do not: there nothing is raised, and the
            path comes back with the circle still in it.
    """
    if not isinstance(path, str | os.PathLike):
        raise TypeError(f"a path must be a str or an os.PathLike, not {type(path).__name__}")
    text = os.fspath(path)
    if not isinstance(text, str):
        raise TypeError(f"an os.PathLike must give its path as a str, not {type(text).__name__}")
    # pathlib does not report these two as an `OSError`, which is what a caller of the
    # library looks out for when a file cannot be used.
    try:
        # The tilde is looked for in what `Path` makes of the text, as `Path.expanduser`
        # does, and not in the text itself. Unlike that method, an unknown user is no error.
        return Path(os.path.expanduser(str(Path(text)))).resolve()
    except RuntimeError as error:
        raise OSError(
            errno.ELOOP, "the symlinks on the path lead round in a circle", text
        ) from error
    except ValueError as error:
        raise OSError(
            errno.EINVAL, "the path has a character that no path can have", text
        ) from error


def default_key(path: str | os.PathLike[str]) -> str:
    """Return the key of a track that is added without one: the text of `path`, unchanged."""
    return str(path)


class TrackState(Enum):
    """Whether a track has been analysed yet."""

    PENDING = "pending"
    ANALYSED = "analysed"


@dataclass(slots=True)
class Track:
    """One track of a library: its key, the path stored for it, and its state.

    The table finds a track through its key and its path, so neither is to be reassigned
    here: a path is changed through the table. The state may be.
    """

    key: str | int
    path: Path
    state: TrackState = TrackState.PENDING


def _path_taken(path: Path, holder: Track) -> DuplicatePathError:
    """Build the error for a path that the track `holder` already has."""
    return DuplicatePathError(f"{path} is already in the library, under the key {holder.key!r}")


class TrackTable:
    """The tracks of a library, in the order they were added.

    No two tracks share a key or a path. Adding, looking up and removing a track each take
    time that does not grow with the number of tracks. Keys and paths are taken as given:
    the caller has already checked the key and normalised the path.
    """

    def __init__(self) -> None:
        """Start with no tracks."""
        # A dict keeps insertion order, so the key index is also the order of the tracks.
        self._by_key: dict[str | int, Track] = {}
        self._by_path: dict[Path, Track] = {}

    def __iter__(self) -> Iterator[Track]:
        """Go through the tracks, first added first."""
        return iter(self._by_key.values())

    def __len__(self) -> int:
        """Count the tracks."""
        return len(self._by_key)

    def __contains__(self, key: str | int) -> bool:
        """Say whether a track here has this key."""
        return key in self._by_key

    def add(self, key: str | int, path: Path) -> Track:
        """Add a pending track after the ones already here, and return it.

        Args:
            key: The key of the new track.
            path: Its path, already normalised.

        Raises:
            DuplicateKeyError: If a track here has this key.
            DuplicatePathError: If a track with another key has this path.
        """
        self.check_free(key, path)
        track = Track(key, path)
        self._by_key[key] = track
        self._by_path[path] = track
        return track

    def check_free(self, key: str | int, path: Path) -> None:
        """Check that a track with this key and this normalised path could be added.

        Raises:
            DuplicateKeyError: If a track here has this key.
            DuplicatePathError: If a track with another key has this path.
        """
        if key in self._by_key:
            raise DuplicateKeyError(f"the key {key!r} is already in the library")
        holder = self._by_path.get(path)
        if holder is not None:
            raise _path_taken(path, holder)

    def by_key(self, key: str | int) -> Track:
        """Return the track with this key.

        Raises:
            KeyError: If no track here has this key.
        """
        return self._by_key[key]

    def by_path(self, path: Path) -> Track | None:
        """Return the track with this normalised path, or `None` if there is none."""
        return self._by_path.get(path)

    def set_path(self, key: str | int, path: Path) -> Track:
        """Give the track with this key another path, and return the track.

        The track stays where it is in the order, and its state is not touched. The path it
        had can be used again. Giving a track the path it already has changes nothing.

        Args:
            key: The key of the track.
            path: Its new path, already normalised.

        Raises:
            KeyError: If no track here has this key.
            DuplicatePathError: If a track with another key has this path.
        """
        self.check_path_change(key, path)
        track = self._by_key[key]
        del self._by_path[track.path]
        track.path = path
        self._by_path[path] = track
        return track

    def check_path_change(self, key: str | int, path: Path) -> None:
        """Check that the track with this key could be given this normalised path.

        Raises:
            KeyError: If no track here has this key.
            DuplicatePathError: If a track with another key has this path.
        """
        track = self._by_key[key]
        holder = self._by_path.get(path)
        if holder is not None and holder is not track:
            raise _path_taken(path, holder)

    def set_paths(self, paths: Mapping[str | int, Path]) -> None:
        """Give several tracks other paths in one step, so that a path can pass between them.

        Only the paths as they are after the whole step have to differ from one another. So
        one track may take the path that another leaves in the same step, and two tracks
        may swap theirs. Each track stays where it is in the order, and its state is not
        touched. A track may be given the path it already has. When an error is raised,
        nothing has been changed. The work grows with the number of paths given, not with
        the number of tracks here.

        Args:
            paths: The new path of each track, already normalised, under the key of the
                track.

        Raises:
            KeyError: If no track here has one of the keys.
            DuplicatePathError: If two tracks would have the same path afterwards: two of
                those named in `paths`, or one of them and a track that is not named.
        """
        tracks = [self._by_key[key] for key in paths]
        takers: dict[Path, str | int] = {}
        for key, path in paths.items():
            holder = self._by_path.get(path)
            if holder is not None and holder.key not in paths:
                raise _path_taken(path, holder)
            # A holder named in `paths` is this track or leaves, unless two tracks aim here.
            taker = takers.setdefault(path, key)
            if taker != key:
                raise DuplicatePathError(f"{path} cannot be the path of both {taker!r} and {key!r}")
        # Every old path is let go of before any new one is taken, whatever the order.
        for track in tracks:
            del self._by_path[track.path]
        for track, path in zip(tracks, paths.values(), strict=True):
            track.path = path
            self._by_path[path] = track

    def remove(self, key: str | int) -> None:
        """Take the track with this key out, so that its key and its path can be used again.

        Raises:
            KeyError: If no track here has this key.
        """
        track = self._by_key.pop(key)
        del self._by_path[track.path]

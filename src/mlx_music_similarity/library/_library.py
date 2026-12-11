"""The library: the object that a caller registers tracks with."""

import os
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Self, TypeGuard, overload

import mlx.core as mx

from mlx_music_similarity.errors import (
    DuplicatePathError,
    LibraryError,
    LibraryFormatError,
    NotAnalyzedError,
)
from mlx_music_similarity.index._exact import search
from mlx_music_similarity.index._store import VectorStore
from mlx_music_similarity.library._fileformat import read_library, write_library
from mlx_music_similarity.library._helpers import default_key, normalise_path, validate_key
from mlx_music_similarity.library._reports import AddReport, Match, SetPathsReport
from mlx_music_similarity.library._tracks import TrackState, TrackTable


def _is_readable(path: Path) -> bool:
    """Say whether the current user may read what is at `path`, without opening it."""
    return os.access(path, os.R_OK)


def _check_file(location: Path) -> None:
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
    if not _is_readable(location):
        raise PermissionError(f"{location} cannot be read by the current user")


def _is_writable(folder: Path) -> bool:
    """Say whether the current user may put a file in `folder`, without writing anything."""
    return os.access(folder, os.W_OK | os.X_OK)


def _path_as_given(path: str | os.PathLike[str]) -> Path:
    """Return `path` as a `Path` that names what was passed, with nothing in it resolved.

    Raises:
        TypeError: If `path` is not a `str` or an `os.PathLike`.
    """
    if not isinstance(path, str | os.PathLike):
        raise TypeError(f"a path must be a str or an os.PathLike, not {type(path).__name__}")
    return Path(path)


def _count_pointing_nowhere(vectors: mx.array, lengths: mx.array) -> int:
    """Count the vectors that point nowhere, so that no track can be compared by them.

    Those are the vectors with a value that is not a finite number, and the ones whose
    values are all zero. This waits for the device.

    Args:
        vectors: An array with one vector per line.
        lengths: The length of each line of `vectors`, in the same order.
    """
    # Every such vector has a length that is zero or not a finite number, so the lengths
    # pick out the lines worth reading value by value. The length does not settle it: a
    # sound vector of very small or very large values also has a float32 length of zero or
    # of infinity, since the squares of its values are out of reach of float32.
    doubtful = ~(mx.isfinite(lengths) & (lengths > 0))
    count = int(mx.sum(doubtful))
    if not count:
        return 0
    # Sorted, the lines that are not doubtful come first, so the doubtful ones are the last.
    values = vectors[mx.argsort(doubtful)[len(lengths) - count :]]
    nowhere = mx.any(~mx.isfinite(values), axis=1) | mx.all(values == 0, axis=1)
    return int(mx.sum(nowhere))


def _is_key(key: object) -> TypeGuard[str | int]:
    """Say whether `key` is of a type that a track key may have."""
    try:
        validate_key(key)
    except TypeError:
        return False
    return True


def _check_path_type(path: object) -> None:
    """Check that one path of a batch is of a type that a path may have.

    Raises:
        TypeError: If `path` is not a `str` or an `os.PathLike`, or is an `os.PathLike`
            that does not give its path as a `str`.
    """
    if not isinstance(path, str | os.PathLike):
        raise TypeError(f"every path must be a str or an os.PathLike, not {type(path).__name__}")
    text = os.fspath(path)
    if not isinstance(text, str):
        raise TypeError(f"every os.PathLike must give its path as a str, not {type(text).__name__}")


def _read_mapping[K: str | int](
    paths: Mapping[K, str | os.PathLike[str]],
) -> list[tuple[str | int, str | os.PathLike[str]]]:
    """Return each key of a mapping from key to path with its path, in input order.

    Raises:
        TypeError: If the mapping holds a key or a path of a wrong type.
    """
    batch: list[tuple[str | int, str | os.PathLike[str]]] = list(paths.items())
    for key, path in batch:
        validate_key(key)
        _check_path_type(path)
    return batch


def _read_batch[K: str | int](
    tracks: Iterable[str | os.PathLike[str]] | Mapping[K, str | os.PathLike[str]],
) -> list[tuple[str | int, str | os.PathLike[str]]]:
    """Read a batch to its end and return the key and path of each track, in input order.

    A track that comes without a key is given the one it would get if added on its own.

    Raises:
        TypeError: If `tracks` is one path, or cannot be iterated over, or holds a path or
            a key of a wrong type.
    """
    expected = "tracks must be an iterable of paths or a mapping from key to path"
    if isinstance(tracks, str | os.PathLike):
        raise TypeError(f"{expected}, not one path")
    if isinstance(tracks, Mapping):
        return _read_mapping(tracks)
    try:
        iterator = iter(tracks)
    except TypeError:
        raise TypeError(f"{expected}, not {type(tracks).__name__}") from None
    paths = list(iterator)
    for path in paths:
        _check_path_type(path)
    return [(default_key(path), path) for path in paths]


def _changes_that_fit(table: TrackTable, wanted: Mapping[str | int, Path]) -> dict[str | int, Path]:
    """Pick, from path changes that could each be made alone, those that can be made together.

    A change is left out when another track would have its path once the rest are made:
    a track that stays where it is, or the track of a change that comes earlier in `wanted`
    and aims at the same path. Leaving a change out makes its track stay where it is, so
    this is followed through until nothing more has to be left out. The work grows with
    the number of changes, not with the number of tracks.

    Args:
        table: The tracks as they are now.
        wanted: The new path of each track, normalised, under the key of the track. Every
            key is in `table`.

    Returns:
        The changes to make, in the order they have in `wanted`.
    """
    # A track that is given the path it already has stays where it is, like one not named.
    moves = {key: path for key, path in wanted.items() if table.by_key(key).path != path}
    first_to: dict[Path, str | int] = {}
    to_drop: list[str | int] = []
    for key, path in moves.items():
        holder = table.by_path(path)
        stays = holder is not None and holder.key not in moves
        if stays or first_to.setdefault(path, key) != key:
            to_drop.append(key)
    dropped: set[str | int] = set()
    while to_drop:
        key = to_drop.pop()
        if key not in dropped:
            dropped.add(key)
            # Its track stays after all, so the move that was to take its place fails too.
            follower = first_to.get(table.by_key(key).path)
            if follower is not None:
                to_drop.append(follower)
    return {key: path for key, path in wanted.items() if key not in dropped}


class Library:
    """A collection of music tracks, each with a key and the path of its audio file."""

    def __init__(self) -> None:
        """Start with no tracks."""
        self._tracks = TrackTable()
        # The vectors of the analysed tracks. There is no store until the first vector
        # comes, since a store has to be told how long its vectors are.
        self._store: VectorStore | None = None

    def __len__(self) -> int:
        """Count the tracks, whether or not they have been analysed."""
        return len(self._tracks)

    def __contains__(self, key: object) -> bool:
        """Say whether a track has this key. For a value that cannot be a key, the answer is no."""
        return _is_key(key) and key in self._tracks

    def __iter__(self) -> Iterator[str | int]:
        """Go through the keys of the tracks, in the order the tracks were added."""
        return (track.key for track in self._tracks)

    @property
    def method(self) -> None:
        """The method the tracks were analysed with, or `None` while none has been analysed.

        This can be read but not assigned.
        """
        return None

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
            OSError: If `path` cannot be followed to its end: its symlinks lead round in a
                circle, or it has a character in it that no path can have, such as a null
                character.
            DuplicateKeyError: If a track in the library has this key.
            DuplicatePathError: If a track in the library has this file. Two paths count
                as one file when they lead to the same absolute path once symlinks are
                followed. A file that is reached under another letter case, another
                Unicode form of its name, or a hard link is not noticed.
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
        self._tracks.check_free(key, location)
        _check_file(location)
        self._tracks.add(key, location)
        return key

    # A mapping is invariant in its key type, so `Mapping[str | int, ...]` alone would turn
    # away a `dict[int, str]`. The first overload reads a dict written in the call; the
    # second takes a mapping whose keys are all of one allowed type.
    @overload
    def add_tracks(self, tracks: Mapping[str | int, str | os.PathLike[str]]) -> AddReport: ...
    @overload
    def add_tracks[K: str | int](self, tracks: Mapping[K, str | os.PathLike[str]]) -> AddReport: ...
    @overload
    def add_tracks(self, tracks: Iterable[str | os.PathLike[str]]) -> AddReport: ...
    def add_tracks[K: str | int](
        self,
        tracks: Iterable[str | os.PathLike[str]] | Mapping[K, str | os.PathLike[str]],
    ) -> AddReport:
        """Add a batch of tracks, noting each one that is turned away instead of raising.

        The tracks are taken in the order given, and each is handled as `add_track` would
        handle it. One that fails does not stop the others from being added. A key or a
        file that comes twice in one batch is added the first time and turned away after.
        The report holds one error for a key: when tracks fail under the same key more
        than once, it is the error of the last of them.

        The whole of `tracks` is read, and the type of every key and path in it checked,
        before the first track is added.

        Args:
            tracks: Either the paths of the audio files, each of which gets the key that
                `add_track` gives a track added without one, or a mapping from the key of
                each track to its path.

        Returns:
            A report of the keys that were added and of the tracks that were not.

        Raises:
            TypeError: If `tracks` is one path rather than a collection of them, or cannot
                be iterated over, or holds a path that is not a `str` or an `os.PathLike`,
                or is a mapping with a key that is not a `str` or an `int` (a `bool` is not
                accepted as an `int`). Nothing has been added when this is raised.
        """
        added: list[str | int] = []
        failed: dict[str | int, Exception] = {}
        for key, path in _read_batch(tracks):
            try:
                self.add_track(path, key=key)
            except (OSError, LibraryError) as error:
                failed[key] = error
            else:
                added.append(key)
        return AddReport(added, failed)

    def pending(self) -> dict[str | int, Path]:
        """List the tracks that are still to be analysed, in the order they were added.

        Returns:
            The stored path of each such track, under its key. The dict is built afresh on
            every call and belongs to the caller: the library is not touched by what is
            done to it, and it does not follow later changes to the library.
        """
        return {
            track.key: track.path for track in self._tracks if track.state is TrackState.PENDING
        }

    def get_path(self, key: str | int) -> Path:
        """Return the path stored for a track: absolute, with symlinks followed.

        Args:
            key: The key of the track.

        Raises:
            TypeError: If `key` is not a `str` or an `int` (a `bool` is not accepted as an
                `int`).
            KeyError: If no track in the library has this key.
        """
        validate_key(key)
        return self._tracks.by_key(key).path

    def set_path(
        self, key: str | int, path: str | os.PathLike[str], *, keep_analysis: bool = False
    ) -> None:
        """Change which file a track is read from. The file is looked for but not opened.

        The track keeps its key, also when that key was the text of its old path, and its
        place in the order of the tracks. The problems listed under Raises are looked for
        in that order, and the first one found is raised. When one is raised, the library
        is left as it was.

        Args:
            key: The key of the track.
            path: Where the audio file is now.
            keep_analysis: What becomes of the analysis of the track. By default it is
                dropped and the track is pending again, even when `path` is the path the
                track already has, so this is also the way to have one track analysed
                anew. Pass `True` when the same audio has only moved: the track then stays
                as it is, analysed or pending. Whether the new file does hold the same
                audio is not checked.

        Raises:
            TypeError: If `key` is not a `str` or an `int` (a `bool` is not accepted as an
                `int`), or if `path` is not a `str` or an `os.PathLike`, or if
                `keep_analysis` is not a `bool`.
            KeyError: If no track in the library has this key.
            OSError: If `path` cannot be followed to its end: its symlinks lead round in a
                circle, or it has a character in it that no path can have, such as a null
                character.
            DuplicatePathError: If another track in the library has this file. Two paths
                count as one file when they lead to the same absolute path once symlinks
                are followed. A file that is reached under another letter case, another
                Unicode form of its name, or a hard link is not noticed.
            FileNotFoundError: If there is nothing at `path`.
            IsADirectoryError: If `path` leads to a directory.
            PermissionError: If the current user may not read the file.
        """
        validate_key(key)
        if not isinstance(keep_analysis, bool):
            raise TypeError(f"keep_analysis must be a bool, not {type(keep_analysis).__name__}")
        try:
            location = normalise_path(path)
        except OSError:
            # An unknown key comes first, as it does in `set_paths`.
            if key not in self._tracks:
                raise KeyError(key) from None
            raise
        # Nothing is changed until every check has passed, so a failure needs no undoing.
        self._tracks.check_path_change(key, location)
        _check_file(location)
        self._tracks.set_path(key, location)
        if not keep_analysis:
            self._discard_analysis([key])

    # Two overloads for the reason given at `add_tracks`.
    @overload
    def set_paths(
        self, paths: Mapping[str | int, str | os.PathLike[str]], *, keep_analysis: bool = False
    ) -> SetPathsReport: ...
    @overload
    def set_paths[K: str | int](
        self, paths: Mapping[K, str | os.PathLike[str]], *, keep_analysis: bool = False
    ) -> SetPathsReport: ...
    def set_paths[K: str | int](
        self,
        paths: Mapping[K, str | os.PathLike[str]],
        *,
        keep_analysis: bool = False,
    ) -> SetPathsReport:
        """Change which file each of many tracks is read from, noting failures instead of raising.

        Each change is what `set_path` would make, and one that fails does not stop the
        others. A change that fails leaves its track as it was: its path, and whether it
        is analysed. The files are looked for but not opened.

        Whether a path is taken is judged by where the tracks are once every change that
        is made has been made, not one change at a time. So a track may be given the path
        that another track of the same call leaves, and two tracks may swap their paths.
        A change fails when its path would then belong to another track. This is so for
        the path of a track that stays where it is, whether because it is not named in
        `paths`, or is given the path it already has, or because its own change fails.
        When two changes would move their tracks to the same path, the one that comes
        later in `paths` fails.

        Args:
            paths: Where the audio file of each track is now, under the key of the track.
            keep_analysis: What becomes of the analysis of the tracks, as for `set_path`.
                It holds for every track whose change is made.

        Returns:
            A report of the keys whose change was made and of the changes that failed. A
            key that no track has fails with a `KeyError`. A change whose path would
            belong to another track even if every file named in `paths` could be read
            fails with a `DuplicatePathError`. Of the rest, a change with no usable file
            at its path fails with the `FileNotFoundError`, `IsADirectoryError` or
            `PermissionError` that `set_path` raises for it, and a change that only fails
            because such a one leaves its track in the way fails with a
            `DuplicatePathError`. So when two tracks are to swap paths and one of the
            files is missing, the missing file is reported.

            A change whose path cannot be followed to its end fails with the `OSError`
            that `set_path` raises for it, and its track stays where it is, like one
            that is not named in `paths`.

        Raises:
            TypeError: If `paths` is not a mapping, or has a key that is not a `str` or an
                `int` (a `bool` is not accepted as an `int`), or a path that is not a `str`
                or an `os.PathLike`, or if `keep_analysis` is not a `bool`. Nothing has
                been changed when this is raised.
        """
        if not isinstance(paths, Mapping):
            raise TypeError(f"paths must be a mapping from key to path, not {type(paths).__name__}")
        if not isinstance(keep_analysis, bool):
            raise TypeError(f"keep_analysis must be a bool, not {type(keep_analysis).__name__}")
        batch = _read_mapping(paths)
        # First each change on its own: it needs a track, and a file that could be read.
        locations: dict[str | int, Path] = {}
        file_errors: dict[str | int, OSError] = {}
        unresolved: dict[str | int, OSError] = {}
        for key, path in batch:
            if key in self._tracks:
                try:
                    locations[key] = normalise_path(path)
                except OSError as error:
                    # With no path to move to, its track stays, like one that is not named.
                    unresolved[key] = error
                    continue
                try:
                    _check_file(locations[key])
                except OSError as error:
                    file_errors[key] = error
        # Then the changes together, first as if every file could be read. As in
        # `set_path`, a path that another track would have comes before the file.
        fitting = _changes_that_fit(self._tracks, locations)
        # A change with an unusable file is not made, so its track stays and may be in
        # the way of others that fitted. Nothing has been changed up to here.
        usable = {key: path for key, path in fitting.items() if key not in file_errors}
        changes = _changes_that_fit(self._tracks, usable)
        self._tracks.set_paths(changes)
        if not keep_analysis:
            self._discard_analysis(changes)
        failed: dict[str | int, Exception] = {}
        for key, _ in batch:
            if key in unresolved:
                failed[key] = unresolved[key]
            elif key not in locations:
                failed[key] = KeyError(key)
            elif key in fitting and key in file_errors:
                failed[key] = file_errors[key]
            elif key not in changes:
                try:
                    self._tracks.check_path_change(key, locations[key])
                except DuplicatePathError as error:
                    failed[key] = error
                else:
                    # It lost its path to an earlier change that then had no usable file.
                    failed[key] = file_errors[key]
        return SetPathsReport(list(changes), failed)

    def remove(self, key: str | int) -> None:
        """Take one track out of the library, with its vector. Its audio file is left alone.

        The tracks that stay keep their order. Afterwards the key is free, and so is the
        file, so either can be given to a track that is added later. Such a track starts
        out pending, with nothing of the analysis of the one removed.

        Args:
            key: The key of the track.

        Raises:
            TypeError: If `key` is not a `str` or an `int` (a `bool` is not accepted as an
                `int`).
            KeyError: If no track in the library has this key.
        """
        validate_key(key)
        row = self._tracks.by_key(key).row
        self._tracks.remove(key)
        self._drop_rows([row])

    def similar(self, key: str | int, k: int | None = None) -> list[Match]:
        """Find the analysed tracks that are most like one track, the closest first.

        Only the vectors that analysis left in the library are used. No audio file is
        opened, so it makes no difference whether the files are still where they were.
        The problems listed under Raises are looked for in that order, and the first one
        found is raised.

        Args:
            key: The key of the track to compare the others with. It has to be analysed.
            k: The most matches to return. When it is left out, there is a match for every
                other analysed track.

        Returns:
            A match for each track found, from the highest score to the lowest. Tracks
            with the same score are in the order they were added to the library. The
            track asked about is never among them, and neither is a track that is still
            to be analysed: `pending` lists those. When fewer than `k` tracks can be
            matched, all of them are returned, and when none can, the list is empty.

        Raises:
            TypeError: If `key` is not a `str` or an `int`, or if `k` is not an `int` or
                `None`. A `bool` is not accepted as an `int` for either. The key is looked
                at first.
            ValueError: If `k` is less than 1.
            KeyError: If no track in the library has this key.
            NotAnalyzedError: If the track has not been analysed yet.
        """
        validate_key(key)
        if k is not None:
            if isinstance(k, bool) or not isinstance(k, int):
                raise TypeError(f"k must be an int or None, not {type(k).__name__}")
            if k < 1:
                raise ValueError(f"k must be at least 1, not {k}")
        track = self._tracks.by_key(key)
        store = self._store
        if store is None or track.row is None or track.state is TrackState.PENDING:
            raise NotAnalyzedError(f"the track {key!r} has not been analysed yet")
        found = [(self._tracks.by_row(row), score) for row, score in search(store, track.row, k)]
        # The search puts rows with the same score in row order, and returns every row tied
        # with the last one wanted. Only what it returned is sorted here, by the order of
        # the tracks where scores are the same, before the list is cut to k.
        found.sort(key=lambda pair: (-pair[1], pair[0].place))
        return [Match(matched.key, score) for matched, score in found[:k]]

    def save(self, path: str | os.PathLike[str]) -> None:
        """Put everything the library holds into one file, which `load` reads back.

        The file holds every track, pending ones too: its key, its stored path and whether
        it has been analysed, in the order of the tracks, with the vectors of the analysed
        ones. No audio goes into it.

        The file is named exactly `path`. Nothing is added to the name, a relative path
        starts from the working folder, and a leading `~` is not read as the home folder.
        A file that is already there is replaced in one step, so a save that fails or is
        cut short leaves that file whole, never part of a new one.

        The library is the same after a save as before it, whether the save worked or not.

        Args:
            path: Where the file is to be.

        Raises:
            TypeError: If `path` is not a `str` or an `os.PathLike`.
            FileNotFoundError: If the folder that the file is to be in does not exist.
            IsADirectoryError: If `path` is a directory.
            PermissionError: If the current user may not write in that folder.
            ValueError: If `path` cannot name a file, such as one holding a null
                character.
            UnicodeEncodeError: If a key cannot be written as UTF-8 text.
            OSError: If the file cannot be written for another reason.
            RuntimeError: If MLX fails while it writes the file.
        """
        target = _path_as_given(path)
        folder = target.parent
        # MLX reports a folder that is missing or closed to writing as a bare RuntimeError,
        # so these are looked for here, before anything is written.
        if not folder.exists():
            raise FileNotFoundError(f"there is no folder {folder} to save into")
        if target.is_dir():
            raise IsADirectoryError(f"{target} is a directory, not a file")
        if not _is_writable(folder):
            raise PermissionError(f"the current user may not write in {folder}")
        store = self._store
        if store is None:
            # No vector has settled a length yet, so the array has no columns either. That
            # is how `load` tells a library that never had a vector.
            vectors = mx.zeros((0, 0))
        else:
            # Compacted to every vector a track has, the store is one block whose lines are
            # in the order of their tracks, which is what the file holds.
            self._compact(store)
            vectors = store.blocks[0] if store.blocks else mx.zeros((0, store.dimension))
        write_library(target, self._tracks, vectors)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Self:
        """Return a new library read from a file that `save` wrote.

        It has the tracks of the saved library in their order, each with its key, its
        stored path and its vector if it was analysed. A key that is an `int` comes back
        as an `int`, and one that is a `str` as a `str`. The library is of the class this
        is called on, which is created without arguments.

        The audio files are not looked for, so loading works when they are gone. The
        vectors are read in full before this returns: the library does not need the file
        afterwards. Nothing in the file is run as code. `path` is taken as `save` takes it.

        Args:
            path: Where the file is.

        Raises:
            TypeError: If `path` is not a `str` or an `os.PathLike`.
            FileNotFoundError: If there is nothing at `path`.
            IsADirectoryError: If `path` is a directory.
            PermissionError: If the current user may not read the file.
            LibraryFormatError: If `path` is not a regular file, such as a named pipe or a
                device, or the file is not a library file, or is damaged, or was written in
                a later version of the format than this package reads.
        """
        location = _path_as_given(path)
        _check_file(location)
        # Opening a named pipe would wait until something opened it to write, maybe for
        # ever, and a device or a socket holds no library either, so none is opened.
        if not location.is_file():
            raise LibraryFormatError(f"{location} is not a regular file, so it holds no library")
        tracks, vectors = read_library(location)
        # MLX reads the values from the file when they are first asked for. Asking here
        # means that a file which cannot give them is reported now, as a fault of the file,
        # and not by whatever search or save comes first.
        try:
            mx.eval(vectors)
        except RuntimeError as error:
            raise LibraryFormatError(
                f"the vectors in {location} cannot be read: {error}"
            ) from error
        library = cls()
        library._tracks = tracks
        # An array without lines or columns is what `save` writes for a library that never
        # had a vector, which has no store. Any other array says how long the vectors are.
        if vectors.shape != (0, 0):
            library._store = VectorStore.from_block(vectors)
            # A vector with a value that is not a finite number, or with no value but zero,
            # would be left out of every result without an error, so a file that holds one
            # is refused. The lengths are those the store keeps for its searches: they are
            # worked out here, once, and not again by a search. They show which vectors
            # need reading value by value, which is normally none.
            unusable = _count_pointing_nowhere(vectors, library._store.norms())
            if unusable:
                raise LibraryFormatError(
                    f"{unusable} of the {len(vectors)} vectors in {location} cannot be used: "
                    "every value of a vector must be a finite number, and one of them not zero"
                )
        return library

    def _attach_vector(self, key: str | int, vector: mx.array) -> None:
        """Give a track the vector that analysis found for it, and mark the track analysed.

        The vector is kept as it is given, and as a rule it is not evaluated here. The
        exception is a vector that fills a chunk of the vector store, or its tail: the store
        then has MLX work out that chunk or block at once, this vector with it, so the call
        waits for the device. The first vector a library is given settles how many values
        every later one must have. When an error is raised, the library is left as it was.

        Args:
            key: The key of the track. Its type is not checked.
            vector: A one-dimensional float32 array. It is kept as given, not copied.

        Raises:
            KeyError: If no track in the library has this key.
            ValueError: If the track already has a vector, or if `vector` is not
                one-dimensional with as many values as the vectors already here.
        """
        track = self._tracks.by_key(key)
        # A second vector would leave the first in the store, still found by a search.
        if track.row is not None:
            raise ValueError(f"the track {key!r} already has a vector")
        # A new store is kept only once it has taken the vector, so that a vector it turns
        # away does not settle the length of the ones to come.
        store = VectorStore(vector.size) if self._store is None else self._store
        row = store.add(vector)
        self._store = store
        self._tracks.set_row(key, row)
        track.state = TrackState.ANALYSED

    def _discard_analysis(self, keys: Iterable[str | int]) -> None:
        """Make tracks pending and discard the vectors they have.

        A track that is pending already stays so. The work grows with the number of keys,
        apart from the compaction that `_drop_rows` may carry out.

        Args:
            keys: The keys of the tracks. Each is the key of a track in the library.
        """
        rows: list[int | None] = []
        for key in keys:
            self._tracks.by_key(key).state = TrackState.PENDING
            rows.append(self._tracks.clear_row(key))
        self._drop_rows(rows)

    def _drop_rows(self, rows: Iterable[int | None]) -> None:
        """Drop rows that no track has any more from the vector store, then compact it if due.

        Dropping a row moves nothing, so it costs the same however many vectors there are.
        Once more than half the rows of the store are dead, the store is rebuilt with only
        the vectors that tracks still have, in the order of those tracks, and the tracks
        are told their new rows. That work grows with the number of rows in the store, and
        it comes at most once for all the rows given here.

        Args:
            rows: The row each track had, or `None` for a track that had no vector.
        """
        store = self._store
        if store is None:
            return
        for row in rows:
            if row is not None:
                store.drop(row)
        if store.needs_compaction:
            self._compact(store)

    def _compact(self, store: VectorStore) -> None:
        """Rebuild the store with only the vectors that tracks have, in the order of the tracks.

        The tracks are told their new rows. The work grows with the number of rows in the
        store.

        What the tracks will hold is made ready before the store is touched, so an error or
        an interruption before the store is rebuilt leaves store and tracks as they were.
        Once the store is rebuilt, the tracks are given their new rows even when that step
        is interrupted: it is then done once more to its end, and only after that does the
        interruption go on its way. A second interruption during that repeat is not caught.

        The compaction leaves nothing in the store for MLX to work out later, so what it
        leaves can be searched from another thread than the one that compacted.
        """
        rows = self._tracks.rows()
        plan = self._tracks.plan_rows({old: new for new, old in enumerate(rows)})
        store.compact(rows)
        # The store has its new rows now, so the tracks have to get theirs whatever happens.
        try:
            self._tracks.apply_rows(plan)
        except BaseException:
            # Applying the plan only assigns what it holds, so doing it again is harmless.
            self._tracks.apply_rows(plan)
            raise
        # The lengths of the new block are still a computation, which MLX could only carry
        # out on this thread: a search from another thread would fail. They are worked out
        # here and not in the compaction, which still held the old blocks. Store and tracks
        # are in step by now, so an interruption at this point does no harm.
        store.work_out_block_norms()

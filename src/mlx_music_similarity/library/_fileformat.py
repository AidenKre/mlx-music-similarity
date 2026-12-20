"""The saved file: how a library is laid out as arrays, and how it is written and read."""

import json
import os
from collections.abc import Iterable, Sequence
from importlib.metadata import version
from itertools import accumulate, pairwise
from pathlib import Path
from secrets import token_hex
from typing import NamedTuple

import mlx.core as mx

from mlx_music_similarity._mlx import load_safetensors, to_list, uint8_from_bytes
from mlx_music_similarity.errors import LibraryFormatError
from mlx_music_similarity.library._tracks import Track, TrackState, TrackTable
from mlx_music_similarity.methods._base import Method, rebuild_method

FORMAT = "mlx-music-similarity-library"
"""What the header of a library file gives as its format."""

FORMAT_VERSION = 1
"""The version of the layout that `write_library` writes."""

# The name the package is installed under, which its version is looked up by.
_DISTRIBUTION = "mlx-music-similarity"

# Every array of a library file: the type of its elements and how many dimensions it has.
_LAYOUT: dict[str, tuple[mx.Dtype, int]] = {
    "vectors": (mx.float32, 2),
    "analysed": (mx.uint8, 1),
    "keys_utf8": (mx.uint8, 1),
    "keys_end": (mx.int64, 1),
    "key_is_int": (mx.uint8, 1),
    "paths_bytes": (mx.uint8, 1),
    "paths_end": (mx.int64, 1),
}


def pack_text(texts: Sequence[bytes]) -> tuple[mx.array, mx.array]:
    """Return byte strings as one run of bytes and the position where each string stops.

    Args:
        texts: The byte strings, in the order to keep.

    Returns:
        A uint8 array holding the bytes of every string, one string straight after another,
        and an int64 array with one entry for each string: how many bytes there are up to
        and including that string's last one.
    """
    ends = mx.array(list(accumulate(map(len, texts))), dtype=mx.int64)
    return uint8_from_bytes(b"".join(texts)), ends


def unpack_text(joined: mx.array, ends: mx.array) -> list[bytes]:
    """Return the byte strings that `pack_text` turned into this pair of arrays.

    This evaluates both arrays, once each.

    Args:
        joined: The uint8 array of every string's bytes.
        ends: The integer array giving the position in `joined` where each string stops.

    Raises:
        ValueError: If `pack_text` could not have given these ends for these bytes: one of
            them is below zero or below the one before it, or the last is not the number
            of bytes.
    """
    data = bytes(memoryview(joined))
    stops = [0, *to_list(ends, int)]
    # Starting from zero and never going down, no stop is below zero; ending at the number
    # of bytes, none is past it. So every string is cut where the stops say.
    if stops != sorted(stops) or stops[-1] != len(data):
        raise ValueError(f"the ends of the strings do not divide up the {len(data)} bytes")
    return [data[start:end] for start, end in pairwise(stops)]


def write_library(
    path: Path, tracks: Iterable[Track], vectors: mx.array, method: Method | None
) -> None:
    """Write a library to the file at `path`, in place of whatever file is there.

    The file is complete under another name in the same folder before it takes the name
    `path`, so anything reading `path` finds the file that was there or the new one, never
    part of one. When an error is raised, the file that was at `path` is as it was and
    nothing else is left in the folder. The file is named exactly `path`: no extension is
    added to it.

    Args:
        path: Where the file is to be.
        tracks: The tracks, in the order of the library. They are gone through once, and
            only the key, the path and the state of each are read.
        vectors: A float32 array with one vector per line: the vectors of the analysed
            tracks, in the order of those tracks. When no track is analysed it has no lines.
            It is written as given, without being checked against `tracks`.
        method: The method the vectors came from, of which the header records the name, the
            version and each setting, or `None` to have the header say that there is no
            method. It is written as given too: a caller passes `None` exactly when no
            track is analysed.

    Raises:
        UnicodeEncodeError: If a key or a path cannot be turned into bytes. Nothing has
            been written then.
        TypeError: If a setting of `method` is not a string, a number or a boolean, or
            something else that JSON can hold. Nothing has been written then.
        OSError: If the file cannot be written or moved to `path`.
        RuntimeError: If MLX cannot write the arrays.
    """
    keys: list[bytes] = []
    paths: list[bytes] = []
    # One byte for each track, so that each run of flags becomes an array in one copy.
    key_is_int = bytearray()
    analysed = bytearray()
    for track in tracks:
        key = track.key
        # A key of a class derived from `int` or `str` may print as something else than
        # the number or the text it is. What is written is the key itself, since that is
        # what the library finds the track by.
        text = int.__repr__(key) if isinstance(key, int) else str.__str__(key)
        keys.append(text.encode())
        paths.append(os.fsencode(track.path))
        key_is_int.append(isinstance(key, int))
        analysed.append(track.state is TrackState.ANALYSED)
    keys_utf8, keys_end = pack_text(keys)
    paths_bytes, paths_end = pack_text(paths)
    arrays = {
        "vectors": vectors,
        "analysed": uint8_from_bytes(analysed),
        "keys_utf8": keys_utf8,
        "keys_end": keys_end,
        "key_is_int": uint8_from_bytes(key_is_int),
        "paths_bytes": paths_bytes,
        "paths_end": paths_end,
    }
    recorded = None
    if method is not None:
        recorded = {
            "name": method.name,
            "version": method.version,
            "settings": dict(method.settings),
        }
    metadata = {
        "format": FORMAT,
        "format_version": str(FORMAT_VERSION),
        "package_version": version(_DISTRIBUTION),
        "method": json.dumps(recorded),
    }
    _replace_file(path, arrays, metadata)


class LibraryFile(NamedTuple):
    """What a library file holds, as `read_library` gives it.

    Attributes:
        tracks: The tracks, in the order of the file.
        vectors: The vectors of the analysed tracks, one to a line.
        method: The method the header records, or None if it records none.
    """

    tracks: TrackTable
    vectors: mx.array
    method: Method | None


def read_library(path: Path) -> LibraryFile:
    """Read the library that `write_library` wrote to the file at `path`.

    The paths of the tracks are taken as the file gives them: nothing is looked up in the
    file system, so the audio files need not be there. Arrays and header entries that this
    version does not know are passed over.

    Args:
        path: The file to read.

    Returns:
        The tracks, their vectors, and the method the header records. The tracks are in the
        order of the file, each with the state it was written with. The analysed ones have
        the rows 0, 1, 2 and so on in that order, and the row of a track is the line of its
        vector in the array, which is float32 with one vector per line and as many lines as
        there are analysed tracks. The method is equal to the one that was written, with
        the version it had then, whichever version this package has. It is `None` when the
        header says that there is no method. It is not checked against the tracks: either
        can be there without the other.

    Raises:
        OSError: If the file cannot be opened: for instance, there is no file at `path`, or it
            is a folder, or reading it is not permitted.
        LibraryFormatError: If the file can be opened and is not a library file that this
            version can read: it is not a safetensors file, it is some other safetensors
            file, it was written in a later version of the format, its contents do not
            fit together as a library, or its method cannot be made again: no method is
            registered under the name, or the method has no such setting, or does not
            accept the value of one.
    """
    # MLX raises the same error for a file it cannot open as for one it cannot make sense
    # of, so the file is opened here first: past this, a failed load is down to the contents.
    with open(path, "rb"):
        pass
    try:
        arrays, metadata = load_safetensors(path)
    except RuntimeError as error:
        raise LibraryFormatError(f"{path} is not a library file: {error}") from error
    if metadata.get("format") != FORMAT:
        raise LibraryFormatError(
            f"{path} is not a library file: its header gives the format as "
            f"{metadata.get('format')!r}, not {FORMAT!r}"
        )
    try:
        format_version = int(metadata["format_version"])
    except (KeyError, ValueError) as error:
        raise LibraryFormatError(
            f"{path} does not say which version of the library format it is in"
        ) from error
    if format_version > FORMAT_VERSION:
        raise LibraryFormatError(
            f"{path} is in version {format_version} of the library format, and this version "
            f"of the package reads no further than version {FORMAT_VERSION}"
        )
    missing = [name for name in _LAYOUT if name not in arrays]
    if missing:
        raise LibraryFormatError(f"{path} lacks these arrays: {', '.join(missing)}")
    try:
        return LibraryFile(*_rebuilt(arrays), _recorded_method(metadata["method"]))
    except Exception as error:
        raise LibraryFormatError(f"{path} does not hold a library: {error}") from error


def _rebuilt(arrays: dict[str, mx.array]) -> tuple[TrackTable, mx.array]:
    """Return the tracks and the vectors that the arrays of a library file stand for.

    Whatever goes wrong here means that the arrays do not fit together as a library. The
    work in Python is a fixed amount for each track, and MLX is not called once per track.
    """
    for name, (dtype, dimensions) in _LAYOUT.items():
        array = arrays[name]
        if array.dtype != dtype or array.ndim != dimensions:
            raise ValueError(
                f"the array {name} is {array.dtype} with {array.ndim} dimensions, "
                f"not {dtype} with {dimensions}"
            )
    table = TrackTable()
    row = 0
    # Each array is read out whole before the loop. A flag is one byte, so a run of flags
    # is read as bytes. Arrays that differ in length are caught by the strict `zip`.
    for key_text, path_bytes, is_int, has_vector in zip(
        unpack_text(arrays["keys_utf8"], arrays["keys_end"]),
        unpack_text(arrays["paths_bytes"], arrays["paths_end"]),
        bytes(memoryview(arrays["key_is_int"])),
        bytes(memoryview(arrays["analysed"])),
        strict=True,
    ):
        text = key_text.decode()
        key = int(text) if is_int else text
        # The table turns away a key or a path that an earlier track has.
        # Most of the time it takes to load a large library is spent on this line: a `Path`
        # is made for every track, and the table hashes it so as to find the track by its
        # path. Finding tracks by the text of their paths would save both. Not yet tried.
        track = table.add(key, Path(os.fsdecode(path_bytes)))
        if has_vector:
            track.state = TrackState.ANALYSED
            table.set_row(key, row)
            row += 1
    vectors = arrays["vectors"]
    if vectors.shape[0] != row:
        raise ValueError(f"there are {vectors.shape[0]} vectors for {row} analysed tracks")
    return table, vectors


def _recorded_method(entry: str) -> Method | None:
    """Return the method that a header entry records, or `None` if it records that there is none.

    Whatever goes wrong here means that the entry does not record a method of this package.
    A setting the entry leaves out has its default value, so a file written before the
    method had that setting can be read.
    """
    recorded = json.loads(entry)
    if recorded is None:
        return None
    name, version, settings = recorded["name"], recorded["version"], recorded["settings"]
    # A bool is an int to `isinstance`, and no version.
    if not isinstance(name, str) or type(version) is not int or not isinstance(settings, dict):
        raise TypeError(
            "the method is not recorded as a name, a whole number for the version and "
            f"settings under their names: {entry}"
        )
    return rebuild_method(name, version, settings)


def _replace_file(path: Path, arrays: dict[str, mx.array], metadata: dict[str, str]) -> None:
    """Put a safetensors file of `arrays` and `metadata` at `path`, all at once or not at all."""
    # MLX adds ".safetensors" to a name that does not end with it, so the name written to
    # ends with it already. It is in the folder of `path` because a file can only be moved
    # onto `path` in one step from the same file system.
    temporary = path.parent / f".{token_hex(8)}.safetensors"
    try:
        mx.save_safetensors(temporary, arrays, metadata)
        # Were the name moved first, a crash could leave `path` naming a file whose
        # contents never reached the disk.
        with open(temporary, "rb") as written:
            os.fsync(written.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

"""The saved file: text packed into arrays and back, the file as written, and the file as read."""

import os
from collections.abc import Iterable
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
import pytest

from mlx_music_similarity._mlx import load_safetensors, to_list
from mlx_music_similarity.errors import (
    DuplicateKeyError,
    DuplicatePathError,
    LibraryFormatError,
)
from mlx_music_similarity.library._fileformat import (
    pack_text,
    read_library,
    unpack_text,
    write_library,
)
from mlx_music_similarity.library._tracks import Track, TrackState, TrackTable

# The values written are exactly representable in float32, so this only allows for rounding
# in the comparison itself.
TOLERANCE = 1e-6

ARRAY_NAMES = {
    "vectors",
    "analysed",
    "keys_utf8",
    "keys_end",
    "key_is_int",
    "paths_bytes",
    "paths_end",
}
# The arrays that hold one flag for each track.
FLAGS = ["analysed", "key_is_int"]
# The arrays that say where each key and each path stops.
ENDS = ["keys_end", "paths_end"]


def some_tracks() -> list[Track]:
    """Three tracks: a str key, an int key, and a str key with the text of the int one."""
    return [
        Track("ä-side", Path("/music/ä.flac"), 0, TrackState.ANALYSED, 0),
        Track(44, Path(os.fsdecode(b"/music/caf\xe9.mp3")), 1),
        Track("44", Path("/music/c.ogg"), 2, TrackState.ANALYSED, 1),
    ]


def some_vectors() -> mx.array:
    """The vectors of the two analysed tracks of `some_tracks`, in their order."""
    return mx.array([[1.0, 0.0, -2.5], [0.5, 0.25, 4.0]])


def no_vectors() -> mx.array:
    """What a library without an analysed track has for vectors."""
    return mx.zeros((0, 3))


def pending_tracks() -> list[Track]:
    """Three pending tracks with str keys, which no cut of their bytes turns into bad text."""
    return [
        Track("a", Path("/music/a.flac"), 0),
        Track("bb", Path("/music/bb.flac"), 1),
        Track("ccc", Path("/music/ccc.flac"), 2),
    ]


def written(
    folder: Path, tracks: Iterable[Track], vectors: mx.array
) -> tuple[dict[str, mx.array], dict[str, str]]:
    """Write a library file into `folder` and return its arrays and its header entries."""
    target = folder / "library"
    write_library(target, tracks, vectors, method=None)
    return load_safetensors(target)


def read_back(
    folder: Path, tracks: Iterable[Track], vectors: mx.array
) -> tuple[TrackTable, mx.array]:
    """Write a library file into `folder` and return the tracks and vectors read from it."""
    target = folder / "library"
    write_library(target, tracks, vectors, method=None)
    table, read, _ = read_library(target)
    return table, read


def saved(folder: Path, arrays: dict[str, mx.array], metadata: dict[str, str]) -> Path:
    """Write arrays and header entries into `folder` as given, unchecked, and return the file."""
    target = folder / "made-by-hand.safetensors"
    mx.save_safetensors(str(target), arrays, metadata)
    return target


def test_byte_strings_are_laid_one_after_another_as_uint8() -> None:
    joined, _ = pack_text([b"ab", b"c", b"def"])

    assert joined.dtype == mx.uint8
    assert joined.tolist() == list(b"abcdef")


def test_each_byte_string_gets_the_int64_position_where_it_ends() -> None:
    _, ends = pack_text([b"ab", b"c", b"def"])

    assert ends.dtype == mx.int64
    assert ends.tolist() == [2, 3, 6]


def test_packed_byte_strings_unpack_unchanged() -> None:
    texts = [b"ab", b"c", b"def"]

    assert unpack_text(*pack_text(texts)) == texts


def test_empty_strings_round_trip_wherever_they_sit() -> None:
    texts = [b"", b"ab", b"", b"", b"c", b""]

    assert unpack_text(*pack_text(texts)) == texts


def test_list_of_only_empty_strings_round_trips() -> None:
    texts = [b"", b""]

    assert unpack_text(*pack_text(texts)) == texts


def test_empty_list_packs_into_two_empty_arrays() -> None:
    joined, ends = pack_text([])

    assert (joined.dtype, joined.shape) == (mx.uint8, (0,))
    assert (ends.dtype, ends.shape) == (mx.int64, (0,))


def test_empty_list_round_trips() -> None:
    assert unpack_text(*pack_text([])) == []


def test_non_ascii_text_round_trips() -> None:
    texts = ["héllo".encode(), "音楽".encode(), "naïve ≈ 🎵".encode()]

    assert unpack_text(*pack_text(texts)) == texts


def test_bytes_that_are_not_valid_utf8_round_trip() -> None:
    texts = [b"\xff\xfe", b"caf\xe9", b"\x00"]

    assert unpack_text(*pack_text(texts)) == texts


def test_unpacking_refuses_an_end_before_the_end_of_the_string_ahead_of_it() -> None:
    joined, _ = pack_text([b"ab", b"c", b"def"])

    with pytest.raises(ValueError):
        unpack_text(joined, mx.array([3, 2, 6], dtype=mx.int64))


def test_unpacking_refuses_an_end_below_zero() -> None:
    joined, _ = pack_text([b"ab", b"c", b"def"])

    with pytest.raises(ValueError):
        unpack_text(joined, mx.array([-1, 3, 6], dtype=mx.int64))


def test_unpacking_refuses_ends_that_run_past_the_bytes() -> None:
    joined, _ = pack_text([b"ab", b"c", b"def"])

    with pytest.raises(ValueError):
        unpack_text(joined, mx.array([2, 3, 7], dtype=mx.int64))


def test_unpacking_refuses_ends_that_stop_before_the_last_byte() -> None:
    joined, _ = pack_text([b"ab", b"c", b"def"])

    with pytest.raises(ValueError):
        unpack_text(joined, mx.array([2, 3, 5], dtype=mx.int64))


def test_unpacking_refuses_bytes_when_there_are_no_ends() -> None:
    joined, _ = pack_text([b"ab"])

    with pytest.raises(ValueError):
        unpack_text(joined, mx.array([], dtype=mx.int64))


@pytest.mark.parametrize(
    "name",
    [
        "library.safetensors",
        "library",
        "library.mmslib",
        "library.tar.gz",
        ".library",
        "LIBRARY.SAFETENSORS",
    ],
)
def test_file_appears_at_exactly_the_given_path(tmp_path: Path, name: str) -> None:
    target = tmp_path / name

    write_library(target, some_tracks(), some_vectors(), method=None)

    assert list(tmp_path.iterdir()) == [target]


def test_existing_file_is_replaced(tmp_path: Path) -> None:
    target = tmp_path / "library"
    target.write_bytes(b"what was here before")

    write_library(target, some_tracks(), some_vectors(), method=None)

    arrays, _ = load_safetensors(target)
    assert set(arrays) == ARRAY_NAMES
    assert list(tmp_path.iterdir()) == [target]


def test_arrays_are_first_written_to_a_safetensors_name_in_the_folder_of_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "library"
    written_to: list[Path] = []
    save = mx.save_safetensors

    def recording_save(file: Path, arrays: dict[str, mx.array], metadata: dict[str, str]) -> None:
        written_to.append(Path(file))
        save(file, arrays, metadata)

    monkeypatch.setattr(mx, "save_safetensors", recording_save)

    write_library(target, some_tracks(), some_vectors(), method=None)

    [temporary] = written_to
    assert temporary != target
    assert temporary.parent == tmp_path
    assert temporary.suffix == ".safetensors"


def test_file_is_flushed_to_disk_before_it_takes_the_name_of_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "library"
    steps: list[tuple[str, int]] = []
    fsync, replace = os.fsync, os.replace

    def recording_fsync(descriptor: int) -> None:
        steps.append(("flushed", os.fstat(descriptor).st_ino))
        fsync(descriptor)

    def recording_replace(source: Path, destination: Path) -> None:
        steps.append(("renamed", os.stat(source).st_ino))
        replace(source, destination)

    monkeypatch.setattr(os, "fsync", recording_fsync)
    monkeypatch.setattr(os, "replace", recording_replace)

    write_library(target, some_tracks(), some_vectors(), method=None)

    # A rename keeps the file's number, so all three are the same file.
    file_number = target.stat().st_ino
    assert steps == [("flushed", file_number), ("renamed", file_number)]


@pytest.mark.usefixtures("cut_the_write_short")
def test_failed_write_leaves_the_previous_file_as_it_was(tmp_path: Path) -> None:
    target = tmp_path / "library"
    target.write_bytes(b"what was here before")

    with pytest.raises(OSError, match="the write was cut short"):
        write_library(target, some_tracks(), some_vectors(), method=None)

    assert target.read_bytes() == b"what was here before"


@pytest.mark.usefixtures("cut_the_write_short")
def test_failed_write_leaves_no_temporary_file(tmp_path: Path) -> None:
    target = tmp_path / "library"
    target.write_bytes(b"what was here before")

    with pytest.raises(OSError, match="the write was cut short"):
        write_library(target, some_tracks(), some_vectors(), method=None)

    assert list(tmp_path.iterdir()) == [target]


def test_write_stopped_by_ctrl_c_leaves_the_previous_file_and_no_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "library"
    target.write_bytes(b"what was here before")

    def interrupt(file: Path, arrays: dict[str, mx.array], metadata: dict[str, str]) -> None:
        Path(file).write_bytes(b"half a file")
        raise KeyboardInterrupt

    monkeypatch.setattr(mx, "save_safetensors", interrupt)

    with pytest.raises(KeyboardInterrupt):
        write_library(target, some_tracks(), some_vectors(), method=None)

    assert list(tmp_path.iterdir()) == [target]
    assert target.read_bytes() == b"what was here before"


def test_failed_rename_leaves_no_temporary_file(tmp_path: Path) -> None:
    # A file cannot take the name of a folder, so the last step fails by itself.
    target = tmp_path / "library"
    target.mkdir()

    with pytest.raises(OSError):
        write_library(target, some_tracks(), some_vectors(), method=None)

    assert list(tmp_path.iterdir()) == [target]
    assert list(target.iterdir()) == []


def test_header_holds_exactly_the_four_entries(tmp_path: Path) -> None:
    _, metadata = written(tmp_path, some_tracks(), some_vectors())

    assert set(metadata) == {"format", "format_version", "package_version", "method"}


def test_header_names_the_format(tmp_path: Path) -> None:
    _, metadata = written(tmp_path, some_tracks(), some_vectors())

    assert metadata["format"] == "mlx-music-similarity-library"


def test_header_gives_the_format_version(tmp_path: Path) -> None:
    _, metadata = written(tmp_path, some_tracks(), some_vectors())

    assert metadata["format_version"] == "1"


def test_header_gives_the_version_of_the_installed_package(tmp_path: Path) -> None:
    _, metadata = written(tmp_path, some_tracks(), some_vectors())

    assert metadata["package_version"] == version("mlx-music-similarity")


def test_header_gives_no_method_as_json_null(tmp_path: Path) -> None:
    _, metadata = written(tmp_path, some_tracks(), some_vectors())

    assert metadata["method"] == "null"


def test_file_holds_exactly_the_seven_arrays(tmp_path: Path) -> None:
    arrays, _ = written(tmp_path, some_tracks(), some_vectors())

    assert set(arrays) == ARRAY_NAMES


def test_vectors_are_stored_as_float32_with_a_row_for_each_analysed_track(tmp_path: Path) -> None:
    arrays, _ = written(tmp_path, some_tracks(), some_vectors())

    vectors = arrays["vectors"]
    assert (vectors.dtype, vectors.shape) == (mx.float32, (2, 3))
    assert vectors.flatten().tolist() == pytest.approx(
        [1.0, 0.0, -2.5, 0.5, 0.25, 4.0], abs=TOLERANCE
    )


def test_analysed_flags_mark_the_tracks_that_have_a_vector(tmp_path: Path) -> None:
    arrays, _ = written(tmp_path, some_tracks(), some_vectors())

    assert arrays["analysed"].dtype == mx.uint8
    assert arrays["analysed"].tolist() == [1, 0, 1]


def test_keys_are_stored_as_utf8_text_in_the_order_of_the_tracks(tmp_path: Path) -> None:
    arrays, _ = written(tmp_path, some_tracks(), some_vectors())

    assert (arrays["keys_utf8"].dtype, arrays["keys_end"].dtype) == (mx.uint8, mx.int64)
    assert unpack_text(arrays["keys_utf8"], arrays["keys_end"]) == [
        "ä-side".encode(),
        b"44",
        b"44",
    ]


def test_int_key_is_told_from_the_str_key_with_the_same_text(tmp_path: Path) -> None:
    arrays, _ = written(tmp_path, some_tracks(), some_vectors())

    assert arrays["key_is_int"].dtype == mx.uint8
    assert arrays["key_is_int"].tolist() == [0, 1, 0]


def test_paths_are_stored_as_file_system_bytes_in_the_order_of_the_tracks(tmp_path: Path) -> None:
    arrays, _ = written(tmp_path, some_tracks(), some_vectors())

    assert (arrays["paths_bytes"].dtype, arrays["paths_end"].dtype) == (mx.uint8, mx.int64)
    assert unpack_text(arrays["paths_bytes"], arrays["paths_end"]) == [
        "/music/ä.flac".encode(),
        b"/music/caf\xe9.mp3",
        b"/music/c.ogg",
    ]


def test_track_table_is_written_in_its_own_order(tmp_path: Path) -> None:
    table = TrackTable()
    for key in ("second", "first", "third"):
        table.add(key, Path(f"/music/{key}.flac"))

    arrays, _ = written(tmp_path, table, no_vectors())

    assert unpack_text(arrays["keys_utf8"], arrays["keys_end"]) == [b"second", b"first", b"third"]


def test_library_without_analysed_tracks_is_written_with_no_vector_rows(tmp_path: Path) -> None:
    tracks = [Track("a", Path("/music/a.flac"), 0), Track("b", Path("/music/b.flac"), 1)]

    arrays, _ = written(tmp_path, tracks, no_vectors())

    assert (arrays["vectors"].dtype, arrays["vectors"].shape) == (mx.float32, (0, 3))
    assert arrays["analysed"].tolist() == [0, 0]


def test_library_without_tracks_is_written_as_seven_empty_arrays(tmp_path: Path) -> None:
    arrays, _ = written(tmp_path, [], no_vectors())

    assert {name: (array.dtype, array.shape) for name, array in arrays.items()} == {
        "vectors": (mx.float32, (0, 3)),
        "analysed": (mx.uint8, (0,)),
        "keys_utf8": (mx.uint8, (0,)),
        "keys_end": (mx.int64, (0,)),
        "key_is_int": (mx.uint8, (0,)),
        "paths_bytes": (mx.uint8, (0,)),
        "paths_end": (mx.int64, (0,)),
    }


def test_keys_are_read_in_the_order_of_the_file(tmp_path: Path) -> None:
    table, _ = read_back(tmp_path, some_tracks(), some_vectors())

    assert [track.key for track in table] == ["ä-side", 44, "44"]


def test_int_key_and_str_key_with_the_same_text_are_read_as_an_int_and_a_str(
    tmp_path: Path,
) -> None:
    table, _ = read_back(tmp_path, some_tracks(), some_vectors())

    assert [type(track.key) for track in table] == [str, int, str]


class Named(int):
    """A whole number that prints as a name, as a member of an enumeration may."""

    def __str__(self) -> str:
        """Return a name that no `int` can be read from."""
        return f"number-{int(self)}"


class Shown(str):
    """Text that prints as other text than it holds."""

    def __str__(self) -> str:
        """Return text that is not the text of the key."""
        return "shown"


def test_int_key_that_prints_as_a_name_is_read_back_as_the_plain_int(tmp_path: Path) -> None:
    tracks = [
        Track(Named(7), Path("/music/a.flac"), 0),
        Track(Named(-44), Path("/music/b.flac"), 1),
    ]

    table = read_back(tmp_path, tracks, no_vectors())[0]

    assert [(type(track.key), track.key) for track in table] == [(int, 7), (int, -44)]


def test_str_key_that_prints_as_other_text_is_read_back_with_the_text_it_holds(
    tmp_path: Path,
) -> None:
    tracks = [Track(Shown("held"), Path("/music/a.flac"), 0)]

    table = read_back(tmp_path, tracks, no_vectors())[0]

    assert [(type(track.key), track.key) for track in table] == [(str, "held")]


def test_paths_are_read_as_they_were_stored(tmp_path: Path) -> None:
    table, _ = read_back(tmp_path, some_tracks(), some_vectors())

    assert [track.path for track in table] == [
        Path("/music/ä.flac"),
        Path(os.fsdecode(b"/music/caf\xe9.mp3")),
        Path("/music/c.ogg"),
    ]


def test_path_is_not_looked_up_in_the_file_system_when_it_is_read(tmp_path: Path) -> None:
    # Were the path resolved again, the link would be followed and the name would change.
    (tmp_path / "moved.flac").touch()
    (tmp_path / "link.flac").symlink_to(tmp_path / "moved.flac")
    stored = tmp_path / "link.flac"

    table, _ = read_back(tmp_path, [Track("a", stored, 0)], no_vectors())

    assert table.by_key("a").path == stored


def test_states_are_read_back(tmp_path: Path) -> None:
    table, _ = read_back(tmp_path, some_tracks(), some_vectors())

    assert [track.state for track in table] == [
        TrackState.ANALYSED,
        TrackState.PENDING,
        TrackState.ANALYSED,
    ]


def test_analysed_tracks_get_the_rows_of_the_vectors_in_their_order(tmp_path: Path) -> None:
    table, _ = read_back(tmp_path, some_tracks(), some_vectors())

    assert [track.row for track in table] == [0, None, 1]


def test_track_is_found_by_the_row_it_was_read_with(tmp_path: Path) -> None:
    table, _ = read_back(tmp_path, some_tracks(), some_vectors())

    assert [table.by_row(row).key for row in (0, 1)] == ["ä-side", "44"]


def test_vectors_are_read_back_as_one_float32_array(tmp_path: Path) -> None:
    _, vectors = read_back(tmp_path, some_tracks(), some_vectors())

    assert (vectors.dtype, vectors.shape) == (mx.float32, (2, 3))
    assert vectors.flatten().tolist() == pytest.approx(
        [1.0, 0.0, -2.5, 0.5, 0.25, 4.0], abs=TOLERANCE
    )


def test_library_without_tracks_is_read_as_no_tracks_and_no_vector_rows(tmp_path: Path) -> None:
    table, vectors = read_back(tmp_path, [], no_vectors())

    assert list(table) == []
    assert (vectors.dtype, vectors.shape) == (mx.float32, (0, 3))


def test_library_of_only_pending_tracks_is_read_back(tmp_path: Path) -> None:
    table, vectors = read_back(tmp_path, pending_tracks(), no_vectors())

    assert list(table) == pending_tracks()
    assert (vectors.dtype, vectors.shape) == (mx.float32, (0, 3))


def test_file_with_an_array_this_version_does_not_know_is_read(tmp_path: Path) -> None:
    arrays, metadata = written(tmp_path, some_tracks(), some_vectors())
    arrays["added_later"] = mx.zeros((5,))

    table, _, _ = read_library(saved(tmp_path, arrays, metadata))

    assert [track.key for track in table] == ["ä-side", 44, "44"]


def test_file_with_a_header_entry_this_version_does_not_know_is_read(tmp_path: Path) -> None:
    arrays, metadata = written(tmp_path, some_tracks(), some_vectors())
    metadata["added_later"] = "something"

    table, _, _ = read_library(saved(tmp_path, arrays, metadata))

    assert [track.key for track in table] == ["ä-side", 44, "44"]


def test_path_where_there_is_no_file_is_not_a_format_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_library(tmp_path / "nothing-here")


def test_folder_is_not_a_format_error(tmp_path: Path) -> None:
    with pytest.raises(IsADirectoryError):
        read_library(tmp_path)


@pytest.mark.skipif(os.geteuid() == 0, reason="the superuser can open a file of any mode")
def test_file_that_cannot_be_opened_is_not_a_format_error(tmp_path: Path) -> None:
    target = tmp_path / "library"
    write_library(target, some_tracks(), some_vectors(), method=None)
    target.chmod(0)

    with pytest.raises(PermissionError):
        read_library(target)


def test_arbitrary_bytes_are_refused(tmp_path: Path) -> None:
    target = tmp_path / "library"
    target.write_bytes(b"this was never a library file, only some text")

    with pytest.raises(LibraryFormatError, match="is not a library file"):
        read_library(target)


def test_empty_file_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "library"
    target.write_bytes(b"")

    with pytest.raises(LibraryFormatError, match="is not a library file"):
        read_library(target)


def test_library_file_cut_short_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "library"
    write_library(target, some_tracks(), some_vectors(), method=None)
    whole = target.read_bytes()
    target.write_bytes(whole[: len(whole) - 10])

    with pytest.raises(LibraryFormatError, match="is not a library file"):
        read_library(target)


def test_safetensors_file_without_a_format_name_is_refused(tmp_path: Path) -> None:
    arrays, metadata = written(tmp_path, some_tracks(), some_vectors())
    del metadata["format"]

    with pytest.raises(LibraryFormatError, match="format as None"):
        read_library(saved(tmp_path, arrays, metadata))


def test_safetensors_file_with_another_format_name_is_refused(tmp_path: Path) -> None:
    arrays, metadata = written(tmp_path, some_tracks(), some_vectors())
    metadata["format"] = "some-other-format"

    with pytest.raises(LibraryFormatError, match="some-other-format"):
        read_library(saved(tmp_path, arrays, metadata))


def test_file_of_a_later_format_version_is_refused(tmp_path: Path) -> None:
    arrays, metadata = written(tmp_path, some_tracks(), some_vectors())
    metadata["format_version"] = "2"

    with pytest.raises(LibraryFormatError, match="version 2"):
        read_library(saved(tmp_path, arrays, metadata))


def test_file_without_a_format_version_is_refused(tmp_path: Path) -> None:
    arrays, metadata = written(tmp_path, some_tracks(), some_vectors())
    del metadata["format_version"]

    with pytest.raises(LibraryFormatError, match="which version"):
        read_library(saved(tmp_path, arrays, metadata))


def test_file_whose_format_version_is_not_a_number_is_refused(tmp_path: Path) -> None:
    arrays, metadata = written(tmp_path, some_tracks(), some_vectors())
    metadata["format_version"] = "one"

    with pytest.raises(LibraryFormatError, match="which version"):
        read_library(saved(tmp_path, arrays, metadata))


@pytest.mark.parametrize("name", sorted(ARRAY_NAMES))
def test_file_that_lacks_one_of_the_arrays_is_refused(tmp_path: Path, name: str) -> None:
    arrays, metadata = written(tmp_path, some_tracks(), some_vectors())
    del arrays[name]

    with pytest.raises(LibraryFormatError, match=f"lacks these arrays: {name}"):
        read_library(saved(tmp_path, arrays, metadata))


@pytest.mark.parametrize("name", FLAGS)
def test_file_with_fewer_flags_than_tracks_is_refused(tmp_path: Path, name: str) -> None:
    arrays, metadata = written(tmp_path, pending_tracks(), no_vectors())
    arrays[name] = arrays[name][:2]

    with pytest.raises(LibraryFormatError, match="does not hold a library"):
        read_library(saved(tmp_path, arrays, metadata))


@pytest.mark.parametrize("name", FLAGS)
def test_file_with_more_flags_than_tracks_is_refused(tmp_path: Path, name: str) -> None:
    arrays, metadata = written(tmp_path, pending_tracks(), no_vectors())
    arrays[name] = mx.zeros((4,), dtype=mx.uint8)

    with pytest.raises(LibraryFormatError, match="does not hold a library"):
        read_library(saved(tmp_path, arrays, metadata))


def test_file_with_fewer_keys_than_paths_is_refused(tmp_path: Path) -> None:
    arrays, metadata = written(tmp_path, pending_tracks(), no_vectors())
    arrays["keys_utf8"], arrays["keys_end"] = pack_text([b"a", b"bb"])

    with pytest.raises(LibraryFormatError, match="does not hold a library"):
        read_library(saved(tmp_path, arrays, metadata))


def test_file_with_fewer_paths_than_keys_is_refused(tmp_path: Path) -> None:
    arrays, metadata = written(tmp_path, pending_tracks(), no_vectors())
    arrays["paths_bytes"], arrays["paths_end"] = pack_text([b"/music/a.flac", b"/music/bb.flac"])

    with pytest.raises(LibraryFormatError, match="does not hold a library"):
        read_library(saved(tmp_path, arrays, metadata))


def test_file_with_more_vector_rows_than_analysed_tracks_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "library"
    write_library(target, some_tracks(), mx.zeros((3, 3)), method=None)

    with pytest.raises(LibraryFormatError, match="does not hold a library"):
        read_library(target)


def test_file_with_fewer_vector_rows_than_analysed_tracks_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "library"
    write_library(target, some_tracks(), mx.zeros((1, 3)), method=None)

    with pytest.raises(LibraryFormatError, match="does not hold a library"):
        read_library(target)


def test_file_with_a_key_twice_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "library"
    tracks = [Track(44, Path("/music/a.flac"), 0), Track(44, Path("/music/b.flac"), 1)]
    write_library(target, tracks, no_vectors(), method=None)

    with pytest.raises(LibraryFormatError) as raised:
        read_library(target)

    assert isinstance(raised.value.__cause__, DuplicateKeyError)


def test_file_with_a_path_twice_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "library"
    tracks = [Track("a", Path("/music/a.flac"), 0), Track("b", Path("/music/a.flac"), 1)]
    write_library(target, tracks, no_vectors(), method=None)

    with pytest.raises(LibraryFormatError) as raised:
        read_library(target)

    assert isinstance(raised.value.__cause__, DuplicatePathError)


def test_file_with_a_key_that_is_not_valid_utf8_is_refused(tmp_path: Path) -> None:
    arrays, metadata = written(tmp_path, [Track("a", Path("/music/a.flac"), 0)], no_vectors())
    arrays["keys_utf8"] = mx.array([0xFF], dtype=mx.uint8)

    with pytest.raises(LibraryFormatError) as raised:
        read_library(saved(tmp_path, arrays, metadata))

    assert isinstance(raised.value.__cause__, UnicodeDecodeError)


def test_file_with_an_int_key_whose_text_is_not_a_number_is_refused(tmp_path: Path) -> None:
    arrays, metadata = written(tmp_path, [Track("a", Path("/music/a.flac"), 0)], no_vectors())
    arrays["key_is_int"] = mx.array([1], dtype=mx.uint8)

    with pytest.raises(LibraryFormatError, match="does not hold a library"):
        read_library(saved(tmp_path, arrays, metadata))


@pytest.mark.parametrize("name", ENDS)
def test_file_with_an_end_before_the_end_of_the_text_ahead_of_it_is_refused(
    tmp_path: Path, name: str
) -> None:
    arrays, metadata = written(tmp_path, pending_tracks(), no_vectors())
    first, second, third = to_list(arrays[name], int)
    arrays[name] = mx.array([second, first, third], dtype=mx.int64)

    with pytest.raises(LibraryFormatError, match="does not hold a library"):
        read_library(saved(tmp_path, arrays, metadata))


@pytest.mark.parametrize("name", ENDS)
def test_file_with_an_end_below_zero_is_refused(tmp_path: Path, name: str) -> None:
    arrays, metadata = written(tmp_path, pending_tracks(), no_vectors())
    _, second, third = to_list(arrays[name], int)
    arrays[name] = mx.array([-1, second, third], dtype=mx.int64)

    with pytest.raises(LibraryFormatError, match="does not hold a library"):
        read_library(saved(tmp_path, arrays, metadata))


@pytest.mark.parametrize("name", ENDS)
def test_file_with_ends_that_run_past_the_text_is_refused(tmp_path: Path, name: str) -> None:
    arrays, metadata = written(tmp_path, pending_tracks(), no_vectors())
    first, second, third = to_list(arrays[name], int)
    arrays[name] = mx.array([first, second, third + 1], dtype=mx.int64)

    with pytest.raises(LibraryFormatError, match="does not hold a library"):
        read_library(saved(tmp_path, arrays, metadata))


@pytest.mark.parametrize("name", ENDS)
def test_file_with_ends_that_stop_before_the_last_byte_of_the_text_is_refused(
    tmp_path: Path, name: str
) -> None:
    arrays, metadata = written(tmp_path, pending_tracks(), no_vectors())
    first, second, third = to_list(arrays[name], int)
    arrays[name] = mx.array([first, second, third - 1], dtype=mx.int64)

    with pytest.raises(LibraryFormatError, match="does not hold a library"):
        read_library(saved(tmp_path, arrays, metadata))


@pytest.mark.parametrize("name", sorted(ARRAY_NAMES))
def test_file_with_an_array_of_another_element_type_is_refused(tmp_path: Path, name: str) -> None:
    arrays, metadata = written(tmp_path, pending_tracks(), no_vectors())
    # No array of the format holds int32.
    arrays[name] = arrays[name].astype(mx.int32)

    with pytest.raises(LibraryFormatError, match="does not hold a library"):
        read_library(saved(tmp_path, arrays, metadata))


@pytest.mark.parametrize("name", sorted(ARRAY_NAMES))
def test_file_with_an_array_of_another_number_of_dimensions_is_refused(
    tmp_path: Path, name: str
) -> None:
    arrays, metadata = written(tmp_path, pending_tracks(), no_vectors())
    arrays[name] = mx.expand_dims(arrays[name], 0)

    with pytest.raises(LibraryFormatError, match="does not hold a library"):
        read_library(saved(tmp_path, arrays, metadata))


def test_library_is_read_as_its_tracks_its_vectors_and_its_method_by_name(tmp_path: Path) -> None:
    target = tmp_path / "library"
    write_library(target, some_tracks(), some_vectors(), method=None)

    loaded = read_library(target)

    assert isinstance(loaded.tracks, TrackTable)
    assert loaded.vectors.shape == some_vectors().shape
    assert loaded.method is None

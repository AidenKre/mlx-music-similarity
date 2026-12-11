"""Adding a batch of tracks to a library: what is added, what is turned away, and the report.

Every test runs inside a temporary folder, so the paths here are written relative to it.
"""

from collections.abc import Callable, Iterator
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from mlx_music_similarity import AddReport, DuplicateKeyError, DuplicatePathError, Library

# The types of the helpers that the conftest files hand out.
type Kinds = Callable[[AddReport], dict[str | int, type[Exception]]]


@pytest.fixture(autouse=True)
def music(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Work in a folder that holds three files and a folder. There is no `missing.flac` in it."""
    for name in ["held.flac", "new.flac", "other.flac"]:
        (tmp_path / name).touch()
    (tmp_path / "albums").mkdir()
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def lib() -> Library:
    """A library with one track: `held.flac`, under the key "held"."""
    library = Library()
    library.add_track("held.flac", key="held")
    return library


def keys_and_paths(lib: Library) -> list[tuple[str | int, Path]]:
    """Return the key and path of each track the library holds, read from its table."""
    return [(track.key, track.path) for track in lib._tracks]


def test_returns_an_add_report(lib: Library) -> None:
    assert isinstance(lib.add_tracks(["new.flac"]), AddReport)


def test_iterable_of_paths_adds_each_track_under_its_path_as_passed() -> None:
    lib = Library()
    lib.add_tracks(["new.flac", Path("albums/../other.flac")])
    assert keys_and_paths(lib) == [
        ("new.flac", Path("new.flac").resolve()),
        ("albums/../other.flac", Path("other.flac").resolve()),
    ]


def test_iterator_of_paths_is_accepted() -> None:
    lib = Library()
    lib.add_tracks(iter(["new.flac", "other.flac"]))
    assert keys_and_paths(lib) == [
        ("new.flac", Path("new.flac").resolve()),
        ("other.flac", Path("other.flac").resolve()),
    ]


def test_mapping_adds_each_path_under_its_key() -> None:
    lib = Library()
    batch: dict[str | int, str | Path] = {"song-43": "new.flac", 44: Path("other.flac")}
    lib.add_tracks(batch)
    assert keys_and_paths(lib) == [
        ("song-43", Path("new.flac").resolve()),
        (44, Path("other.flac").resolve()),
    ]


def test_mapping_that_is_not_a_dict_is_accepted() -> None:
    lib = Library()
    lib.add_tracks(MappingProxyType({"song-43": "new.flac"}))
    assert keys_and_paths(lib) == [("song-43", Path("new.flac").resolve())]


def test_added_lists_the_keys_of_an_iterable_in_input_order(lib: Library) -> None:
    report = lib.add_tracks(["other.flac", "new.flac"])
    assert report.added == ["other.flac", "new.flac"]


def test_added_lists_the_keys_of_a_mapping_in_input_order(lib: Library) -> None:
    batch: dict[str | int, str] = {2: "other.flac", 1: "new.flac"}
    report = lib.add_tracks(batch)
    assert report.added == [2, 1]


def test_failed_is_empty_when_every_track_is_added(lib: Library) -> None:
    report = lib.add_tracks(["new.flac", "other.flac"])
    assert report.failed == {}


@pytest.mark.parametrize(
    ("path", "key", "error"),
    [
        ("new.flac", "held", DuplicateKeyError),
        ("held.flac", "new", DuplicatePathError),
        ("missing.flac", "new", FileNotFoundError),
        ("albums", "new", IsADirectoryError),
    ],
    ids=["duplicate key", "duplicate path", "missing file", "directory"],
)
def test_failed_maps_the_given_key_to_the_error_add_track_raises(
    lib: Library, path: str, key: str, error: type[Exception], kinds: Kinds
) -> None:
    report = lib.add_tracks({key: path})
    assert kinds(report) == {key: error}


def test_failed_maps_the_given_key_to_permission_error_for_an_unreadable_file(
    lib: Library, make_every_file_unreadable: Callable[[], None], kinds: Kinds
) -> None:
    make_every_file_unreadable()
    report = lib.add_tracks({"new": "new.flac"})
    assert kinds(report) == {"new": PermissionError}


def test_failed_maps_the_path_as_passed_when_no_key_is_given(lib: Library, kinds: Kinds) -> None:
    report = lib.add_tracks(["albums/../missing.flac"])
    assert kinds(report) == {"albums/../missing.flac": FileNotFoundError}


def test_failed_maps_the_text_of_a_path_object_when_no_key_is_given(
    lib: Library, kinds: Kinds
) -> None:
    report = lib.add_tracks([Path("missing.flac")])
    assert kinds(report) == {"missing.flac": FileNotFoundError}


def test_failed_error_has_the_message_add_track_gives(lib: Library) -> None:
    with pytest.raises(FileNotFoundError) as raised:
        lib.add_track("missing.flac", key="new")
    report = lib.add_tracks({"new": "missing.flac"})
    assert str(report.failed["new"]) == str(raised.value)


@pytest.mark.parametrize(
    "path", ["loop.flac", "null\0.flac"], ids=["symlink loop", "null character"]
)
def test_path_that_cannot_be_resolved_fails_and_the_tracks_around_it_are_added(
    lib: Library, path: str
) -> None:
    Path("loop.flac").symlink_to("loop.flac")
    report = lib.add_tracks(["new.flac", path, "other.flac"])
    assert (report.added, list(report.failed)) == (["new.flac", "other.flac"], [path])
    assert isinstance(report.failed[path], OSError)


def test_file_whose_name_starts_with_a_tilde_is_added_by_its_bare_name(lib: Library) -> None:
    Path("~b.flac").touch()
    report = lib.add_tracks(["new.flac", "~b.flac", "other.flac"])
    assert (report.added, report.failed) == (["new.flac", "~b.flac", "other.flac"], {})


def test_added_lists_the_valid_tracks_when_others_fail(lib: Library) -> None:
    report = lib.add_tracks(["missing.flac", "new.flac", "albums", "other.flac"])
    assert report.added == ["new.flac", "other.flac"]


def test_valid_tracks_are_in_the_library_when_others_fail(lib: Library) -> None:
    lib.add_tracks(["missing.flac", "new.flac", "albums", "other.flac"])
    assert keys_and_paths(lib) == [
        ("held", Path("held.flac").resolve()),
        ("new.flac", Path("new.flac").resolve()),
        ("other.flac", Path("other.flac").resolve()),
    ]


class Titled:
    """A path-like whose text, and so its default key, is the same whatever file it leads to."""

    def __init__(self, file: str) -> None:
        self._file = file

    def __fspath__(self) -> str:
        return self._file

    def __str__(self) -> str:
        return "titled"


def test_key_that_fails_twice_in_a_batch_keeps_the_later_error(lib: Library, kinds: Kinds) -> None:
    report = lib.add_tracks([Titled("missing.flac"), Titled("albums")])
    assert kinds(report) == {"titled": IsADirectoryError}


def test_key_repeated_in_a_batch_is_added_once_then_fails_as_duplicate_key(
    lib: Library, kinds: Kinds
) -> None:
    report = lib.add_tracks(["new.flac", "new.flac"])
    assert (report.added, kinds(report)) == (["new.flac"], {"new.flac": DuplicateKeyError})


def test_path_repeated_in_a_batch_is_added_once_then_fails_as_duplicate_path(
    lib: Library, kinds: Kinds
) -> None:
    report = lib.add_tracks({"first": "new.flac", "second": "albums/../new.flac"})
    assert (report.added, kinds(report)) == (["first"], {"second": DuplicatePathError})


class BytesLocation:
    """A path-like object that gives its path as bytes."""

    def __fspath__(self) -> bytes:
        return b"other.flac"


# Each wrong item comes after one that could be added, so that an early stop would show.
MALFORMED = [
    pytest.param("new.flac", id="bare str"),
    pytest.param(Path("new.flac"), id="bare path"),
    pytest.param(7, id="not iterable"),
    pytest.param(["new.flac", 7], id="path of a wrong type"),
    pytest.param({"new": "new.flac", "other": 7}, id="path of a wrong type in a mapping"),
    pytest.param(["new.flac", BytesLocation()], id="path-like that gives bytes"),
    pytest.param(
        {"new": "new.flac", "other": BytesLocation()}, id="path-like that gives bytes in a mapping"
    ),
    pytest.param({"new": "new.flac", 1.5: "other.flac"}, id="float mapping key"),
    pytest.param({"new": "new.flac", True: "other.flac"}, id="bool mapping key"),
    pytest.param({"new": "new.flac", None: "other.flac"}, id="None mapping key"),
]


@pytest.mark.parametrize("batch", MALFORMED)
def test_malformed_call_raises_type_error(lib: Library, batch: Any) -> None:
    with pytest.raises(TypeError):
        lib.add_tracks(batch)


@pytest.mark.parametrize("batch", MALFORMED)
def test_malformed_call_adds_nothing(lib: Library, batch: Any) -> None:
    before = keys_and_paths(lib)
    with pytest.raises(TypeError):
        lib.add_tracks(batch)
    assert keys_and_paths(lib) == before


def test_iterator_is_read_to_its_end_before_anything_is_added(lib: Library) -> None:
    before = keys_and_paths(lib)
    paths: Iterator[Any] = iter(["new.flac", 7])
    with pytest.raises(TypeError):
        lib.add_tracks(paths)
    assert keys_and_paths(lib) == before


@pytest.mark.parametrize("name", ["added", "failed"])
def test_report_attribute_cannot_be_reassigned(lib: Library, name: str) -> None:
    report = lib.add_tracks(["new.flac"])
    with pytest.raises(AttributeError):
        setattr(report, name, None)


@pytest.mark.parametrize("name", ["added", "failed"])
def test_report_attribute_cannot_be_deleted(lib: Library, name: str) -> None:
    report = lib.add_tracks(["new.flac"])
    with pytest.raises(AttributeError):
        delattr(report, name)


def test_report_cannot_be_given_a_new_attribute(lib: Library) -> None:
    report = lib.add_tracks(["new.flac"])
    name = "extra"
    with pytest.raises(AttributeError):
        setattr(report, name, None)


# The next three pass when run whatever the annotations say. What they pin is that the type
# checker, which also goes over the tests, accepts each of these ways of writing a batch.


def test_dict_typed_with_int_keys_is_accepted(lib: Library) -> None:
    batch: dict[int, str] = {7: "new.flac"}
    assert lib.add_tracks(batch).added == [7]


def test_dict_typed_with_str_keys_and_path_values_is_accepted(lib: Library) -> None:
    batch: dict[str, Path] = {"new": Path("new.flac")}
    assert lib.add_tracks(batch).added == ["new"]


def test_dict_of_str_and_int_keys_written_in_the_call_is_accepted(lib: Library) -> None:
    assert lib.add_tracks({"new": "new.flac", 7: "other.flac"}).added == ["new", 7]

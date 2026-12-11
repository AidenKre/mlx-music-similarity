"""Pointing a track of a library at another file.

Every test runs inside a temporary folder, so the paths here are written relative to it.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest

from mlx_music_similarity import DuplicatePathError, Library
from mlx_music_similarity.library._tracks import TrackState


@pytest.fixture(autouse=True)
def music(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Work in a folder that holds four files and a folder. There is no `missing.flac` in it."""
    for name in ["held.flac", "new.flac", "other.flac", "last.flac"]:
        (tmp_path / name).touch()
    (tmp_path / "albums").mkdir()
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def lib() -> Library:
    """A library with three tracks, under the keys "zebra", 1 and "apple" in that order.

    The track 1, which is `held.flac`, has been analysed. No track has `new.flac`.
    """
    library = Library()
    library.add_track("other.flac", key="zebra")
    library.add_track("held.flac", key=1)
    library.add_track("last.flac", key="apple")
    # Stand in for analysis, which nothing public can do yet.
    library._attach_vector(1, mx.array([1.0, 0.0, 0.0]))
    return library


def tracks(lib: Library) -> list[tuple[str | int, Path, TrackState]]:
    """Return what the library holds, read from its table: nothing public lists the states."""
    return [(track.key, track.path, track.state) for track in lib._tracks]


def test_stored_path_becomes_the_new_one(lib: Library, tmp_path: Path) -> None:
    lib.set_path(1, "new.flac")
    assert lib.get_path(1) == tmp_path.resolve() / "new.flac"


def test_new_path_is_stored_absolute_however_it_was_written(lib: Library, tmp_path: Path) -> None:
    lib.set_path(1, "albums/../new.flac")
    assert lib.get_path(1) == tmp_path.resolve() / "new.flac"


def test_new_path_may_be_a_path_object(lib: Library, tmp_path: Path) -> None:
    lib.set_path(1, Path("new.flac"))
    assert lib.get_path(1) == tmp_path.resolve() / "new.flac"


def test_file_whose_name_starts_with_a_tilde_is_taken_by_its_bare_name(
    lib: Library, tmp_path: Path
) -> None:
    Path("~b.flac").touch()
    lib.set_path(1, "~b.flac")
    assert lib.get_path(1) == tmp_path.resolve() / "~b.flac"


def test_track_keeps_its_position_among_the_others(lib: Library) -> None:
    lib.set_path(1, "new.flac")
    assert list(lib) == ["zebra", 1, "apple"]


def test_key_that_was_the_text_of_the_old_path_is_kept() -> None:
    lib = Library()
    lib.add_track("held.flac")
    lib.set_path("held.flac", "new.flac")
    assert list(lib) == ["held.flac"]


def test_old_path_can_be_added_under_another_key(lib: Library, tmp_path: Path) -> None:
    lib.set_path(1, "new.flac")
    lib.add_track("held.flac", key="again")
    assert lib.get_path("again") == tmp_path.resolve() / "held.flac"


def test_new_path_cannot_be_added_under_another_key(lib: Library) -> None:
    lib.set_path(1, "new.flac")
    with pytest.raises(DuplicatePathError):
        lib.add_track("new.flac", key="again")


def test_analysed_track_becomes_pending_by_default(lib: Library) -> None:
    lib.set_path(1, "new.flac")
    assert list(lib.pending()) == ["zebra", 1, "apple"]


def test_analysed_track_stays_analysed_when_its_analysis_is_kept(lib: Library) -> None:
    lib.set_path(1, "new.flac", keep_analysis=True)
    assert list(lib.pending()) == ["zebra", "apple"]


def test_pending_track_stays_pending_when_its_analysis_is_kept(lib: Library) -> None:
    lib.set_path("zebra", "new.flac", keep_analysis=True)
    assert list(lib.pending()) == ["zebra", "apple"]


@pytest.mark.parametrize("path", ["held.flac", "albums/../held.flac"], ids=["same", "respelled"])
def test_setting_the_path_a_track_already_has_is_allowed(
    lib: Library, tmp_path: Path, path: str
) -> None:
    lib.set_path(1, path)
    assert lib.get_path(1) == tmp_path.resolve() / "held.flac"


def test_track_set_to_the_path_it_already_has_still_owns_that_path(lib: Library) -> None:
    lib.set_path(1, "held.flac")
    with pytest.raises(DuplicatePathError):
        lib.add_track("held.flac", key="again")


def test_setting_the_path_it_already_has_makes_an_analysed_track_pending(lib: Library) -> None:
    lib.set_path(1, lib.get_path(1))
    assert list(lib.pending()) == ["zebra", 1, "apple"]


# True and 1.0 are equal to the key 1, which is in the library, and have the same hash.
@pytest.mark.parametrize(
    "key",
    [True, 1.0, b"zebra", None, ["zebra"]],
    ids=["bool", "float", "bytes", "None", "unhashable"],
)
def test_key_of_a_wrong_type_raises_type_error(lib: Library, key: Any) -> None:
    with pytest.raises(TypeError):
        lib.set_path(key, "new.flac")


@pytest.mark.parametrize("path", [7, None, b"new.flac"], ids=["int", "None", "bytes"])
def test_path_of_a_wrong_type_raises_type_error(lib: Library, path: Any) -> None:
    with pytest.raises(TypeError):
        lib.set_path(1, path)


@pytest.mark.parametrize("keep_analysis", [1, 0, "yes", None], ids=["1", "0", "str", "None"])
def test_keep_analysis_that_is_not_a_bool_raises_type_error(
    lib: Library, keep_analysis: Any
) -> None:
    with pytest.raises(TypeError):
        lib.set_path(1, "new.flac", keep_analysis=keep_analysis)


def test_keep_analysis_given_by_position_is_rejected(lib: Library) -> None:
    set_path: Any = lib.set_path
    with pytest.raises(TypeError):
        set_path(1, "new.flac", True)


def test_key_that_is_not_in_the_library_raises_key_error(lib: Library) -> None:
    with pytest.raises(KeyError):
        lib.set_path("absent", "new.flac")


def test_path_of_a_different_track_raises_duplicate_path(lib: Library) -> None:
    with pytest.raises(DuplicatePathError):
        lib.set_path(1, "other.flac")


def test_another_spelling_of_the_path_of_a_different_track_raises_duplicate_path(
    lib: Library,
) -> None:
    with pytest.raises(DuplicatePathError):
        lib.set_path(1, "albums/../other.flac")


def test_missing_file_raises_file_not_found(lib: Library) -> None:
    with pytest.raises(FileNotFoundError):
        lib.set_path(1, "missing.flac")


@pytest.mark.parametrize(
    "path", ["loop.flac", "null\0.flac"], ids=["symlink loop", "null character"]
)
def test_path_that_cannot_be_resolved_raises_os_error(lib: Library, path: str) -> None:
    Path("loop.flac").symlink_to("loop.flac")
    with pytest.raises(OSError):
        lib.set_path(1, path)


def test_directory_raises_is_a_directory(lib: Library) -> None:
    with pytest.raises(IsADirectoryError):
        lib.set_path(1, "albums")


def test_unreadable_file_raises_permission_error(
    lib: Library, make_every_file_unreadable: Callable[[], None]
) -> None:
    make_every_file_unreadable()
    with pytest.raises(PermissionError):
        lib.set_path(1, "new.flac")


@pytest.mark.parametrize(
    ("key", "path", "keep_analysis"),
    [(1.5, "new.flac", False), ("absent", 7, False), ("absent", "new.flac", "yes")],
    ids=["key", "path", "keep_analysis"],
)
def test_wrong_type_is_reported_before_unknown_key(
    lib: Library, key: Any, path: Any, keep_analysis: Any
) -> None:
    with pytest.raises(TypeError):
        lib.set_path(key, path, keep_analysis=keep_analysis)


def test_wrong_keep_analysis_type_is_reported_before_a_path_that_cannot_be_resolved(
    lib: Library,
) -> None:
    keep_analysis: Any = "yes"
    with pytest.raises(TypeError):
        lib.set_path(1, "null\0.flac", keep_analysis=keep_analysis)


@pytest.mark.parametrize(
    "path", ["loop.flac", "null\0.flac"], ids=["symlink loop", "null character"]
)
def test_unknown_key_is_reported_before_a_path_that_cannot_be_resolved(
    lib: Library, path: str
) -> None:
    Path("loop.flac").symlink_to("loop.flac")
    with pytest.raises(KeyError):
        lib.set_path("absent", path)


def test_unknown_key_is_reported_before_duplicate_path(lib: Library) -> None:
    with pytest.raises(KeyError):
        lib.set_path("absent", "other.flac")


def test_duplicate_path_is_reported_before_missing_file(lib: Library) -> None:
    Path("other.flac").unlink()
    with pytest.raises(DuplicatePathError):
        lib.set_path(1, "other.flac")


def test_missing_file_is_reported_before_unreadable_file(
    lib: Library, make_every_file_unreadable: Callable[[], None]
) -> None:
    make_every_file_unreadable()
    with pytest.raises(FileNotFoundError):
        lib.set_path(1, "missing.flac")


def test_directory_is_reported_before_unreadable_file(
    lib: Library, make_every_file_unreadable: Callable[[], None]
) -> None:
    make_every_file_unreadable()
    with pytest.raises(IsADirectoryError):
        lib.set_path(1, "albums")


@pytest.mark.parametrize(
    ("key", "path", "keep_analysis", "error"),
    [
        (1.5, "new.flac", False, TypeError),
        (1, 7, False, TypeError),
        (1, "new.flac", "yes", TypeError),
        ("absent", "new.flac", False, KeyError),
        (1, "other.flac", False, DuplicatePathError),
        (1, "missing.flac", False, FileNotFoundError),
        (1, "albums", False, IsADirectoryError),
    ],
    ids=[
        "wrong key type",
        "wrong path type",
        "wrong keep_analysis type",
        "unknown key",
        "duplicate path",
        "missing file",
        "directory",
    ],
)
def test_rejected_path_leaves_the_library_unchanged(
    lib: Library, key: Any, path: Any, keep_analysis: Any, error: type[Exception]
) -> None:
    before = tracks(lib)
    with pytest.raises(error):
        lib.set_path(key, path, keep_analysis=keep_analysis)
    assert tracks(lib) == before


def test_unreadable_file_leaves_the_library_unchanged(
    lib: Library, make_every_file_unreadable: Callable[[], None]
) -> None:
    before = tracks(lib)
    make_every_file_unreadable()
    with pytest.raises(PermissionError):
        lib.set_path(1, "new.flac")
    assert tracks(lib) == before

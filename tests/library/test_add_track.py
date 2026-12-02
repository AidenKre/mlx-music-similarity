"""Adding one track to a library: the key it is given, and the tracks that are turned away.

Every test runs inside a temporary folder, so the paths here are written relative to it.
"""

from pathlib import Path
from typing import Any

import pytest

from mlx_music_similarity import DuplicateKeyError, DuplicatePathError, Library
from mlx_music_similarity.library._tracks import TrackState


@pytest.fixture(autouse=True)
def music(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Work in a folder that holds two files and a folder. There is no `missing.flac` in it."""
    for name in ["held.flac", "new.flac"]:
        (tmp_path / name).touch()
    (tmp_path / "albums").mkdir()
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def lib() -> Library:
    """A library with one track: `held.flac`, under the key "held"."""
    library = Library()
    library.add_track("held.flac", key="held")
    return library


def tracks(lib: Library) -> list[tuple[str | int, Path, TrackState]]:
    """Return what the library holds, read from its table: nothing public lists it yet."""
    return [(track.key, track.path, track.state) for track in lib._tracks]


def make_every_file_unreadable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand in for the readability check, so that no test depends on file modes."""
    monkeypatch.setattr("mlx_music_similarity.library._library._is_readable", lambda path: False)


@pytest.mark.parametrize("key", ["song-42", 42], ids=["str", "int"])
def test_returns_the_given_key(lib: Library, key: str | int) -> None:
    assert lib.add_track("new.flac", key=key) == key


def test_returns_the_path_as_passed_when_no_key_is_given(lib: Library) -> None:
    assert lib.add_track("albums/../new.flac") == "albums/../new.flac"


def test_returns_the_text_of_a_path_object_when_no_key_is_given(lib: Library) -> None:
    assert lib.add_track(Path("new.flac")) == "new.flac"


@pytest.mark.parametrize("key", [True, 1.5, b"song"], ids=["bool", "float", "bytes"])
def test_key_of_a_wrong_type_raises_type_error(lib: Library, key: Any) -> None:
    with pytest.raises(TypeError):
        lib.add_track("new.flac", key=key)


@pytest.mark.parametrize("path", [7, None, b"new.flac"], ids=["int", "None", "bytes"])
def test_path_of_a_wrong_type_raises_type_error(lib: Library, path: Any) -> None:
    with pytest.raises(TypeError):
        lib.add_track(path, key="new")


def test_key_already_in_the_library_raises_duplicate_key(lib: Library) -> None:
    with pytest.raises(DuplicateKeyError):
        lib.add_track("new.flac", key="held")


def test_default_key_already_in_the_library_raises_duplicate_key() -> None:
    lib = Library()
    lib.add_track("held.flac", key="new.flac")
    with pytest.raises(DuplicateKeyError):
        lib.add_track("new.flac")


def test_path_already_in_the_library_raises_duplicate_path(lib: Library) -> None:
    with pytest.raises(DuplicatePathError):
        lib.add_track("held.flac", key="new")


def test_another_spelling_of_a_path_in_the_library_raises_duplicate_path(lib: Library) -> None:
    with pytest.raises(DuplicatePathError):
        lib.add_track("albums/../held.flac", key="new")


def test_missing_file_raises_file_not_found(lib: Library) -> None:
    with pytest.raises(FileNotFoundError):
        lib.add_track("missing.flac", key="new")


def test_directory_raises_is_a_directory(lib: Library) -> None:
    with pytest.raises(IsADirectoryError):
        lib.add_track("albums", key="new")


def test_unreadable_file_raises_permission_error(
    lib: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_every_file_unreadable(monkeypatch)
    with pytest.raises(PermissionError):
        lib.add_track("new.flac", key="new")


def test_wrong_key_type_is_reported_before_wrong_path_type(lib: Library) -> None:
    path: Any = 7
    key: Any = 1.5
    # Both are a TypeError, so only the message tells which check came first.
    with pytest.raises(TypeError, match="key"):
        lib.add_track(path, key=key)


def test_wrong_key_type_is_reported_before_duplicate_key() -> None:
    lib = Library()
    lib.add_track("held.flac", key=1)
    # True equals 1 and hashes the same, so a lookup made first would find the key 1.
    with pytest.raises(TypeError):
        lib.add_track("new.flac", key=True)


def test_wrong_path_type_is_reported_before_duplicate_key(lib: Library) -> None:
    path: Any = 7
    with pytest.raises(TypeError):
        lib.add_track(path, key="held")


def test_duplicate_key_is_reported_before_duplicate_path(lib: Library) -> None:
    with pytest.raises(DuplicateKeyError):
        lib.add_track("held.flac", key="held")


def test_duplicate_path_is_reported_before_missing_file(lib: Library) -> None:
    Path("held.flac").unlink()
    with pytest.raises(DuplicatePathError):
        lib.add_track("held.flac", key="new")


def test_missing_file_is_reported_before_unreadable_file(
    lib: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_every_file_unreadable(monkeypatch)
    with pytest.raises(FileNotFoundError):
        lib.add_track("missing.flac", key="new")


def test_directory_is_reported_before_unreadable_file(
    lib: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_every_file_unreadable(monkeypatch)
    with pytest.raises(IsADirectoryError):
        lib.add_track("albums", key="new")


@pytest.mark.parametrize(
    ("path", "key", "error"),
    [
        ("new.flac", 1.5, TypeError),
        (7, "new", TypeError),
        ("new.flac", "held", DuplicateKeyError),
        ("held.flac", "new", DuplicatePathError),
        ("missing.flac", "new", FileNotFoundError),
        ("albums", "new", IsADirectoryError),
    ],
    ids=[
        "wrong key type",
        "wrong path type",
        "duplicate key",
        "duplicate path",
        "missing file",
        "directory",
    ],
)
def test_rejected_track_leaves_the_library_unchanged(
    lib: Library, path: Any, key: Any, error: type[Exception]
) -> None:
    before = tracks(lib)
    with pytest.raises(error):
        lib.add_track(path, key=key)
    assert tracks(lib) == before


def test_unreadable_file_leaves_the_library_unchanged(
    lib: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = tracks(lib)
    make_every_file_unreadable(monkeypatch)
    with pytest.raises(PermissionError):
        lib.add_track("new.flac", key="new")
    assert tracks(lib) == before


def test_key_given_by_position_is_rejected(lib: Library) -> None:
    add_track: Any = lib.add_track
    with pytest.raises(TypeError):
        add_track("new.flac", "new")

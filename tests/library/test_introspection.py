"""Looking at what a library holds: its size, its keys, the path of a track, and its method.

Every test runs inside a temporary folder, so the paths here are written relative to it.
"""

from pathlib import Path
from typing import Any

import pytest

from mlx_music_similarity import Library


@pytest.fixture(autouse=True)
def music(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Work in a folder that holds three files and a folder."""
    for name in ["held.flac", "new.flac", "other.flac"]:
        (tmp_path / name).touch()
    (tmp_path / "albums").mkdir()
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def lib() -> Library:
    """A library with two tracks: `held.flac` under the key "held", then `new.flac` under 1."""
    library = Library()
    library.add_track("held.flac", key="held")
    library.add_track("new.flac", key=1)
    return library


def test_len_of_a_new_library_is_zero() -> None:
    assert len(Library()) == 0


def test_len_counts_the_tracks(lib: Library) -> None:
    assert len(lib) == 2


@pytest.mark.parametrize("key", ["held", 1], ids=["str", "int"])
def test_present_key_is_in_the_library(lib: Library, key: str | int) -> None:
    assert key in lib


@pytest.mark.parametrize("key", ["absent", 2], ids=["str", "int"])
def test_absent_key_is_not_in_the_library(lib: Library, key: str | int) -> None:
    assert key not in lib


# True and 1.0 are equal to the key 1, which is in the library, and have the same hash.
@pytest.mark.parametrize(
    "key",
    [True, 1.0, b"held", None, ("held",), ["held"]],
    ids=["bool", "float", "bytes", "None", "tuple", "unhashable"],
)
def test_key_of_a_wrong_type_is_not_in_the_library(lib: Library, key: Any) -> None:
    assert key not in lib


def test_iterating_yields_the_keys_in_library_order() -> None:
    lib = Library()
    lib.add_track("other.flac", key="zebra")
    lib.add_track("held.flac", key=7)
    lib.add_track("new.flac", key="apple")
    assert list(lib) == ["zebra", 7, "apple"]


def test_get_path_returns_the_stored_path(tmp_path: Path) -> None:
    lib = Library()
    lib.add_track("albums/../new.flac", key="new")
    assert lib.get_path("new") == tmp_path.resolve() / "new.flac"


def test_get_path_of_an_unknown_key_raises_key_error(lib: Library) -> None:
    with pytest.raises(KeyError):
        lib.get_path("absent")


@pytest.mark.parametrize(
    "key",
    [True, 1.0, b"held", None, ["held"]],
    ids=["bool", "float", "bytes", "None", "unhashable"],
)
def test_get_path_of_a_key_of_a_wrong_type_raises_type_error(lib: Library, key: Any) -> None:
    with pytest.raises(TypeError):
        lib.get_path(key)


def test_method_is_none(lib: Library) -> None:
    assert lib.method is None


def test_method_cannot_be_assigned(lib: Library) -> None:
    name = "method"
    with pytest.raises(AttributeError):
        setattr(lib, name, None)

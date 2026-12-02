"""Taking a track out of a library.

Every test runs inside a temporary folder, so the paths here are written relative to it.
"""

from pathlib import Path
from typing import Any

import pytest

from mlx_music_similarity import Library


@pytest.fixture(autouse=True)
def music(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Work in a folder that holds three files."""
    for name in ["held.flac", "new.flac", "other.flac"]:
        (tmp_path / name).write_bytes(b"not really audio")
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def lib() -> Library:
    """A library with three tracks, under the keys "zebra", 1 and "apple" in that order."""
    library = Library()
    library.add_track("other.flac", key="zebra")
    library.add_track("held.flac", key=1)
    library.add_track("new.flac", key="apple")
    return library


def test_removed_track_is_no_longer_in_the_library(lib: Library) -> None:
    lib.remove(1)
    assert 1 not in lib


def test_removing_a_track_keeps_the_others_in_their_order(lib: Library) -> None:
    lib.remove("zebra")
    assert list(lib) == [1, "apple"]


def test_removed_key_and_path_can_be_added_again(lib: Library, tmp_path: Path) -> None:
    lib.remove(1)
    lib.add_track("held.flac", key=1)
    assert lib.get_path(1) == tmp_path.resolve() / "held.flac"


def test_removing_an_unknown_key_raises_key_error(lib: Library) -> None:
    with pytest.raises(KeyError):
        lib.remove("absent")


# True and 1.0 are equal to the key 1, which is in the library, and have the same hash.
@pytest.mark.parametrize(
    "key",
    [True, 1.0, b"zebra", None, ["zebra"]],
    ids=["bool", "float", "bytes", "None", "unhashable"],
)
def test_removing_a_key_of_a_wrong_type_raises_type_error(lib: Library, key: Any) -> None:
    with pytest.raises(TypeError):
        lib.remove(key)


def test_removing_a_track_leaves_its_file_as_it_was(lib: Library, tmp_path: Path) -> None:
    lib.remove(1)
    assert (tmp_path / "held.flac").read_bytes() == b"not really audio"

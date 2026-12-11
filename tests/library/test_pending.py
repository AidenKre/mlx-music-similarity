"""Asking a library which of its tracks have still to be analysed.

Every test runs inside a temporary folder, so the paths here are written relative to it.
"""

from pathlib import Path

import mlx.core as mx
import pytest

from mlx_music_similarity import Library


@pytest.fixture(autouse=True)
def music(tmp_path: Path) -> None:
    """Put four files and a folder in the working folder."""
    for name in ["held.flac", "new.flac", "other.flac", "last.flac"]:
        (tmp_path / name).touch()
    (tmp_path / "albums").mkdir()


def mark_analysed(lib: Library, key: str | int) -> None:
    """Stand in for analysis, which these tests have no need to run: give one track a vector."""
    lib._attach_vector(key, mx.array([1.0, 0.0, 0.0]))


def test_pending_maps_the_key_of_each_pending_track_to_its_stored_path_in_library_order(
    tmp_path: Path,
) -> None:
    lib = Library()
    lib.add_track("other.flac", key="zebra")
    lib.add_track("held.flac", key="done")
    lib.add_track("albums/../new.flac", key=7)
    lib.add_track("last.flac", key="apple")
    mark_analysed(lib, "done")
    folder = tmp_path.resolve()
    assert list(lib.pending().items()) == [
        ("zebra", folder / "other.flac"),
        (7, folder / "new.flac"),
        ("apple", folder / "last.flac"),
    ]


def test_changing_the_returned_dict_does_not_change_the_library(tmp_path: Path) -> None:
    lib = Library()
    lib.add_track("held.flac", key="held")
    lib.add_track("new.flac", key=1)
    pending = lib.pending()
    del pending["held"]
    pending[1] = Path("elsewhere.flac")
    pending["extra"] = Path("other.flac")
    folder = tmp_path.resolve()
    assert list(lib.pending().items()) == [("held", folder / "held.flac"), (1, folder / "new.flac")]

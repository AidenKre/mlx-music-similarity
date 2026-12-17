"""The checks on a file that are made before anything tries to read it."""

from collections.abc import Callable
from pathlib import Path

import pytest

from mlx_music_similarity._files import check_file


def test_file_that_can_be_read_passes(tmp_path: Path) -> None:
    track = tmp_path / "track.flac"
    track.touch()
    check_file(track)


def test_missing_file_raises_file_not_found_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        check_file(tmp_path / "missing.flac")


def test_directory_raises_is_a_directory_error(tmp_path: Path) -> None:
    with pytest.raises(IsADirectoryError):
        check_file(tmp_path)


def test_unreadable_file_raises_permission_error(
    tmp_path: Path, make_every_file_unreadable: Callable[[], None]
) -> None:
    track = tmp_path / "track.flac"
    track.touch()
    make_every_file_unreadable()
    with pytest.raises(PermissionError):
        check_file(track)


def test_missing_file_is_reported_as_missing_and_not_as_unreadable(
    tmp_path: Path, make_every_file_unreadable: Callable[[], None]
) -> None:
    make_every_file_unreadable()
    with pytest.raises(FileNotFoundError):
        check_file(tmp_path / "missing.flac")

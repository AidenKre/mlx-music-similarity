"""Stand-ins shared by the tests of the library."""

from collections.abc import Callable

import pytest


@pytest.fixture
def make_every_file_unreadable(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Give a switch that makes every file count as unreadable from the moment it is called.

    It replaces the readability check, so that no test depends on file modes.
    """

    def switch() -> None:
        monkeypatch.setattr(
            "mlx_music_similarity.library._library._is_readable", lambda path: False
        )

    return switch

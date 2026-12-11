"""The installed package's metadata."""

from importlib.metadata import metadata

PACKAGE = "mlx-music-similarity"


def test_metadata_declares_the_mit_licence() -> None:
    assert metadata(PACKAGE).get("License-Expression") == "MIT"


def test_metadata_names_the_licence_file() -> None:
    assert "LICENSE" in (metadata(PACKAGE).get_all("License-File") or [])

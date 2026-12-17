"""Describing a file a method depends on, and checking a file against the hash pinned for it.

Every hash here is worked out from bytes that the test file states, so none has to be taken
on trust. Nothing is fetched: the addresses are only text.
"""

import hashlib
from collections.abc import Callable
from pathlib import Path

import pytest

from mlx_music_similarity.assets._download import Asset, has_hash

# What a file that passes holds, and the hash pinned for it.
CONTENT = b"the bytes of a file that a method depends on"
HASH = hashlib.sha256(CONTENT).hexdigest()

NAME = "model.safetensors"
ADDRESS = "https://example.org/files/model.safetensors"


def test_file_whose_bytes_have_the_pinned_hash_passes(tmp_path: Path) -> None:
    file = tmp_path / NAME
    file.write_bytes(CONTENT)

    assert has_hash(file, HASH) is True


def test_changed_file_fails(tmp_path: Path) -> None:
    file = tmp_path / NAME
    file.write_bytes(CONTENT + b"!")

    assert has_hash(file, HASH) is False


def test_missing_file_fails(tmp_path: Path) -> None:
    assert has_hash(tmp_path / NAME, HASH) is False


def test_empty_file_fails(tmp_path: Path) -> None:
    file = tmp_path / NAME
    file.touch()

    assert has_hash(file, HASH) is False


def test_folder_fails(tmp_path: Path) -> None:
    folder = tmp_path / NAME
    folder.mkdir()

    assert has_hash(folder, HASH) is False


def test_unreadable_file_fails(
    tmp_path: Path, make_every_file_unreadable: Callable[[], None]
) -> None:
    file = tmp_path / NAME
    file.write_bytes(CONTENT)
    make_every_file_unreadable()

    assert has_hash(file, HASH) is False


def test_file_that_cannot_be_read_to_the_end_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The file is there, may be read and holds the pinned bytes, so only the failure while
    # it is read can make the answer False.
    file = tmp_path / NAME
    file.write_bytes(CONTENT)

    def fail_while_reading(opened: object, algorithm: object) -> None:
        raise OSError("the disk gave an error part of the way through the file")

    monkeypatch.setattr(
        "mlx_music_similarity.assets._download.hashlib.file_digest", fail_while_reading
    )

    assert has_hash(file, HASH) is False


def test_letter_case_of_the_pinned_hash_does_not_matter(tmp_path: Path) -> None:
    file = tmp_path / NAME
    file.write_bytes(CONTENT)
    # The hash of these bytes has letters in it, so its two spellings differ.
    assert HASH.upper() != HASH

    assert has_hash(file, HASH.upper()) is True


def test_asset_is_described_by_a_file_name_an_address_and_a_hash() -> None:
    asset = Asset(name=NAME, url=ADDRESS, sha256=HASH)

    assert (asset.name, asset.url, asset.sha256) == (NAME, ADDRESS, HASH)


@pytest.mark.parametrize("field", ["name", "url", "sha256"])
def test_asset_cannot_be_changed(field: str) -> None:
    asset = Asset(name=NAME, url=ADDRESS, sha256=HASH)

    with pytest.raises(AttributeError):
        setattr(asset, field, getattr(asset, field))


def test_asset_takes_a_hash_written_in_capital_letters() -> None:
    asset = Asset(name=NAME, url=ADDRESS, sha256=HASH.upper())

    assert asset.sha256 == HASH.upper()


@pytest.mark.parametrize(
    "name",
    [
        "",
        ".",
        "..",
        "weights/model.safetensors",
        "../model.safetensors",
        "/model.safetensors",
        "model.safetensors/",
        "weights\\model.safetensors",
    ],
)
def test_asset_refuses_a_file_name_that_is_not_the_name_of_one_file_in_a_folder(
    name: str,
) -> None:
    with pytest.raises(ValueError, match="file name"):
        Asset(name=name, url=ADDRESS, sha256=HASH)


@pytest.mark.parametrize(
    "url",
    [
        "",
        "example.org/files/model.safetensors",
        "http://example.org/files/model.safetensors",
        "ftp://example.org/files/model.safetensors",
        "https://",
        "https:///files/model.safetensors",
    ],
)
def test_asset_refuses_an_address_that_is_not_an_https_one(url: str) -> None:
    with pytest.raises(ValueError, match="address"):
        Asset(name=NAME, url=url, sha256=HASH)


@pytest.mark.parametrize(
    "sha256",
    [
        pytest.param("", id="empty"),
        pytest.param(HASH[:-1], id="one digit short"),
        pytest.param(HASH + "0", id="one digit over"),
        pytest.param("g" + HASH[1:], id="a letter that is not a digit"),
        pytest.param(" " + HASH[1:], id="a space"),
        pytest.param(HASH + "\n", id="a line end after it"),
    ],
)
def test_asset_refuses_a_hash_that_is_not_64_hexadecimal_digits(sha256: str) -> None:
    with pytest.raises(ValueError, match="hash"):
        Asset(name=NAME, url=ADDRESS, sha256=sha256)

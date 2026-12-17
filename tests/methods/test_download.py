"""Fetching the files of a method onto this machine, through the public function.

The methods are the stand-in of the tests, made with the files a test wants it to need. What
fetches is a stand-in too, so nothing comes over the network, and the cache is a folder inside
the temporary folder of the test, which every test is given. Every hash is worked out from
bytes that this file states.

How one file is fetched, checked and put in its place has tests of its own, beside the code
that does it. The tests here are about what the function adds: which method is meant, which
folder and which files are its own, and what it is told when it is done.
"""

import hashlib
import io
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from mlx_music_similarity import MissingWeightsError, download
from mlx_music_similarity.assets._download import Asset
from mlx_music_similarity.methods._base import Method

# The types of the helpers that the conftest file hands out.
type FakeMethod = Callable[..., Method]
type RegisterMethod = Callable[[str, Callable[[], Method]], None]
type FetchAs = Callable[[Mapping[str, bytes | BaseException]], list[str]]
type PlaceFile = Callable[[Method, str, bytes], Path]

# What the file of a method holds, where it is fetched from, and the asset that pins it.
CONTENT = b"the bytes of a file that a method depends on"
NAME = "model.safetensors"
ADDRESS = "https://example.org/files/model.safetensors"
ASSET = Asset(name=NAME, url=ADDRESS, sha256=hashlib.sha256(CONTENT).hexdigest())

# The file an earlier version of the method needed, which is found at another address.
OLD_ADDRESS = "https://example.org/files/old/model.safetensors"
OLD_ASSET = Asset(
    name=NAME, url=OLD_ADDRESS, sha256=hashlib.sha256(b"what the model was before").hexdigest()
)

NOTICE = "These files may be used on the terms of their licence."


def test_download_returns_the_folder_of_the_method_and_its_version_in_the_cache(
    fake_method: FakeMethod, fetch_as: FetchAs, temporary_cache: Path
) -> None:
    fetch_as({ADDRESS: CONTENT})

    folder = download(fake_method(name="fake", version=1, assets=[ASSET]))

    assert folder == temporary_cache / "fake" / "1"


def test_file_of_the_method_is_fetched_into_the_folder_returned(
    fake_method: FakeMethod, fetch_as: FetchAs
) -> None:
    fetched = fetch_as({ADDRESS: CONTENT})

    folder = download(fake_method(assets=[ASSET]))

    assert fetched == [ADDRESS]
    assert (folder / NAME).read_bytes() == CONTENT


def test_files_fetched_in_a_test_are_kept_inside_its_temporary_folder(
    fake_method: FakeMethod, fetch_as: FetchAs, tmp_path: Path
) -> None:
    # The test names no cache folder: it is given one, so that none can reach the user's.
    fetch_as({ADDRESS: CONTENT})

    folder = download(fake_method(assets=[ASSET]))

    assert folder.is_relative_to(tmp_path)


def test_nothing_is_fetched_when_the_file_was_put_in_the_folder_by_hand(
    fake_method: FakeMethod, fetch_as: FetchAs, place_file: PlaceFile, temporary_cache: Path
) -> None:
    method = fake_method(assets=[ASSET])
    place_file(method, NAME, CONTENT)
    fetched = fetch_as({ADDRESS: CONTENT})

    assert download(method) == temporary_cache / "fake" / "1"
    assert fetched == []


def test_nothing_is_printed_when_the_files_are_there(
    fake_method: FakeMethod, fetch_as: FetchAs, capsys: pytest.CaptureFixture[str]
) -> None:
    fetch_as({ADDRESS: CONTENT})
    method = fake_method(assets=[ASSET], licence_notice=NOTICE)
    download(method)
    capsys.readouterr()

    download(method)

    printed = capsys.readouterr()
    assert (printed.out, printed.err) == ("", "")


def test_second_download_fetches_nothing(fake_method: FakeMethod, fetch_as: FetchAs) -> None:
    fetched = fetch_as({ADDRESS: CONTENT})
    method = fake_method(assets=[ASSET])
    download(method)

    download(method)

    assert fetched == [ADDRESS]


def test_method_without_files_gets_its_folder_which_is_not_made(
    fake_method: FakeMethod, temporary_cache: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = download(fake_method(licence_notice=NOTICE))

    assert folder == temporary_cache / "fake" / "1"
    assert not temporary_cache.exists()
    printed = capsys.readouterr()
    assert (printed.out, printed.err) == ("", "")


def test_notice_of_the_method_is_written_to_standard_error_and_nothing_to_standard_output(
    fake_method: FakeMethod, fetch_as: FetchAs, capsys: pytest.CaptureFixture[str]
) -> None:
    fetch_as({ADDRESS: CONTENT})

    download(fake_method(assets=[ASSET], licence_notice=NOTICE))

    printed = capsys.readouterr()
    assert (printed.out, printed.err) == ("", NOTICE + "\n")


@pytest.mark.parametrize("by_name", [False, True], ids=["method", "name"])
def test_method_and_the_name_it_is_registered_under_fetch_the_same_files_into_the_same_folder(
    fake_method: FakeMethod,
    register_method: RegisterMethod,
    fetch_as: FetchAs,
    temporary_cache: Path,
    by_name: bool,
) -> None:
    method = fake_method(assets=[ASSET])
    register_method("fake", lambda: method)
    fetched = fetch_as({ADDRESS: CONTENT})

    folder = download("fake" if by_name else method)

    assert folder == temporary_cache / "fake" / "1"
    assert fetched == [ADDRESS]
    assert list(folder.iterdir()) == [folder / NAME]


def test_method_at_another_version_gets_the_folder_and_the_files_of_the_registered_version(
    fake_method: FakeMethod,
    register_method: RegisterMethod,
    fetch_as: FetchAs,
    temporary_cache: Path,
) -> None:
    register_method("fake", lambda: fake_method(version=2, assets=[ASSET]))
    fetched = fetch_as({ADDRESS: CONTENT})

    folder = download(fake_method(version=1, assets=[OLD_ASSET]))

    assert folder == temporary_cache / "fake" / "2"
    assert fetched == [ADDRESS]
    assert (folder / NAME).read_bytes() == CONTENT


def test_settings_change_neither_the_folder_nor_the_files(
    fake_method: FakeMethod,
    register_method: RegisterMethod,
    fetch_as: FetchAs,
    temporary_cache: Path,
) -> None:
    register_method("fake", lambda: fake_method(assets=[ASSET]))
    fetched = fetch_as({ADDRESS: CONTENT})

    folder = download(fake_method(length=4, scale=0.5, assets=[ASSET]))

    assert folder == temporary_cache / "fake" / "1"
    assert fetched == [ADDRESS]


def test_fetched_file_with_the_wrong_bytes_raises_missing_weights_error_and_is_not_kept(
    fake_method: FakeMethod, fetch_as: FetchAs, temporary_cache: Path
) -> None:
    fetch_as({ADDRESS: b"something else altogether"})

    with pytest.raises(MissingWeightsError):
        download(fake_method(assets=[ASSET]))

    assert list((temporary_cache / "fake" / "1").iterdir()) == []


def test_error_of_the_fetcher_comes_through_as_it_is(
    fake_method: FakeMethod, fetch_as: FetchAs
) -> None:
    error = OSError("the network cannot be reached")
    fetch_as({ADDRESS: error})

    with pytest.raises(OSError) as caught:
        download(fake_method(assets=[ASSET]))

    assert caught.value is error


def test_download_with_no_stand_in_fetcher_opens_the_address_and_keeps_what_it_finds_there(
    fake_method: FakeMethod, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No stand-in is put where the files are fetched, so this is what the package fetches
    # with by itself. The stand-in is one step further on, where it opens an address.
    opened: list[str] = []

    def open_address(url: str, *, timeout: float) -> io.BytesIO:
        opened.append(url)
        return io.BytesIO(CONTENT)

    monkeypatch.setattr("mlx_music_similarity.assets._fetcher.urlopen", open_address)

    folder = download(fake_method(assets=[ASSET]))

    assert opened == [ADDRESS]
    assert (folder / NAME).read_bytes() == CONTENT


@pytest.mark.parametrize(
    "method", [5, 2.5, None, b"fake", ["fake"]], ids=["int", "float", "None", "bytes", "list"]
)
def test_neither_a_method_nor_a_name_raises_type_error(method: Any) -> None:
    with pytest.raises(TypeError, match="method must be a method or the name of one"):
        download(method)


def test_unknown_name_raises_value_error_that_gives_the_name() -> None:
    with pytest.raises(ValueError, match="'no-such-method'"):
        download("no-such-method")

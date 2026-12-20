"""Checking that the files of a method are on this machine, before the method is used.

The methods are the stand-in of the tests, made with the files a test wants it to need. The
cache is a folder inside the temporary folder of the test, which every test is given. A file
gets into it by hand, or through a stand-in for what fetches, so nothing comes over the
network. Every hash is worked out from bytes that this file states.

How one file is held against its hash has tests of its own, beside the code that does it.
The tests here are about what the check adds: which folder and which files it looks at, and
what it tells the reader when a file is not as it should be.
"""

import hashlib
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

from mlx_music_similarity import MissingWeightsError, download
from mlx_music_similarity.assets._download import Asset
from mlx_music_similarity.methods._assets import check_files, missing_files
from mlx_music_similarity.methods._base import Method

# The types of the helpers that the conftest file hands out.
type FakeMethod = Callable[..., Method]
type FetchAs = Callable[[Mapping[str, bytes | BaseException]], list[str]]
type PlaceFile = Callable[[Method, str, bytes], Path]

# What the two files of a method hold, what they are called, where they are fetched from,
# and the assets that pin them.
WEIGHTS = b"the weights of a model"
LABELS = b"the names of what the model tells apart"
WEIGHTS_NAME = "model.safetensors"
LABELS_NAME = "labels.json"
WEIGHTS_ADDRESS = "https://example.org/files/model.safetensors"
LABELS_ADDRESS = "https://example.org/files/labels.json"
ASSETS = [
    Asset(name=WEIGHTS_NAME, url=WEIGHTS_ADDRESS, sha256=hashlib.sha256(WEIGHTS).hexdigest()),
    Asset(name=LABELS_NAME, url=LABELS_ADDRESS, sha256=hashlib.sha256(LABELS).hexdigest()),
]


@pytest.fixture
def method(fake_method: FakeMethod) -> Method:
    """A method that needs both files: the stand-in as it comes, called "fake", at version 1."""
    return fake_method(assets=ASSETS)


def refusal(method: Method) -> str:
    """Return the message of the error that the check raises for `method`."""
    with pytest.raises(MissingWeightsError) as raised:
        check_files(method)
    return str(raised.value)


# Files that pass.


def test_files_put_in_the_folder_of_the_method_by_hand_pass(
    method: Method, place_file: PlaceFile
) -> None:
    place_file(method, WEIGHTS_NAME, WEIGHTS)
    place_file(method, LABELS_NAME, LABELS)

    check_files(method)


def test_files_fetched_by_download_pass(method: Method, fetch_as: FetchAs) -> None:
    fetch_as({WEIGHTS_ADDRESS: WEIGHTS, LABELS_ADDRESS: LABELS})
    download(method)

    check_files(method)


def test_method_that_needs_no_file_passes_with_no_file_looked_at(
    fake_method: FakeMethod, checked_files: list[Path]
) -> None:
    check_files(fake_method())

    assert checked_files == []


def test_each_file_is_looked_at_once_in_the_folder_of_the_method_and_its_version(
    fake_method: FakeMethod, place_file: PlaceFile, checked_files: list[Path], temporary_cache: Path
) -> None:
    method = fake_method(name="tagger", version=3, assets=ASSETS)
    place_file(method, WEIGHTS_NAME, WEIGHTS)
    place_file(method, LABELS_NAME, LABELS)

    check_files(method)

    folder = temporary_cache / "tagger" / "3"
    assert checked_files == [folder / WEIGHTS_NAME, folder / LABELS_NAME]


def test_check_that_passes_returns_the_folder_it_looked_in(
    fake_method: FakeMethod, place_file: PlaceFile, temporary_cache: Path
) -> None:
    method = fake_method(name="tagger", version=3, assets=ASSETS)
    place_file(method, WEIGHTS_NAME, WEIGHTS)
    place_file(method, LABELS_NAME, LABELS)

    assert check_files(method) == temporary_cache / "tagger" / "3"


# Files that do not.


def test_absent_files_raise_missing_weights_error(method: Method) -> None:
    with pytest.raises(MissingWeightsError):
        check_files(method)


def test_one_absent_file_of_two_raises_missing_weights_error(
    method: Method, place_file: PlaceFile
) -> None:
    place_file(method, WEIGHTS_NAME, WEIGHTS)

    with pytest.raises(MissingWeightsError):
        check_files(method)


def test_file_with_other_bytes_raises_missing_weights_error(
    method: Method, place_file: PlaceFile
) -> None:
    place_file(method, WEIGHTS_NAME, WEIGHTS + b"!")
    place_file(method, LABELS_NAME, LABELS)

    with pytest.raises(MissingWeightsError):
        check_files(method)


def test_files_in_the_folder_of_another_version_of_the_method_do_not_pass(
    fake_method: FakeMethod, place_file: PlaceFile
) -> None:
    earlier = fake_method(version=1, assets=ASSETS)
    place_file(earlier, WEIGHTS_NAME, WEIGHTS)
    place_file(earlier, LABELS_NAME, LABELS)

    with pytest.raises(MissingWeightsError):
        check_files(fake_method(version=2, assets=ASSETS))


def test_check_that_fails_writes_nothing(method: Method, temporary_cache: Path) -> None:
    with pytest.raises(MissingWeightsError):
        check_files(method)

    assert not temporary_cache.exists()


def test_files_not_in_place_are_listed_in_the_order_the_method_declares_them(
    fake_method: FakeMethod, temporary_cache: Path
) -> None:
    # Three files, declared in an order that neither sorting their names nor turning the
    # list round gives, so the order asked for is the only one that passes.
    names = ["zeta.bin", "alpha.bin", "mid.bin"]
    assets = [
        Asset(
            name=name,
            url=f"https://example.org/files/{name}",
            sha256=hashlib.sha256(name.encode()).hexdigest(),
        )
        for name in names
    ]

    missing = missing_files(fake_method(assets=assets))

    folder = temporary_cache / "fake" / "1"
    assert missing == [folder / "zeta.bin", folder / "alpha.bin", folder / "mid.bin"]


# What the error says.


def test_message_names_the_method(fake_method: FakeMethod) -> None:
    assert "'tagger'" in refusal(fake_method(name="tagger", assets=ASSETS))


def test_message_gives_the_command_that_fetches_the_files(fake_method: FakeMethod) -> None:
    message = refusal(fake_method(name="tagger", assets=ASSETS))

    assert "mlx-music-similarity download tagger" in message


def test_message_gives_the_python_call_that_fetches_the_files(fake_method: FakeMethod) -> None:
    assert 'download("tagger")' in refusal(fake_method(name="tagger", assets=ASSETS))


def test_message_gives_the_full_path_of_every_absent_file(
    method: Method, temporary_cache: Path
) -> None:
    message = refusal(method)

    assert str(temporary_cache / "fake" / "1" / WEIGHTS_NAME) in message
    assert str(temporary_cache / "fake" / "1" / LABELS_NAME) in message


def test_message_gives_the_full_path_of_a_file_with_other_bytes(
    method: Method, place_file: PlaceFile
) -> None:
    changed = place_file(method, WEIGHTS_NAME, WEIGHTS + b"!")
    place_file(method, LABELS_NAME, LABELS)

    assert str(changed) in refusal(method)


def test_message_leaves_out_a_file_that_is_intact(method: Method, place_file: PlaceFile) -> None:
    place_file(method, WEIGHTS_NAME, WEIGHTS)

    assert WEIGHTS_NAME not in refusal(method)

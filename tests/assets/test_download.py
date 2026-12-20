"""Making sure that the files a method depends on are in a folder, each with its pinned bytes.

Nothing is fetched over the network: what fetches is a stand-in, which writes the bytes a test
chose for an address or fails as the test chose. Every hash is worked out from bytes that this
file states, and every folder is inside the temporary folder of the test.
"""

import hashlib
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

from mlx_music_similarity.assets._download import Asset, Fetcher, fetch_assets
from mlx_music_similarity.errors import MissingWeightsError

# The type of the helper that the conftest file hands out.
type StandInFetcher = Callable[[Mapping[str, bytes | BaseException]], tuple[Fetcher, list[str]]]

# What the file of an asset holds, where it is fetched from, and the asset that pins it.
CONTENT = b"the bytes of a file that a method depends on"
NAME = "model.safetensors"
ADDRESS = "https://example.org/files/model.safetensors"
ASSET = Asset(name=NAME, url=ADDRESS, sha256=hashlib.sha256(CONTENT).hexdigest())

# A second and a third file, for a method that depends on several.
LABELS_CONTENT = b"the names of what the model tells apart"
LABELS_ADDRESS = "https://example.org/files/labels.json"
LABELS = Asset(
    name="labels.json", url=LABELS_ADDRESS, sha256=hashlib.sha256(LABELS_CONTENT).hexdigest()
)
CONFIG_CONTENT = b"how the model is put together"
CONFIG_ADDRESS = "https://example.org/files/config.json"
CONFIG = Asset(
    name="config.json", url=CONFIG_ADDRESS, sha256=hashlib.sha256(CONFIG_CONTENT).hexdigest()
)

# Bytes that no asset here pins.
WRONG = b"something else altogether"

NOTICE = "These files may be used on the terms of their licence."


def never_fetch(url: str, path: Path) -> None:
    """Fail the test: a fetcher for a call that has nothing to fetch."""
    raise AssertionError(f"{url} was fetched")


def test_missing_file_is_fetched_into_the_folder(
    tmp_path: Path, stand_in_fetcher: StandInFetcher
) -> None:
    fetch, fetched = stand_in_fetcher({ADDRESS: CONTENT})

    fetch_assets([ASSET], tmp_path, NOTICE, fetch)

    assert fetched == [ADDRESS]
    assert (tmp_path / NAME).read_bytes() == CONTENT


def test_folder_that_is_not_there_is_made_for_the_file(
    tmp_path: Path, stand_in_fetcher: StandInFetcher
) -> None:
    folder = tmp_path / "fake" / "1"
    fetch, _ = stand_in_fetcher({ADDRESS: CONTENT})

    fetch_assets([ASSET], folder, NOTICE, fetch)

    assert (folder / NAME).read_bytes() == CONTENT


def test_fetching_leaves_nothing_in_the_folder_but_the_file(
    tmp_path: Path, stand_in_fetcher: StandInFetcher
) -> None:
    fetch, _ = stand_in_fetcher({ADDRESS: CONTENT})

    fetch_assets([ASSET], tmp_path, NOTICE, fetch)

    assert list(tmp_path.iterdir()) == [tmp_path / NAME]


def test_file_is_fetched_under_another_name_in_the_same_folder(tmp_path: Path) -> None:
    written: list[Path] = []

    def fetch(url: str, path: Path) -> None:
        written.append(path)
        path.write_bytes(CONTENT)

    fetch_assets([ASSET], tmp_path, NOTICE, fetch)

    [temporary] = written
    assert temporary.parent == tmp_path
    assert temporary.name != NAME


def test_two_fetches_of_the_same_file_are_written_under_different_names(tmp_path: Path) -> None:
    # Two downloads that run at once must not write into one file, so no two fetches may
    # share the name they write under.
    written: list[Path] = []

    def fetch(url: str, path: Path) -> None:
        written.append(path)
        # Not the pinned bytes, so the file is not kept and the next call fetches it again.
        path.write_bytes(WRONG)

    for _ in range(2):
        with pytest.raises(MissingWeightsError):
            fetch_assets([ASSET], tmp_path, NOTICE, fetch)

    [first, second] = written
    assert first != second


def test_nothing_is_at_the_place_of_a_file_while_it_is_fetched(tmp_path: Path) -> None:
    there_during_the_fetch: list[bool] = []

    def fetch(url: str, path: Path) -> None:
        path.write_bytes(CONTENT)
        there_during_the_fetch.append((tmp_path / NAME).exists())

    fetch_assets([ASSET], tmp_path, NOTICE, fetch)

    assert there_during_the_fetch == [False]


def test_file_that_is_there_and_intact_is_not_fetched(tmp_path: Path) -> None:
    (tmp_path / NAME).write_bytes(CONTENT)

    fetch_assets([ASSET], tmp_path, NOTICE, never_fetch)

    assert (tmp_path / NAME).read_bytes() == CONTENT


def test_nothing_is_printed_when_every_file_is_there_and_intact(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / NAME).write_bytes(CONTENT)

    fetch_assets([ASSET], tmp_path, NOTICE, never_fetch)

    printed = capsys.readouterr()
    assert (printed.out, printed.err) == ("", "")


def test_nothing_is_printed_when_there_are_no_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fetch_assets([], tmp_path, NOTICE, never_fetch)

    printed = capsys.readouterr()
    assert (printed.out, printed.err) == ("", "")


def test_folder_is_not_made_when_there_is_nothing_to_fetch(tmp_path: Path) -> None:
    folder = tmp_path / "fake" / "1"

    fetch_assets([], folder, NOTICE, never_fetch)

    assert list(tmp_path.iterdir()) == []


def test_only_the_files_that_are_missing_or_wrong_are_fetched(
    tmp_path: Path, stand_in_fetcher: StandInFetcher
) -> None:
    (tmp_path / LABELS.name).write_bytes(LABELS_CONTENT)
    (tmp_path / CONFIG.name).write_bytes(WRONG)
    fetch, fetched = stand_in_fetcher({ADDRESS: CONTENT, CONFIG_ADDRESS: CONFIG_CONTENT})

    fetch_assets([ASSET, LABELS, CONFIG], tmp_path, NOTICE, fetch)

    assert fetched == [ADDRESS, CONFIG_ADDRESS]


def test_every_file_is_there_and_intact_after_some_were_fetched(
    tmp_path: Path, stand_in_fetcher: StandInFetcher
) -> None:
    (tmp_path / LABELS.name).write_bytes(LABELS_CONTENT)
    (tmp_path / CONFIG.name).write_bytes(WRONG)
    fetch, _ = stand_in_fetcher({ADDRESS: CONTENT, CONFIG_ADDRESS: CONFIG_CONTENT})

    fetch_assets([ASSET, LABELS, CONFIG], tmp_path, NOTICE, fetch)

    held = {file.name: file.read_bytes() for file in tmp_path.iterdir()}
    assert held == {
        NAME: CONTENT,
        LABELS.name: LABELS_CONTENT,
        CONFIG.name: CONFIG_CONTENT,
    }


def test_file_that_is_there_with_the_wrong_bytes_is_replaced(
    tmp_path: Path, stand_in_fetcher: StandInFetcher
) -> None:
    (tmp_path / NAME).write_bytes(WRONG)
    fetch, fetched = stand_in_fetcher({ADDRESS: CONTENT})

    fetch_assets([ASSET], tmp_path, NOTICE, fetch)

    assert fetched == [ADDRESS]
    assert (tmp_path / NAME).read_bytes() == CONTENT


def test_fetched_file_with_the_wrong_bytes_raises_missing_weights_error(
    tmp_path: Path, stand_in_fetcher: StandInFetcher
) -> None:
    fetch, _ = stand_in_fetcher({ADDRESS: WRONG})

    with pytest.raises(MissingWeightsError):
        fetch_assets([ASSET], tmp_path, NOTICE, fetch)


def test_error_for_a_wrong_fetched_file_says_which_file_from_where_and_what_is_wrong(
    tmp_path: Path, stand_in_fetcher: StandInFetcher
) -> None:
    fetch, _ = stand_in_fetcher({ADDRESS: WRONG})

    with pytest.raises(MissingWeightsError) as caught:
        fetch_assets([ASSET], tmp_path, NOTICE, fetch)

    message = str(caught.value)
    assert NAME in message
    assert ADDRESS in message
    assert "not the ones expected" in message


def test_wrong_fetched_file_leaves_nothing_in_the_folder(
    tmp_path: Path, stand_in_fetcher: StandInFetcher
) -> None:
    fetch, _ = stand_in_fetcher({ADDRESS: WRONG})

    with pytest.raises(MissingWeightsError):
        fetch_assets([ASSET], tmp_path, NOTICE, fetch)

    assert list(tmp_path.iterdir()) == []


def test_wrong_fetched_file_leaves_a_wrong_file_that_was_there_as_it_was(
    tmp_path: Path, stand_in_fetcher: StandInFetcher
) -> None:
    (tmp_path / NAME).write_bytes(b"what was there before")
    fetch, _ = stand_in_fetcher({ADDRESS: WRONG})

    with pytest.raises(MissingWeightsError):
        fetch_assets([ASSET], tmp_path, NOTICE, fetch)

    assert list(tmp_path.iterdir()) == [tmp_path / NAME]
    assert (tmp_path / NAME).read_bytes() == b"what was there before"


def test_error_of_the_fetcher_comes_through_as_it_is(
    tmp_path: Path, stand_in_fetcher: StandInFetcher
) -> None:
    error = OSError("the network cannot be reached")
    fetch, _ = stand_in_fetcher({ADDRESS: error})

    with pytest.raises(OSError) as caught:
        fetch_assets([ASSET], tmp_path, NOTICE, fetch)

    assert caught.value is error


@pytest.mark.parametrize(
    "error",
    [OSError("the network cannot be reached"), KeyboardInterrupt()],
    ids=["error of the fetcher", "interruption"],
)
def test_fetch_that_does_not_end_well_leaves_nothing_in_the_folder(
    tmp_path: Path, stand_in_fetcher: StandInFetcher, error: BaseException
) -> None:
    fetch, fetched = stand_in_fetcher({ADDRESS: error})

    with pytest.raises(type(error)):
        fetch_assets([ASSET], tmp_path, NOTICE, fetch)

    # The stand-in was asked, and had written the start of a file when it failed.
    assert fetched == [ADDRESS]
    assert list(tmp_path.iterdir()) == []


def test_folder_that_cannot_be_made_lets_the_error_through(
    tmp_path: Path, stand_in_fetcher: StandInFetcher
) -> None:
    # A file is where the folder would have to be made, so making it fails on any machine.
    (tmp_path / "fake").write_bytes(b"a file, not a folder")
    fetch, fetched = stand_in_fetcher({ADDRESS: CONTENT})

    with pytest.raises(OSError):
        fetch_assets([ASSET], tmp_path / "fake" / "1", NOTICE, fetch)

    assert fetched == []


def test_notice_is_written_to_standard_error_once_before_the_first_fetch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    written_before_each_fetch: list[str] = []

    def fetch(url: str, path: Path) -> None:
        # Reading what was captured empties it, so the second fetch sees only what was
        # written since the first.
        written_before_each_fetch.append(capsys.readouterr().err)
        path.write_bytes({ADDRESS: CONTENT, LABELS_ADDRESS: LABELS_CONTENT}[url])

    fetch_assets([ASSET, LABELS], tmp_path, NOTICE, fetch)

    assert written_before_each_fetch == [NOTICE + "\n", ""]
    assert capsys.readouterr().err == ""


def test_nothing_is_written_to_standard_output_when_files_are_fetched(
    tmp_path: Path, stand_in_fetcher: StandInFetcher, capsys: pytest.CaptureFixture[str]
) -> None:
    fetch, _ = stand_in_fetcher({ADDRESS: CONTENT})

    fetch_assets([ASSET], tmp_path, NOTICE, fetch)

    assert capsys.readouterr().out == ""


def test_empty_notice_is_not_written(
    tmp_path: Path, stand_in_fetcher: StandInFetcher, capsys: pytest.CaptureFixture[str]
) -> None:
    fetch, _ = stand_in_fetcher({ADDRESS: CONTENT})

    fetch_assets([ASSET], tmp_path, "", fetch)

    printed = capsys.readouterr()
    assert (printed.out, printed.err) == ("", "")


def test_fetching_reports_that_files_were_fetched(
    tmp_path: Path, stand_in_fetcher: StandInFetcher
) -> None:
    fetch, _ = stand_in_fetcher({ADDRESS: CONTENT})

    assert fetch_assets([ASSET], tmp_path, NOTICE, fetch) is True


def test_nothing_to_fetch_is_reported_as_nothing_fetched(tmp_path: Path) -> None:
    (tmp_path / NAME).write_bytes(CONTENT)

    assert fetch_assets([ASSET], tmp_path, NOTICE, never_fetch) is False


def test_agreement_is_asked_after_the_notice_and_before_the_fetch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], stand_in_fetcher: StandInFetcher
) -> None:
    fetch, fetched = stand_in_fetcher({ADDRESS: CONTENT})
    seen: list[tuple[str, list[str]]] = []

    def agree() -> None:
        seen.append((capsys.readouterr().err, list(fetched)))

    fetch_assets([ASSET], tmp_path, NOTICE, fetch, agree=agree)

    assert seen == [(NOTICE + "\n", [])]


def test_agreement_is_not_asked_when_every_file_is_there_and_intact(tmp_path: Path) -> None:
    (tmp_path / NAME).write_bytes(CONTENT)

    def agree() -> None:
        raise AssertionError("agreement was asked")

    fetch_assets([ASSET], tmp_path, NOTICE, never_fetch, agree=agree)


def test_agreement_that_raises_stops_the_fetch_and_leaves_the_folder_unmade(
    tmp_path: Path, stand_in_fetcher: StandInFetcher
) -> None:
    folder = tmp_path / "fake" / "1"
    fetch, fetched = stand_in_fetcher({ADDRESS: CONTENT})

    def refuse() -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        fetch_assets([ASSET], folder, NOTICE, fetch, agree=refuse)

    assert fetched == []
    assert list(tmp_path.iterdir()) == []

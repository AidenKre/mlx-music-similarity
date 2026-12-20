"""Fetching one file from its address, with what opens an address replaced by a stand-in.

Nothing is fetched over the network. The stand-in finds at an address what a test chose: an
answer, whose bytes it hands out a few at a time as a connection does, or the error that
opening the address raises. The errors are of the kinds that the standard library raises:
for an answer with an error status, for an address it cannot use, for an answer that is cut
off, and so on. Every file is inside the temporary folder of the test.
"""

import contextlib
import hashlib
import io
import re
import ssl
from collections.abc import Callable, Mapping
from email.message import Message
from http.client import BadStatusLine, HTTPException, IncompleteRead, InvalidURL, LineTooLong
from pathlib import Path
from typing import Self
from urllib.error import HTTPError, URLError

import pytest

from mlx_music_similarity.assets._download import Asset, fetch_assets
from mlx_music_similarity.assets._fetcher import fetch_file

# Where the file is fetched from, and what it holds.
ADDRESS = "https://example.org/files/model.safetensors"
CONTENT = b"the bytes of a file that a method depends on"

# The most bytes that the stand-in for an answer hands out for one read. CONTENT is several
# times as long, so it takes several reads to have all of it.
PIECE = 8


class StandInAnswer:
    """A stand-in for the answer of a server, which is used as the real one is.

    It is entered and left as a `with` block does, and read from in between. A read gives
    the bytes that come next: all that are left when it is asked for no number of them, and
    otherwise as many as it is asked for, but never more than PIECE.

    Attributes:
        asked: How many bytes each read was asked for, None or a negative number meaning
            all of them, added as the read is made.
        closed: Whether the answer has been left.
    """

    def __init__(self, content: bytes, *, then: BaseException | None = None) -> None:
        """Make an answer that holds `content`, and after it raises `then` if there is one.

        An answer with an error after its bytes is one that is cut off part of the way.
        """
        self._left = content
        self._then = then
        self.asked: list[int | None] = []
        self.closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *details: object) -> None:
        self.closed = True

    def read(self, amount: int | None = -1) -> bytes:
        self.asked.append(amount)
        if not self._left and self._then is not None:
            raise self._then
        size = len(self._left) if amount is None or amount < 0 else min(amount, PIECE)
        piece, self._left = self._left[:size], self._left[size:]
        return piece


class StandInOpener:
    """A stand-in for what opens an address, which finds at each address what a test chose.

    It is called as the function of the standard library is.

    Attributes:
        opened: The address of each call, added as the call is made.
        timeouts: The time limit of each call, None for a call that gave none.
    """

    def __init__(self, found: Mapping[str, StandInAnswer | BaseException]) -> None:
        self._found = dict(found)
        self.opened: list[str] = []
        self.timeouts: list[float | None] = []

    def __call__(self, url: str, data: None = None, timeout: float | None = None) -> StandInAnswer:
        """Give the answer chosen for `url`, or fail as chosen for it."""
        self.opened.append(url)
        self.timeouts.append(timeout)
        outcome = self._found[url]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


type OpenAs = Callable[[Mapping[str, StandInAnswer | BaseException]], StandInOpener]


@pytest.fixture
def open_as(monkeypatch: pytest.MonkeyPatch) -> OpenAs:
    """Give a function that puts a stand-in where the package opens an address.

    It takes what is found at each address: an answer, or the error that opening the
    address raises. It returns the stand-in, which tells what it was called with.
    """

    def open_as(found: Mapping[str, StandInAnswer | BaseException]) -> StandInOpener:
        opener = StandInOpener(found)
        monkeypatch.setattr("mlx_music_similarity.assets._fetcher.urlopen", opener)
        return opener

    return open_as


def error_status(code: int, reason: str) -> HTTPError:
    """Give what opening an address raises when the server answers with an error status."""
    return HTTPError(ADDRESS, code, reason, Message(), io.BytesIO(b"a page about the error"))


def test_address_is_requested_and_its_bytes_are_written_to_the_file(
    tmp_path: Path, open_as: OpenAs
) -> None:
    opener = open_as({ADDRESS: StandInAnswer(CONTENT)})

    fetch_file(ADDRESS, tmp_path / "fetched")

    assert opener.opened == [ADDRESS]
    assert (tmp_path / "fetched").read_bytes() == CONTENT


def test_answer_is_read_a_piece_at_a_time_and_never_asked_for_all_of_it_at_once(
    tmp_path: Path, open_as: OpenAs
) -> None:
    answer = StandInAnswer(CONTENT)
    open_as({ADDRESS: answer})

    fetch_file(ADDRESS, tmp_path / "fetched")

    # More reads than one, each for a number of bytes, and together they got everything.
    assert len(answer.asked) > len(CONTENT) // PIECE
    assert all(amount is not None and amount > 0 for amount in answer.asked)
    assert (tmp_path / "fetched").read_bytes() == CONTENT


def test_file_that_was_there_is_written_over(tmp_path: Path, open_as: OpenAs) -> None:
    (tmp_path / "fetched").write_bytes(b"what was there before, which is longer than the file")
    open_as({ADDRESS: StandInAnswer(CONTENT)})

    fetch_file(ADDRESS, tmp_path / "fetched")

    assert (tmp_path / "fetched").read_bytes() == CONTENT


def test_address_is_opened_with_a_time_limit_of_thirty_seconds(
    tmp_path: Path, open_as: OpenAs
) -> None:
    opener = open_as({ADDRESS: StandInAnswer(CONTENT)})

    fetch_file(ADDRESS, tmp_path / "fetched")

    assert opener.timeouts == [30.0]


@pytest.mark.parametrize(
    "then", [None, IncompleteRead(b"")], ids=["read to the end", "cut off part of the way"]
)
def test_answer_is_closed_however_the_fetch_ends(
    tmp_path: Path, open_as: OpenAs, then: BaseException | None
) -> None:
    answer = StandInAnswer(CONTENT, then=then)
    open_as({ADDRESS: answer})

    with contextlib.suppress(OSError):
        fetch_file(ADDRESS, tmp_path / "fetched")

    assert answer.closed


@pytest.mark.parametrize(
    "error",
    [error_status(404, "Not Found"), error_status(500, "Internal Server Error")],
    ids=["404", "500"],
)
def test_answer_with_an_error_status_raises_os_error(
    tmp_path: Path, open_as: OpenAs, error: HTTPError
) -> None:
    open_as({ADDRESS: error})

    with pytest.raises(OSError):
        fetch_file(ADDRESS, tmp_path / "fetched")


def test_answer_with_an_error_status_is_not_written_to_the_file(
    tmp_path: Path, open_as: OpenAs
) -> None:
    open_as({ADDRESS: error_status(404, "Not Found")})

    with pytest.raises(OSError):
        fetch_file(ADDRESS, tmp_path / "fetched")

    # Not even an empty file: nothing was there to write.
    assert list(tmp_path.iterdir()) == []


def test_os_error_from_opening_the_address_comes_through_as_it_is(
    tmp_path: Path, open_as: OpenAs
) -> None:
    error = URLError(OSError("the network cannot be reached"))
    open_as({ADDRESS: error})

    with pytest.raises(OSError) as caught:
        fetch_file(ADDRESS, tmp_path / "fetched")

    assert caught.value is error


def certificate_not_checked() -> URLError:
    """Give what opening an address raises when the certificate of the server cannot be checked.

    That is what happens when Python has no certificates to check it against.
    """
    return URLError(
        ssl.SSLCertVerificationError(
            1,
            "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local "
            "issuer certificate (_ssl.c:1000)",
        )
    )


def test_certificate_that_cannot_be_checked_raises_os_error_that_says_how_to_install_some(
    tmp_path: Path, open_as: OpenAs
) -> None:
    open_as({ADDRESS: certificate_not_checked()})

    with pytest.raises(OSError) as caught:
        fetch_file(ADDRESS, tmp_path / "fetched")

    assert "Install Certificates.command" in str(caught.value)


def test_certificate_that_cannot_be_checked_raises_os_error_that_keeps_the_error_it_came_from(
    tmp_path: Path, open_as: OpenAs
) -> None:
    error = certificate_not_checked()
    open_as({ADDRESS: error})

    with pytest.raises(OSError) as caught:
        fetch_file(ADDRESS, tmp_path / "fetched")

    assert str(error) in str(caught.value)
    assert caught.value.__cause__ is error


def test_error_from_opening_the_address_that_is_not_about_a_certificate_says_nothing_of_one(
    tmp_path: Path, open_as: OpenAs
) -> None:
    error = URLError(ConnectionRefusedError(61, "Connection refused"))
    open_as({ADDRESS: error})

    with pytest.raises(OSError) as caught:
        fetch_file(ADDRESS, tmp_path / "fetched")

    assert caught.value is error
    assert "certificate" not in str(caught.value).lower()


def test_os_error_from_reading_the_answer_comes_through_as_it_is(
    tmp_path: Path, open_as: OpenAs
) -> None:
    error = TimeoutError("The read operation timed out")
    open_as({ADDRESS: StandInAnswer(CONTENT, then=error)})

    with pytest.raises(OSError) as caught:
        fetch_file(ADDRESS, tmp_path / "fetched")

    assert caught.value is error


@pytest.mark.parametrize(
    "error",
    [
        ValueError("unknown url type: 'example.org/files/model.safetensors'"),
        UnicodeEncodeError("ascii", "/files/mod\u00e8le", 10, 11, "ordinal not in range(128)"),
        InvalidURL("nonnumeric port: 'port'"),
        BadStatusLine("this is not HTTP\r\n"),
        LineTooLong("header line"),
        HTTPException("got more than 100 headers"),
    ],
    ids=[
        "address of an unknown kind",
        "path with a letter outside ASCII",
        "port that is not a number",
        "answer that is not HTTP",
        "header line that is too long",
        "too many headers",
    ],
)
def test_other_error_from_opening_the_address_becomes_an_os_error_that_names_the_address(
    tmp_path: Path, open_as: OpenAs, error: Exception
) -> None:
    open_as({ADDRESS: error})

    with pytest.raises(OSError, match=re.escape(ADDRESS)) as caught:
        fetch_file(ADDRESS, tmp_path / "fetched")

    assert caught.value.__cause__ is error


def test_other_error_from_reading_the_answer_becomes_an_os_error_that_names_the_address(
    tmp_path: Path, open_as: OpenAs
) -> None:
    # What reading raises when the answer is cut off part of the way.
    error = IncompleteRead(b"")
    open_as({ADDRESS: StandInAnswer(CONTENT, then=error)})

    with pytest.raises(OSError, match=re.escape(ADDRESS)) as caught:
        fetch_file(ADDRESS, tmp_path / "fetched")

    assert caught.value.__cause__ is error


def test_fetch_that_fails_part_of_the_way_leaves_what_it_had_written_in_the_file(
    tmp_path: Path, open_as: OpenAs
) -> None:
    # Removing it is left to the caller, which made up the name of the file.
    open_as({ADDRESS: StandInAnswer(b"the start of a file", then=IncompleteRead(b""))})

    with pytest.raises(OSError):
        fetch_file(ADDRESS, tmp_path / "fetched")

    assert (tmp_path / "fetched").read_bytes() == b"the start of a file"


def test_fetch_that_fails_part_of_the_way_leaves_nothing_in_the_folder_of_the_assets(
    tmp_path: Path, open_as: OpenAs
) -> None:
    asset = Asset(name="model.safetensors", url=ADDRESS, sha256=hashlib.sha256(CONTENT).hexdigest())
    opener = open_as({ADDRESS: StandInAnswer(b"the start of a file", then=IncompleteRead(b""))})

    with pytest.raises(OSError):
        fetch_assets([asset], tmp_path, "", fetch_file)

    assert opener.opened == [ADDRESS]
    assert list(tmp_path.iterdir()) == []


def test_fetch_with_no_stand_in_fails_the_test_before_anything_is_opened(tmp_path: Path) -> None:
    # Every test is given a guard where the package opens an address, so that a test which
    # forgets its stand-in fails and does not use the network.
    with pytest.raises(pytest.fail.Exception, match="network"):
        fetch_file(ADDRESS, tmp_path / "fetched")

    assert list(tmp_path.iterdir()) == []

"""The `download` command, run inside the test through the function that the program starts.

No process is started and nothing is typed. The function is called with the words of a
command line, and with stand-ins for what asks the question and for what tells whether a
terminal is attached, so no test waits for an answer or depends on how the tests were
started. The few tests of what the function does without those stand-ins put one in the
place of standard input.

The method is the stand-in of the tests, registered under the name "fake", made with the
file a test wants it to need. What fetches is a stand-in too, so nothing comes over the
network, and the cache is a folder inside the temporary folder of the test, which every test
is given. Every hash is worked out from bytes that this file states. One test is of the
method the package itself registers, with a file of weights that a helper made for it.

How a file is fetched, checked and put in its place has tests of its own, beside the code
that does it. The tests here are about what the command adds: what it asks and when, what
it says and where, and the status it ends with.
"""

import hashlib
import io
import runpy
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import NoReturn

import pytest

from mlx_music_similarity.assets._download import Asset
from mlx_music_similarity.cli._main import main
from mlx_music_similarity.methods._base import Method, find_method

# The types of the helpers that the conftest file hands out.
type FakeMethod = Callable[..., Method]
type RegisterMethod = Callable[[str, Callable[[], Method]], None]
type FetchAs = Callable[[Mapping[str, bytes | BaseException]], list[str]]
type PlaceFile = Callable[[Method, str, bytes], Path]

# What the file of the method holds, where it is fetched from, and the asset that pins it.
CONTENT = b"the bytes of a file that a method depends on"
NAME = "model.safetensors"
ADDRESS = "https://example.org/files/model.safetensors"
ASSET = Asset(name=NAME, url=ADDRESS, sha256=hashlib.sha256(CONTENT).hexdigest())

NOTICE = "These files may be used on the terms of their licence."

# The statuses the command ends with: all went well, it did not do what was asked, the
# command line could not be read, and it was interrupted.
DONE = 0
FAILED = 1
MALFORMED = 2
INTERRUPTED = 130


@pytest.fixture
def method(fake_method: FakeMethod, register_method: RegisterMethod) -> Method:
    """The method the command is asked for: the stand-in, known by the name "fake".

    It is at version 1, needs one file and has a licence notice. The file is not in the
    cache until a test puts it there.
    """
    method = fake_method(assets=[ASSET], licence_notice=NOTICE)
    register_method("fake", lambda: method)
    return method


def never_ask(question: str) -> NoReturn:
    """Fail the test: what asks the question, for a run that has nothing to ask."""
    pytest.fail(f"the command asked {question!r}")


def answering(answer: str | BaseException) -> Callable[[str], str]:
    """Return a stand-in for asking the question, which is answered or ends as chosen.

    Given an error, which may be the end of input or an interruption, the stand-in raises
    it in place of giving an answer.
    """

    def ask(question: str) -> str:
        if isinstance(answer, BaseException):
            raise answer
        return answer

    return ask


def run(
    arguments: Sequence[str],
    *,
    ask: Callable[[str], str] = never_ask,
    interactive: bool = True,
) -> object:
    """Run the program with the words of a command line, and return the status it ends with.

    The status is the same thing to a test whether the program returned it or ended the
    process with it, as it does for a command line it cannot read and after showing help.
    Unless a test says otherwise, a terminal counts as attached and asking fails the test.
    """
    try:
        return main(arguments, ask=ask, is_interactive=lambda: interactive)
    except SystemExit as ending:
        return ending.code


class Terminal(io.StringIO):
    """A stand-in for standard input with a terminal attached, where the text was typed."""

    def isatty(self) -> bool:
        """Say that a terminal is attached."""
        return True


# An answer that agrees.


@pytest.mark.parametrize("answer", ["y", "yes"])
def test_agreeing_fetches_the_files_and_ends_with_status_0(
    method: Method, fetch_as: FetchAs, temporary_cache: Path, answer: str
) -> None:
    fetched = fetch_as({ADDRESS: CONTENT})

    status = run(["download", "fake"], ask=answering(answer))

    assert status == DONE
    assert fetched == [ADDRESS]
    assert (temporary_cache / "fake" / "1" / NAME).read_bytes() == CONTENT


@pytest.mark.parametrize("answer", ["Y", "YES", "Yes", "yEs", " y", "yes ", "\tYes \t"])
def test_agreeing_in_any_letter_case_and_with_spaces_around_fetches_the_files(
    method: Method, fetch_as: FetchAs, answer: str
) -> None:
    fetched = fetch_as({ADDRESS: CONTENT})

    status = run(["download", "fake"], ask=answering(answer))

    assert status == DONE
    assert fetched == [ADDRESS]


def test_question_is_asked_once_and_names_the_method(method: Method, fetch_as: FetchAs) -> None:
    fetch_as({ADDRESS: CONTENT})
    asked: list[str] = []

    def ask(question: str) -> str:
        asked.append(question)
        return "y"

    run(["download", "fake"], ask=ask)

    [question] = asked
    assert "fake" in question


def test_place_of_the_files_is_written_to_standard_output_after_they_were_fetched(
    method: Method, fetch_as: FetchAs, temporary_cache: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fetch_as({ADDRESS: CONTENT})

    run(["download", "fake"], ask=answering("y"))

    written = capsys.readouterr().out
    assert str(temporary_cache / "fake" / "1") in written
    assert written.count("\n") == 1


# Any other answer.


@pytest.mark.parametrize(
    "answer", ["n", "no", "N", "", " ", "maybe", "ye", "yess", "y es", "yes please", "ja"]
)
def test_any_other_answer_fetches_nothing_and_ends_with_status_1(
    method: Method, fetch_as: FetchAs, temporary_cache: Path, answer: str
) -> None:
    fetched = fetch_as({ADDRESS: CONTENT})

    status = run(["download", "fake"], ask=answering(answer))

    assert status == FAILED
    assert fetched == []
    assert not temporary_cache.exists()


def test_end_of_input_at_the_question_fetches_nothing_and_ends_with_status_1(
    method: Method, fetch_as: FetchAs, temporary_cache: Path
) -> None:
    fetched = fetch_as({ADDRESS: CONTENT})

    status = run(["download", "fake"], ask=answering(EOFError()))

    assert status == FAILED
    assert fetched == []
    assert not temporary_cache.exists()


@pytest.mark.parametrize("answer", ["n", "", EOFError()], ids=["n", "empty", "end of input"])
def test_answer_that_does_not_agree_is_told_on_standard_error_that_nothing_was_fetched(
    method: Method,
    fetch_as: FetchAs,
    capsys: pytest.CaptureFixture[str],
    answer: str | BaseException,
) -> None:
    fetch_as({ADDRESS: CONTENT})

    run(["download", "fake"], ask=answering(answer))

    written = capsys.readouterr()
    assert "Nothing was fetched" in written.err
    assert written.out == ""


# The licence notice.


@pytest.mark.parametrize(
    "arguments", [["download", "fake"], ["download", "fake", "--yes"]], ids=["asked", "--yes"]
)
def test_notice_is_shown_once_on_standard_error_in_a_run_that_fetches(
    method: Method,
    fetch_as: FetchAs,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
) -> None:
    fetched = fetch_as({ADDRESS: CONTENT})

    # The answer is only asked for in the run without `--yes`.
    ask = never_ask if "--yes" in arguments else answering("y")
    run(arguments, ask=ask)

    written = capsys.readouterr()
    assert fetched == [ADDRESS]
    assert written.err.count(NOTICE) == 1
    assert NOTICE not in written.out


def test_notice_is_shown_before_the_question_is_asked(
    method: Method, fetch_as: FetchAs, capsys: pytest.CaptureFixture[str]
) -> None:
    fetch_as({ADDRESS: CONTENT})
    shown_before_the_question: list[str] = []

    def ask(question: str) -> str:
        shown_before_the_question.append(capsys.readouterr().err)
        return "n"

    run(["download", "fake"], ask=ask)

    assert shown_before_the_question == [NOTICE + "\n"]


def test_notice_is_shown_before_the_first_fetch_with_yes(
    method: Method, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    shown_before_the_fetch: list[str] = []

    def fetch(url: str, path: Path) -> None:
        shown_before_the_fetch.append(capsys.readouterr().err)
        path.write_bytes(CONTENT)

    monkeypatch.setattr("mlx_music_similarity.methods._assets._fetch", fetch)

    run(["download", "fake", "--yes"])

    assert shown_before_the_fetch == [NOTICE + "\n"]


def test_method_without_a_notice_is_still_asked_about(
    fake_method: FakeMethod, register_method: RegisterMethod, fetch_as: FetchAs
) -> None:
    register_method("fake", lambda: fake_method(assets=[ASSET]))
    fetched = fetch_as({ADDRESS: CONTENT})

    status = run(["download", "fake"], ask=answering("n"))

    assert status == FAILED
    assert fetched == []


# `--yes`.


def test_yes_fetches_the_files_with_nothing_asked_and_ends_with_status_0(
    method: Method, fetch_as: FetchAs, temporary_cache: Path
) -> None:
    fetched = fetch_as({ADDRESS: CONTENT})

    status = run(["download", "fake", "--yes"], ask=never_ask)

    assert status == DONE
    assert fetched == [ADDRESS]
    assert (temporary_cache / "fake" / "1" / NAME).read_bytes() == CONTENT


def test_yes_may_come_before_the_name_of_the_method(method: Method, fetch_as: FetchAs) -> None:
    fetched = fetch_as({ADDRESS: CONTENT})

    status = run(["download", "--yes", "fake"], ask=never_ask)

    assert status == DONE
    assert fetched == [ADDRESS]


def test_yes_fetches_the_files_when_no_terminal_is_attached(
    method: Method, fetch_as: FetchAs
) -> None:
    fetched = fetch_as({ADDRESS: CONTENT})

    status = run(["download", "fake", "--yes"], ask=never_ask, interactive=False)

    assert status == DONE
    assert fetched == [ADDRESS]


# No terminal attached.


def test_no_terminal_and_no_yes_fetches_nothing_asks_nothing_and_ends_with_status_1(
    method: Method, fetch_as: FetchAs, temporary_cache: Path
) -> None:
    fetched = fetch_as({ADDRESS: CONTENT})

    status = run(["download", "fake"], ask=never_ask, interactive=False)

    assert status == FAILED
    assert fetched == []
    assert not temporary_cache.exists()


def test_no_terminal_and_no_yes_is_explained_on_standard_error_with_the_option_to_give(
    method: Method, fetch_as: FetchAs, capsys: pytest.CaptureFixture[str]
) -> None:
    fetch_as({ADDRESS: CONTENT})

    run(["download", "fake"], ask=never_ask, interactive=False)

    written = capsys.readouterr()
    assert "not a terminal" in written.err
    assert "--yes" in written.err
    assert "Nothing was fetched" in written.err
    assert written.out == ""


# Files that are in place already.


def test_files_in_place_end_with_status_0_with_nothing_asked_and_nothing_fetched(
    method: Method, place_file: PlaceFile, fetch_as: FetchAs
) -> None:
    place_file(method, NAME, CONTENT)
    fetched = fetch_as({ADDRESS: CONTENT})

    status = run(["download", "fake"], ask=never_ask)

    assert status == DONE
    assert fetched == []


def test_files_in_place_are_reported_on_standard_output_with_their_folder(
    method: Method,
    place_file: PlaceFile,
    temporary_cache: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    place_file(method, NAME, CONTENT)

    run(["download", "fake"], ask=never_ask)

    written = capsys.readouterr()
    assert "already in place" in written.out
    assert str(temporary_cache / "fake" / "1") in written.out
    assert written.err == ""


def test_files_in_place_need_no_terminal_and_no_yes(
    method: Method, place_file: PlaceFile, fetch_as: FetchAs
) -> None:
    place_file(method, NAME, CONTENT)
    fetched = fetch_as({ADDRESS: CONTENT})

    status = run(["download", "fake"], ask=never_ask, interactive=False)

    assert status == DONE
    assert fetched == []


def test_second_run_finds_the_files_of_the_first_in_place(
    method: Method, fetch_as: FetchAs
) -> None:
    fetched = fetch_as({ADDRESS: CONTENT})
    run(["download", "fake", "--yes"])

    status = run(["download", "fake"], ask=never_ask)

    assert status == DONE
    assert fetched == [ADDRESS]


def test_file_with_other_bytes_is_not_in_place_so_the_question_is_asked(
    method: Method, place_file: PlaceFile, fetch_as: FetchAs
) -> None:
    damaged = place_file(method, NAME, CONTENT + b"!")
    fetched = fetch_as({ADDRESS: CONTENT})

    status = run(["download", "fake"], ask=answering("yes"))

    assert status == DONE
    assert fetched == [ADDRESS]
    assert damaged.read_bytes() == CONTENT


def test_method_that_needs_no_files_ends_with_status_0_with_nothing_asked(
    fake_method: FakeMethod,
    register_method: RegisterMethod,
    temporary_cache: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    register_method("fake", lambda: fake_method(licence_notice=NOTICE))

    status = run(["download", "fake"], ask=never_ask, interactive=False)

    written = capsys.readouterr()
    assert status == DONE
    assert "already in place" in written.out
    assert written.err == ""
    assert not temporary_cache.exists()


@pytest.mark.usefixtures("discogs_effnet_weights")
def test_name_of_the_first_method_is_known_and_its_file_is_fetched_from_its_address(
    fetch_as: FetchAs, temporary_cache: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # No test registers this name: the package does, when it is imported. The method needs
    # one file. The helper wrote a file of weights into the cache and pinned the method to
    # it. Here the file is taken out of the cache again and is what is found at the address
    # the method gives for it, so the command has it to fetch.
    [asset] = find_method("discogs-effnet").assets
    file = temporary_cache / "discogs-effnet" / "1" / asset.name
    content = file.read_bytes()
    file.unlink()
    fetched = fetch_as({asset.url: content})

    status = run(["download", "discogs-effnet", "--yes"])

    written = capsys.readouterr()
    assert status == DONE
    assert fetched == [asset.url]
    assert file.read_bytes() == content
    assert str(file.parent) in written.out
    assert "CC BY-NC-SA 4.0" in written.err


# A name that is not the name of a method.


def test_unknown_name_ends_with_status_1_and_fetches_nothing(
    method: Method, fetch_as: FetchAs
) -> None:
    fetched = fetch_as({ADDRESS: CONTENT})

    status = run(["download", "no-such-method", "--yes"])

    assert status == FAILED
    assert fetched == []


def test_unknown_name_is_reported_on_standard_error_with_the_names_there_are(
    method: Method, capsys: pytest.CaptureFixture[str]
) -> None:
    run(["download", "no-such-method"])

    written = capsys.readouterr()
    assert "'no-such-method'" in written.err
    assert "'fake'" in written.err
    assert written.out == ""


# A fetch that fails.


def test_fetch_that_fails_ends_with_status_1_and_its_message_on_standard_error(
    method: Method, fetch_as: FetchAs, capsys: pytest.CaptureFixture[str]
) -> None:
    fetch_as({ADDRESS: OSError("the network cannot be reached")})

    status = run(["download", "fake", "--yes"])

    written = capsys.readouterr()
    assert status == FAILED
    assert "the network cannot be reached" in written.err
    assert written.out == ""


def test_fetched_file_with_the_wrong_bytes_ends_with_status_1_and_is_not_kept(
    method: Method, fetch_as: FetchAs, temporary_cache: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fetch_as({ADDRESS: b"something else altogether"})

    status = run(["download", "fake", "--yes"])

    written = capsys.readouterr()
    assert status == FAILED
    assert "not the ones expected" in written.err
    assert written.out == ""
    assert list((temporary_cache / "fake" / "1").iterdir()) == []


def test_folder_that_cannot_be_made_ends_with_status_1_and_fetches_nothing(
    method: Method, fetch_as: FetchAs, temporary_cache: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A file is where the cache folder would have to be made, so making it fails on any
    # machine.
    temporary_cache.write_bytes(b"a file, not a folder")
    fetched = fetch_as({ADDRESS: CONTENT})

    status = run(["download", "fake", "--yes"])

    written = capsys.readouterr()
    assert status == FAILED
    assert fetched == []
    assert str(temporary_cache) in written.err
    assert written.out == ""


# An interruption.


def test_interruption_at_the_question_fetches_nothing_and_ends_with_status_130(
    method: Method, fetch_as: FetchAs, temporary_cache: Path
) -> None:
    fetched = fetch_as({ADDRESS: CONTENT})

    status = run(["download", "fake"], ask=answering(KeyboardInterrupt()))

    assert status == INTERRUPTED
    assert fetched == []
    assert not temporary_cache.exists()


def test_interruption_of_a_fetch_keeps_nothing_and_ends_with_status_130(
    method: Method, fetch_as: FetchAs, temporary_cache: Path
) -> None:
    fetch_as({ADDRESS: KeyboardInterrupt()})

    status = run(["download", "fake", "--yes"])

    assert status == INTERRUPTED
    assert list((temporary_cache / "fake" / "1").iterdir()) == []


def test_interruption_is_reported_on_standard_error(
    method: Method, fetch_as: FetchAs, capsys: pytest.CaptureFixture[str]
) -> None:
    fetch_as({ADDRESS: CONTENT})

    run(["download", "fake"], ask=answering(KeyboardInterrupt()))

    written = capsys.readouterr()
    assert "Interrupted" in written.err
    assert written.out == ""


# The command line.


def test_no_command_shows_how_the_program_is_used_and_ends_with_status_2(
    capsys: pytest.CaptureFixture[str],
) -> None:
    status = run([])

    written = capsys.readouterr()
    assert status == MALFORMED
    assert "usage: mlx-music-similarity" in written.err
    assert written.out == ""


def test_download_without_a_name_ends_with_status_2(
    method: Method, fetch_as: FetchAs, capsys: pytest.CaptureFixture[str]
) -> None:
    fetched = fetch_as({ADDRESS: CONTENT})

    status = run(["download"])

    assert status == MALFORMED
    assert fetched == []
    assert "usage: mlx-music-similarity download" in capsys.readouterr().err


def test_option_that_does_not_exist_ends_with_status_2(method: Method, fetch_as: FetchAs) -> None:
    fetched = fetch_as({ADDRESS: CONTENT})

    status = run(["download", "fake", "--force"])

    assert status == MALFORMED
    assert fetched == []


def test_help_of_the_program_names_the_command_and_ends_with_status_0(
    capsys: pytest.CaptureFixture[str],
) -> None:
    status = run(["--help"])

    written = capsys.readouterr()
    assert status == DONE
    assert "usage: mlx-music-similarity" in written.out
    assert "download" in written.out
    assert written.err == ""


def test_help_of_the_command_names_its_option_and_ends_with_status_0(
    method: Method, fetch_as: FetchAs, capsys: pytest.CaptureFixture[str]
) -> None:
    fetched = fetch_as({ADDRESS: CONTENT})

    status = run(["download", "--help"])

    written = capsys.readouterr()
    assert status == DONE
    assert "usage: mlx-music-similarity download" in written.out
    assert "--yes" in written.out
    assert written.err == ""
    assert fetched == []


# Without the stand-ins: the command line, the question and the terminal of the process.


def test_arguments_are_those_of_the_process_when_none_are_given(
    method: Method, fetch_as: FetchAs, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetched = fetch_as({ADDRESS: CONTENT})
    monkeypatch.setattr(sys, "argv", ["mlx-music-similarity", "download", "fake", "--yes"])

    status = main()

    assert status == DONE
    assert fetched == [ADDRESS]


def test_running_the_package_as_a_module_runs_the_command_and_exits_with_its_status(
    method: Method, fetch_as: FetchAs, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetched = fetch_as({ADDRESS: CONTENT})
    monkeypatch.setattr(sys, "argv", ["python -m", "download", "fake", "--yes"])

    with pytest.raises(SystemExit) as ending:
        runpy.run_module("mlx_music_similarity", run_name="__main__")

    assert ending.value.code == DONE
    assert fetched == [ADDRESS]


def test_running_the_package_as_a_module_exits_with_the_status_of_a_command_that_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["python -m", "download", "no-such-method"])

    with pytest.raises(SystemExit) as ending:
        runpy.run_module("mlx_music_similarity", run_name="__main__")

    assert ending.value.code == FAILED


def test_standard_input_that_is_no_terminal_counts_as_no_terminal_attached(
    method: Method,
    fetch_as: FetchAs,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The answer is there to be read, as it is when it comes through a pipe, and is not.
    fetched = fetch_as({ADDRESS: CONTENT})
    monkeypatch.setattr(sys, "stdin", io.StringIO("yes\n"))

    status = main(["download", "fake"])

    assert status == FAILED
    assert fetched == []
    assert "--yes" in capsys.readouterr().err


def test_standard_input_that_is_closed_counts_as_no_terminal_attached(
    method: Method, fetch_as: FetchAs, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A process started with its standard input closed has none at all.
    fetched = fetch_as({ADDRESS: CONTENT})
    monkeypatch.setattr(sys, "stdin", None)

    status = main(["download", "fake"])

    assert status == FAILED
    assert fetched == []


def test_answer_is_read_from_standard_input_when_a_terminal_is_attached(
    method: Method, fetch_as: FetchAs, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetched = fetch_as({ADDRESS: CONTENT})
    monkeypatch.setattr(sys, "stdin", Terminal("yes\n"))

    status = main(["download", "fake"])

    assert status == DONE
    assert fetched == [ADDRESS]


def test_question_is_written_to_standard_error_and_not_to_standard_output(
    method: Method,
    fetch_as: FetchAs,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fetch_as({ADDRESS: CONTENT})
    monkeypatch.setattr(sys, "stdin", Terminal("n\n"))

    main(["download", "fake"])

    written = capsys.readouterr()
    assert "[y/N]" in written.err
    assert written.out == ""


def test_standard_input_that_ends_at_the_question_fetches_nothing(
    method: Method, fetch_as: FetchAs, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetched = fetch_as({ADDRESS: CONTENT})
    monkeypatch.setattr(sys, "stdin", Terminal(""))

    status = main(["download", "fake"])

    assert status == FAILED
    assert fetched == []

"""The `download` command: fetching the files of a method once the user has agreed to it."""

import sys
from collections.abc import Callable

from mlx_music_similarity.errors import MissingWeightsError
from mlx_music_similarity.methods._assets import fetch_files, files_folder
from mlx_music_similarity.methods._base import find_method

# The statuses the command ends with: the files are in place, or they are not.
_DONE = 0
_FAILED = 1

# The answers that agree to the fetch, as they are once the letters are in lower case and
# the spaces around them are gone.
_AGREEING = frozenset({"y", "yes"})


def download_command(
    name: str, *, yes: bool, ask: Callable[[str], str], is_interactive: Callable[[], bool]
) -> int:
    """Have the files of the method called `name` on this machine, and say where they are.

    When every file is in place, or the method needs none, that is said on standard output
    with the folder, and nothing is asked or fetched. Otherwise the licence notice of the
    method is written to standard error, once, and the files are fetched only after the
    user has agreed: by answering the question with `y` or `yes`, in any letter case and
    with any spaces around it, or beforehand through `yes`. Then the folder is written to
    standard output.

    Everything else ends without a fetch and with the reason on standard error: a name
    that is not the name of a method, any other answer, an input that ends before an
    answer, and a question that cannot be asked because no terminal is attached. So does a
    fetch that fails, with the message of its error.

    Args:
        name: The name of the method.
        yes: Whether the user agreed on the command line, so that nothing is asked.
        ask: What puts a question to the user and returns the line typed in answer. It
            raises `EOFError` when the input ends before a line was typed.
        is_interactive: What tells whether a terminal is attached for the user to answer on.

    Returns:
        0 when the files are in place at the end, and 1 otherwise.
    """
    try:
        method = find_method(name)
    except ValueError as error:
        return _fail(str(error))

    def agree() -> None:
        # Called by the fetch once it has written the notice, and only if a file is to be fetched.
        if yes:
            return
        if not is_interactive():
            _fail(
                f"the input is not a terminal, so the question whether to fetch the files of "
                f"{method.name} cannot be asked. Nothing was fetched. Add --yes to fetch them "
                "without the question"
            )
            raise _Declined
        if not _agrees(ask, f"Fetch the files of {method.name}? [y/N] "):
            print("Nothing was fetched.", file=sys.stderr)
            raise _Declined

    try:
        fetched = fetch_files(method, agree=agree)
    except _Declined:
        return _FAILED
    except (OSError, MissingWeightsError) as error:
        return _fail(str(error))
    state = "now" if fetched else "already"
    print(f"The files of {method.name} are {state} in place: {files_folder(method)}")
    return _DONE


class _Declined(Exception):
    """The files are not to be fetched, and the reason has been written to standard error."""


def _agrees(ask: Callable[[str], str], question: str) -> bool:
    """Put `question` to the user, and say whether the answer agrees."""
    try:
        answer = ask(question)
    except EOFError:
        # The input ended with the cursor still on the line of the question.
        print(file=sys.stderr)
        return False
    return answer.strip().lower() in _AGREEING


def _fail(reason: str) -> int:
    """Write to standard error why the command did not do what was asked, and return its status."""
    print(f"error: {reason}", file=sys.stderr)
    return _FAILED

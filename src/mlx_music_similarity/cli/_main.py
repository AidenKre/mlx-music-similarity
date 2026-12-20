"""The program: what reads a command line and runs the command it names."""

import argparse
import sys
from collections.abc import Callable, Sequence

from mlx_music_similarity.cli._download import download_command

# The status the program ends with when the user interrupts it: 128 and the number of the
# signal that Ctrl-C sends, which is what a shell reports for a program that the signal ended.
_INTERRUPTED = 130


def _ask(question: str) -> str:
    """Write a question to standard error, and return the line typed in answer to it.

    Raises:
        EOFError: If the input ends before a line was typed.
    """
    print(question, end="", file=sys.stderr, flush=True)
    return input()


def _is_interactive() -> bool:
    """Say whether a terminal is attached to standard input, for a user to answer on."""
    return sys.stdin is not None and sys.stdin.isatty()


def main(
    argv: Sequence[str] | None = None,
    *,
    ask: Callable[[str], str] = _ask,
    is_interactive: Callable[[], bool] = _is_interactive,
) -> int:
    """Run the command that a command line names, and return the status to end with.

    The one command is `download`, which takes the name of a method and the option `--yes`.
    What the command has to say is written to standard output, and everything else to
    standard error: a licence notice, a question, and why a run ended without doing what
    was asked.

    A command line that cannot be read does not come back from here. The process is ended
    with status 2, after standard error was told how the program is used, and that is so
    when no command is named. Asking for help with `--help` ends the process too, with
    status 0.

    Args:
        argv: The words of the command line after the name of the program. If None, they
            are those the process was started with.
        ask: What puts a question to the user and returns the line typed in answer. It
            raises `EOFError` when the input ends before a line was typed.
        is_interactive: What tells whether a terminal is attached for the user to answer on.

    Returns:
        0 when the command did what was asked, 1 when it did not, and 130 when the user
        interrupted it.
    """
    arguments = _parser().parse_args(argv)
    try:
        # `download` is the only command there is, and the parser lets through no other.
        return download_command(
            arguments.method, yes=arguments.yes, ask=ask, is_interactive=is_interactive
        )
    except KeyboardInterrupt:
        # A terminal shows the interruption where the cursor was, in the middle of a line.
        print("\nInterrupted.", file=sys.stderr)
        return _INTERRUPTED


def _parser() -> argparse.ArgumentParser:
    """Return what reads the command line of the program."""
    # The name is given, because the one worked out from how the process was started is of
    # no use to a reader when the package is run as a module.
    parser = argparse.ArgumentParser(
        prog="mlx-music-similarity", description="Music similarity with Apple's MLX framework."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser(
        "download",
        help="fetch the files that a method needs onto this machine",
        description=(
            "Fetch the files that a method needs onto this machine. The licence notice of "
            "the files is shown first, and they are fetched once the question that follows "
            "is answered with y or yes. Files that are in place already are not fetched again."
        ),
    )
    download.add_argument("method", help="the name of the method, for example discogs-effnet")
    download.add_argument(
        "--yes", action="store_true", help="fetch without the question, for use in scripts"
    )
    return parser

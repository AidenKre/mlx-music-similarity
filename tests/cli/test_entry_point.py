"""The program `mlx-music-similarity`, which installing the package puts on the path.

The program is registered in `pyproject.toml`, under the name it is started by, as the
function that is called when it starts. An installed program calls that function with no
arguments and ends the process with what it returns.

No process is started here, and nothing depends on whether the package was installed again
since the registration changed: the registration is read from `pyproject.toml` itself, and
the function it names is called inside the test.
"""

import tomllib
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest

from mlx_music_similarity.cli._main import main

PROGRAM = "mlx-music-similarity"
PYPROJECT = Path(__file__).parent.parent.parent / "pyproject.toml"


def test_program_is_registered_as_the_function_that_runs_the_command_line() -> None:
    with PYPROJECT.open("rb") as file:
        programs = tomllib.load(file)["project"]["scripts"]

    # The registration is read the way an installer reads it: the module it names is
    # imported, and the function is looked up in it.
    registered = EntryPoint(name=PROGRAM, value=programs[PROGRAM], group="console_scripts")

    assert registered.load() is main


def test_help_of_the_download_command_ends_the_process_with_status_0() -> None:
    with pytest.raises(SystemExit) as ending:
        main(["download", "--help"])

    assert ending.value.code == 0

"""The arguments of the benchmark that are refused before anything is measured.

Nothing is measured here and no program is run: every call ends in the argument parser,
which writes why to the standard error and exits. No call names the model files, so one
that the parser lets through ends at the next thing a run needs, which is those.
"""

import pytest

from benchmarks.run import main

# What the parser says of a run that is not given the model files.
NEEDS_MODELS = "a run needs --onnx and --essentia-graph"


def refusal(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    """Give what the parser wrote when it refused the arguments, which it has to."""
    with pytest.raises(SystemExit) as stopped:
        main(arguments)
    assert stopped.value.code == 2
    return capsys.readouterr().err


@pytest.mark.parametrize("rounds", ["1", "0", "-3"])
def test_fewer_than_two_rounds_are_refused(rounds: str, capsys: pytest.CaptureFixture[str]) -> None:
    written = refusal(["--rounds", rounds], capsys)

    assert "argument --rounds: " in written
    assert "2 rounds or more" in written
    assert NEEDS_MODELS not in written


def test_a_number_of_rounds_that_is_not_a_whole_number_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    written = refusal(["--rounds", "2.5"], capsys)

    assert "argument --rounds: " in written
    assert NEEDS_MODELS not in written


@pytest.mark.parametrize("rounds", ["2", "5", "100", "300"])
def test_a_number_of_rounds_that_can_be_measured_is_let_through(
    rounds: str, capsys: pytest.CaptureFixture[str]
) -> None:
    written = refusal(["--rounds", rounds], capsys)

    assert NEEDS_MODELS in written


@pytest.mark.parametrize("option", ["--at-least", "--at-most"])
def test_the_options_of_the_rule_that_ended_a_level_early_are_gone(
    option: str, capsys: pytest.CaptureFixture[str]
) -> None:
    written = refusal([option, "30"], capsys)

    assert f"unrecognized arguments: {option}" in written

"""Decoding a track into samples, with a stand-in for the program that does the decoding.

No test here starts ffmpeg or any other program. The runner handed to `decode` is a stand-in
that notes the command it was called with and returns what the test chose.
"""

import struct
from collections.abc import Callable
from pathlib import Path

import mlx.core as mx
import pytest

from mlx_music_similarity import AudioDecodeError
from mlx_music_similarity.audio._ffmpeg import RunResult, decode, ffmpeg_command
from mlx_music_similarity.audio._spec import AudioSpec

# Every sample used here is exactly representable in float32, so this only allows for rounding
# in the comparison itself.
TOLERANCE = 1e-6

SPEC = AudioSpec(sample_rate=16_000, channels=1)

# Two samples, as the eight bytes ffmpeg would write for them.
TWO_SAMPLES = struct.pack("<2f", 0.5, -0.25)


class FakeRunner:
    """A stand-in for running ffmpeg: it runs nothing and returns what it was set up with.

    Attributes:
        commands: The commands it was called with, in order.
    """

    def __init__(self, *, output: bytes = b"", errors: str = "", exit_code: int = 0) -> None:
        self.commands: list[list[str]] = []
        self._result = RunResult(output=output, errors=errors, exit_code=exit_code)

    def __call__(self, command: list[str]) -> RunResult:
        self.commands.append(command)
        return self._result


@pytest.fixture
def track(tmp_path: Path) -> Path:
    """The absolute path of an empty file that stands for a track."""
    path = tmp_path / "track.flac"
    path.touch()
    return path


def test_sample_bytes_become_a_one_dimensional_float32_array_of_the_samples(track: Path) -> None:
    runner = FakeRunner(output=struct.pack("<4f", 0.5, -0.25, 1.0, -1.0))

    samples = decode(track, SPEC, run=runner)

    assert samples.dtype == mx.float32
    assert samples.shape == (4,)
    assert samples.tolist() == pytest.approx([0.5, -0.25, 1.0, -1.0], abs=TOLERANCE)


def test_runner_is_called_once_with_the_command_for_the_file_and_the_spec(track: Path) -> None:
    runner = FakeRunner(output=TWO_SAMPLES)

    decode(track, AudioSpec(sample_rate=8_000, channels=1), run=runner)

    assert runner.commands == [ffmpeg_command(track, AudioSpec(sample_rate=8_000, channels=1))]


def test_relative_path_reaches_the_runner_as_an_absolute_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A name ffmpeg would take for a protocol and an address if it were handed over as it is.
    (tmp_path / "a:b.flac").touch()
    monkeypatch.chdir(tmp_path)
    runner = FakeRunner(output=TWO_SAMPLES)

    decode(Path("a:b.flac"), SPEC, run=runner)

    # The working folder is known by its resolved name, which on macOS is not the one pytest
    # gives for the temporary folder.
    assert runner.commands == [ffmpeg_command(tmp_path.resolve() / "a:b.flac", SPEC)]


def test_path_through_a_symbolic_link_reaches_the_runner_as_it_was_given(track: Path) -> None:
    link = track.with_name("link.flac")
    link.symlink_to(track)
    runner = FakeRunner(output=TWO_SAMPLES)

    decode(link, SPEC, run=runner)

    assert runner.commands == [ffmpeg_command(link, SPEC)]


def test_bytes_left_over_after_the_last_whole_sample_are_dropped(track: Path) -> None:
    runner = FakeRunner(output=TWO_SAMPLES + b"\x01\x02\x03")

    samples = decode(track, SPEC, run=runner)

    assert samples.shape == (2,)
    assert samples.tolist() == pytest.approx([0.5, -0.25], abs=TOLERANCE)


def test_non_zero_exit_with_some_samples_is_accepted(track: Path) -> None:
    runner = FakeRunner(output=TWO_SAMPLES, errors="track.flac: damaged frame\n", exit_code=1)

    samples = decode(track, SPEC, run=runner)

    assert samples.tolist() == pytest.approx([0.5, -0.25], abs=TOLERANCE)


def test_no_samples_raises_audio_decode_error_with_the_last_line_of_the_error_output(
    track: Path,
) -> None:
    runner = FakeRunner(errors="first complaint\nInvalid data found", exit_code=1)

    with pytest.raises(AudioDecodeError) as caught:
        decode(track, SPEC, run=runner)

    assert "Invalid data found" in str(caught.value)
    assert "first complaint" not in str(caught.value)


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\n\n", "\n  \n\t\n"])
def test_last_line_of_the_error_output_is_the_last_one_with_something_on_it(
    track: Path, ending: str
) -> None:
    runner = FakeRunner(errors="first complaint\n  Invalid data found" + ending, exit_code=1)

    with pytest.raises(AudioDecodeError) as caught:
        decode(track, SPEC, run=runner)

    assert str(caught.value).endswith(": Invalid data found")


def test_no_samples_raises_audio_decode_error_that_names_the_file(track: Path) -> None:
    runner = FakeRunner(errors="Invalid data found\n", exit_code=1)

    with pytest.raises(AudioDecodeError) as caught:
        decode(track, SPEC, run=runner)

    assert str(track) in str(caught.value)


@pytest.mark.parametrize("errors", ["", "\n", " \n\n"])
def test_no_samples_and_no_error_text_raises_audio_decode_error_that_says_so(
    track: Path, errors: str
) -> None:
    runner = FakeRunner(errors=errors, exit_code=1)

    with pytest.raises(AudioDecodeError) as caught:
        decode(track, SPEC, run=runner)

    assert str(caught.value) == f"{track} could not be decoded: ffmpeg gave no audio and no reason"


def test_no_samples_raises_audio_decode_error_even_when_the_exit_code_is_zero(track: Path) -> None:
    runner = FakeRunner(exit_code=0)

    with pytest.raises(AudioDecodeError):
        decode(track, SPEC, run=runner)


def test_exactly_one_sample_becomes_an_array_of_one_sample(track: Path) -> None:
    runner = FakeRunner(output=struct.pack("<f", 0.5))

    samples = decode(track, SPEC, run=runner)

    assert samples.shape == (1,)
    assert samples.tolist() == pytest.approx([0.5], abs=TOLERANCE)


def test_fewer_bytes_than_one_sample_counts_as_no_samples(track: Path) -> None:
    runner = FakeRunner(output=b"\x01\x02\x03", errors="cut off\n", exit_code=1)

    with pytest.raises(AudioDecodeError, match="cut off"):
        decode(track, SPEC, run=runner)


def test_missing_file_raises_file_not_found_error_and_the_runner_is_never_called(
    tmp_path: Path,
) -> None:
    runner = FakeRunner(output=TWO_SAMPLES)

    with pytest.raises(FileNotFoundError):
        decode(tmp_path / "missing.flac", SPEC, run=runner)

    assert runner.commands == []


def test_directory_raises_is_a_directory_error_and_the_runner_is_never_called(
    tmp_path: Path,
) -> None:
    runner = FakeRunner(output=TWO_SAMPLES)

    with pytest.raises(IsADirectoryError):
        decode(tmp_path, SPEC, run=runner)

    assert runner.commands == []


def test_unreadable_file_raises_permission_error_and_the_runner_is_never_called(
    track: Path, make_every_file_unreadable: Callable[[], None]
) -> None:
    make_every_file_unreadable()
    runner = FakeRunner(output=TWO_SAMPLES)

    with pytest.raises(PermissionError):
        decode(track, SPEC, run=runner)

    assert runner.commands == []

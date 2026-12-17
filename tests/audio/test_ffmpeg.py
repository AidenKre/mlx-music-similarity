"""The ffmpeg command that decodes a track, and the search for the program that runs it.

The command is built as a list of arguments and never run here. The search of the system path
is replaced by a stand-in, so no test depends on whether this machine has ffmpeg.
"""

from collections.abc import Callable
from pathlib import Path

import pytest

from mlx_music_similarity import MissingDependencyError
from mlx_music_similarity.audio._ffmpeg import ffmpeg_command, find_ffmpeg
from mlx_music_similarity.audio._spec import AudioSpec

# The type of the helper that the conftest file hands out.
type PutFfmpegAt = Callable[[str | None], None]

# The command that installs ffmpeg on a Mac, as it would be pasted into a terminal.
INSTALL_COMMAND = "brew install ffmpeg"


def test_command_for_a_path_and_16_khz_mono_is_the_whole_decoding_command() -> None:
    command = ffmpeg_command(Path("/music/track.flac"), AudioSpec(sample_rate=16_000, channels=1))

    assert command == [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "/music/track.flac",
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "f32le",
        "-",
    ]


def test_ffmpeg_that_is_on_the_system_path_gives_where_it_is(put_ffmpeg_at: PutFfmpegAt) -> None:
    put_ffmpeg_at("/opt/homebrew/bin/ffmpeg")

    assert find_ffmpeg() == Path("/opt/homebrew/bin/ffmpeg")


def test_ffmpeg_that_is_not_on_the_system_path_raises_missing_dependency_error(
    put_ffmpeg_at: PutFfmpegAt,
) -> None:
    put_ffmpeg_at(None)

    with pytest.raises(MissingDependencyError):
        find_ffmpeg()


def test_error_for_a_missing_ffmpeg_names_it_and_gives_the_command_that_installs_it(
    put_ffmpeg_at: PutFfmpegAt,
) -> None:
    put_ffmpeg_at(None)

    with pytest.raises(MissingDependencyError) as caught:
        find_ffmpeg()

    # The command has the name of the program in it, so the name is looked for in what comes
    # before the command.
    before, command, _ = str(caught.value).partition(INSTALL_COMMAND)
    assert command == INSTALL_COMMAND
    assert "ffmpeg" in before

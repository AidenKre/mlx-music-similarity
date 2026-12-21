"""Decoding a track with ffmpeg: the command, what runs it, the samples, and finding ffmpeg."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from shutil import which
from subprocess import DEVNULL, PIPE, Popen
from threading import Lock

import mlx.core as mx

from mlx_music_similarity._files import check_file
from mlx_music_similarity._mlx import float32_from_bytes
from mlx_music_similarity.errors import AudioDecodeError, MissingDependencyError

from ._spec import AudioSpec

# The name the program is started by and looked for under.
_FFMPEG = "ffmpeg"

# The size of one sample in ffmpeg's output: a 32-bit float.
_SAMPLE_BYTES = 4

# What a caller is told when ffmpeg is not installed, whichever way that came to light.
_FFMPEG_NOT_FOUND = (
    "ffmpeg, the program that decodes the audio, was not found on the system path. "
    "Install it with Homebrew: brew install ffmpeg"
)


@dataclass(frozen=True, kw_only=True, slots=True)
class RunResult:
    """What came of running a command to its end.

    Attributes:
        output: The bytes the program wrote to its standard output.
        errors: The text the program wrote to its error output.
        exit_code: The exit code of the program, which is 0 when it reports no failure.
    """

    output: bytes
    errors: str
    exit_code: int


# A runner is called with a command, as the list of arguments that `ffmpeg_command` gives. It
# runs the command to its end and returns what came of it. `decode` reaches the program only
# through its runner, so a test can hand it one that starts nothing.
type Runner = Callable[[list[str]], RunResult]


class RunStoppedError(Exception):
    """A command was not run to its end, because its runner was told to stop.

    It is raised for a process that was running when the stop was asked for, and for a command
    handed over after that. It says nothing about the file being decoded.
    """


class FfmpegRunner:
    """The runner that starts ffmpeg as a process of its own, and can be told to stop.

    One runner may be called from several threads at once, each call running one process.
    """

    def __init__(self) -> None:
        """Make a runner that has nothing running and has not been told to stop."""
        # The lock guards the two fields below, and is held while a process is started or
        # ended, never while one is waited for.
        self._lock = Lock()
        self._running: set[Popen[bytes]] = set()
        self._stopped = False

    def __call__(self, command: list[str]) -> RunResult:
        """Run `command` as a process, without a shell, and wait for it to end.

        The process is given no standard input, and a process group of its own, so a signal
        sent to the group of the caller, as Ctrl-C at a terminal is, does not reach it.

        Args:
            command: The program to start, followed by its arguments.

        Returns:
            What the process wrote to its standard output, as bytes, what it wrote to its
            error output, as text, and its exit code. Bytes of the error output that are not
            UTF-8 are each replaced by a mark.

        Raises:
            MissingDependencyError: If the program is not on the system path.
            RunStoppedError: If the runner was told to stop before the process ended, in
                which case whatever the process had written is thrown away.
            BaseException: Whatever ends the wait for the process, such as the
                `KeyboardInterrupt` of a Ctrl-C on the calling thread. The process is ended
                before the error goes on.
        """
        with self._lock:
            if self._stopped:
                raise RunStoppedError("the runner was stopped before the command was started")
            try:
                process = Popen(command, stdin=DEVNULL, stdout=PIPE, stderr=PIPE, process_group=0)
            except FileNotFoundError as error:
                # Left as it is, this would be taken for the track's file not being there.
                raise MissingDependencyError(_FFMPEG_NOT_FOUND) from error
            self._running.add(process)
        try:
            # This reads both outputs to their ends and then waits for the process, so one
            # that was killed is cleared away here as well.
            output, errors = process.communicate()
        except BaseException:
            # Whatever ended the wait, a Ctrl-C on this thread for one, did not end the
            # process, which is in a group of its own. Left alone it would stay, held up by
            # outputs that nobody reads, for as long as the caller goes on. Ending a process
            # that has ended already does nothing.
            with self._lock:
                process.kill()
            process.wait()
            raise
        finally:
            with self._lock:
                self._running.discard(process)
                # A stop that came while the process was among the running ones killed it,
                # or came so close to its end that it cannot be told whether it did.
                stopped = self._stopped
        if stopped:
            raise RunStoppedError("the runner was stopped while the command was running")
        return RunResult(
            output=output,
            errors=errors.decode("utf-8", errors="replace"),
            exit_code=process.returncode,
        )

    def stop(self) -> None:
        """End every process that is running, and let no other be started.

        This may be called from any thread. Each call that was waiting for a process, and
        each call made later, raises `RunStoppedError`. Calling this again changes nothing.
        """
        with self._lock:
            self._stopped = True
            for process in self._running:
                process.kill()


def decode(path: Path, spec: AudioSpec, run: Runner | None = None) -> mx.array:
    """Decode the file at `path` into mono samples at the sample rate of `spec`.

    The channels of the file are mixed without raising the level. A file with two channels
    gives half their sum. One with more gives ffmpeg's standard downmix, scaled so that its
    weights add up to 1, and without the low-frequency channel. One with a single channel
    gives that channel as it is. Left to its own rule for float output, ffmpeg would make the
    mix louder than the channels and let it go past full scale, so the command tells it not to.

    Whatever audio comes out is used, so a damaged file gives the samples that could still be
    decoded, and the exit code of the program is not looked at.

    Args:
        path: Where the file is. A relative path is taken from the working folder, and
            symbolic links are left as they are.
        spec: The form the audio is wanted in. Only its sample rate is used.
        run: What runs the ffmpeg command. Left out, the command is run by an `FfmpegRunner`
            made for this call alone.

    Returns:
        A one-dimensional float32 array with one value for each sample, where full scale is
        -1 to 1. Nothing is clipped, so a file whose own audio goes past full scale gives
        values outside that range.

    Raises:
        FileNotFoundError: If there is nothing at `path`.
        IsADirectoryError: If `path` is a directory.
        PermissionError: If the current user may not read the file.
        AudioDecodeError: If no audio came out of the file.
        MissingDependencyError: If ffmpeg is not on the system path.
        RunStoppedError: If `run` is an `FfmpegRunner` that was told to stop before the
            decoding was over.
    """
    # ffmpeg reads its input as an address, so it could take a relative path with a colon in
    # it for a protocol and not a file. A path that starts at the root is always a file.
    location = path.absolute()
    check_file(location)
    if run is None:
        # A runner that was stopped stays stopped, so one is not kept from call to call.
        run = FfmpegRunner()
    result = run(ffmpeg_command(location, spec))
    count = len(result.output) // _SAMPLE_BYTES
    if count == 0:
        reason = _last_line(result.errors) or "ffmpeg gave no audio and no reason"
        raise AudioDecodeError(f"{location} could not be decoded: {reason}")
    # A program that was cut off can leave part of a sample at the end, which is dropped here.
    # Narrowing a view copies nothing, however long the track is.
    return float32_from_bytes(memoryview(result.output)[: count * _SAMPLE_BYTES])


def ffmpeg_command(path: Path, spec: AudioSpec) -> list[str]:
    """Give the ffmpeg command that decodes the file at `path` at the sample rate of `spec`.

    The command is a list of arguments for starting the program without a shell, so the path
    is one argument however it is spelt. It writes the first audio stream of the file to
    standard output, mixed down to one channel, as raw 32-bit floats in little-endian order.
    Only the sample rate of `spec` is used: the output is mono whatever `spec.channels` is.

    The mix is no louder than the channels it is made from. Two channels give half their sum.
    More than two give ffmpeg's standard downmix, scaled so that its weights add up to 1, and
    without the low-frequency channel. One channel is passed through as it is. This is what
    `-rematrix_maxval` is there for: when the output is floats, ffmpeg would otherwise make
    the mix louder than the channels, and let it go past full scale. The option works only on
    the output, so it comes after the input file; in front of it, it is taken and does nothing.
    """
    return [
        _FFMPEG,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-rematrix_maxval",
        "1.0",
        "-ac",
        "1",
        "-ar",
        str(spec.sample_rate),
        "-f",
        "f32le",
        "-",
    ]


def find_ffmpeg() -> Path:
    """Find the ffmpeg program on the system path, where the command expects it to be.

    The path is searched through this module's own `which`, so a test can put a stand-in
    there and not depend on what is installed.

    Returns:
        Where the program is.

    Raises:
        MissingDependencyError: If there is no ffmpeg on the system path.
    """
    found = which(_FFMPEG)
    if found is None:
        raise MissingDependencyError(_FFMPEG_NOT_FOUND)
    return Path(found)


def _last_line(text: str) -> str:
    """Give the last line of `text` that has something on it, or "" when no line has."""
    lines = text.strip().splitlines()
    return lines[-1].strip() if lines else ""

"""Running a command as a process, with a stand-in for what starts the process.

No test here starts ffmpeg or any other program. What the runner starts a process with is
replaced by a stand-in that starts nothing and hands back a process that ends the way the test
chose. Where a test needs a process that is still running, the stand-in process waits until it
is ended. The threads are kept in step with events and semaphores, never with sleeps, and
every wait has a time limit so that a broken test fails and does not hang.
"""

import errno
import struct
import subprocess
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from pathlib import Path

import pytest

from mlx_music_similarity import MissingDependencyError
from mlx_music_similarity.audio._ffmpeg import (
    FfmpegRunner,
    RunResult,
    RunStoppedError,
    decode,
    ffmpeg_command,
    find_ffmpeg,
)
from mlx_music_similarity.audio._spec import AudioSpec

# The types of the helpers that the conftest file hands out.
type PutFfmpegAt = Callable[[str | None], None]
type StartCall = Callable[[Callable[[], object]], Future[object]]

# How long a wait on another thread may take, in seconds. Nothing here takes more than a
# moment, so this only decides how soon a broken test fails.
TIMEOUT = 10.0

# The samples used here are exactly representable in float32, so this only allows for rounding
# in the comparison itself.
TOLERANCE = 1e-6

SPEC = AudioSpec(sample_rate=16_000, channels=1)

# A command to hand to the runner. Nothing runs it, so only its being a list of words matters.
COMMAND = ["ffmpeg", "-i", "/music/track.flac", "-"]

# Two samples, as the eight bytes ffmpeg would write for them.
TWO_SAMPLES = struct.pack("<2f", 0.5, -0.25)


class FakeProcess:
    """A stand-in for a process that was started: nothing runs, and it ends as it was set up to.

    Attributes:
        command: The command it was started with.
        options: The named arguments it was started with.
        returncode: Its exit code, which is None until it has been waited for to its end.
        killed: Whether it was told to end.
        waited: Whether it was waited for, apart from the wait for its outputs, once it had
            ended.
    """

    def __init__(
        self,
        command: list[str],
        options: dict[str, object],
        *,
        output: bytes,
        errors: bytes,
        exit_code: int,
        ended: bool,
        interrupted: bool,
        waiting: threading.Semaphore,
    ) -> None:
        self.command = command
        self.options = options
        self.returncode: int | None = None
        self.killed = False
        self.waited = False
        self._interrupted = interrupted
        self._output = output
        self._errors = errors
        self._exit_code = exit_code
        self._ended = threading.Event()
        if ended:
            self._ended.set()
        self._waiting = waiting

    def communicate(self) -> tuple[bytes, bytes]:
        """Wait for the process to end, and give what it wrote to its two outputs."""
        if self._interrupted:
            raise KeyboardInterrupt
        if not self._ended.is_set():
            self._waiting.release()
            if not self._ended.wait(TIMEOUT):
                raise AssertionError("the process was waited for and never ended")
        self.returncode = -9 if self.killed else self._exit_code
        return self._output, self._errors

    def kill(self) -> None:
        """End the process, as the code under test does."""
        self.killed = True
        self._ended.set()

    def wait(self) -> int:
        """Wait for the process, which has to have ended, and give its exit code."""
        if not self._ended.is_set():
            raise AssertionError("the process was waited for while nothing had ended it")
        self.waited = True
        self.returncode = -9 if self.killed else self._exit_code
        return self.returncode

    def release(self) -> None:
        """End the process without it counting as killed, to clear up after a test."""
        self._ended.set()


class FakePopen:
    """A stand-in for what starts a process: it starts nothing and hands out stand-ins.

    Attributes:
        started: The processes it handed out, in the order they were asked for.
        waiting: Goes up by one each time a process that has not ended starts being waited
            for, so a test can wait until that many processes are running.
    """

    def __init__(
        self,
        *,
        output: bytes,
        errors: bytes,
        exit_code: int,
        blocks: bool,
        missing: bool,
        interrupted: bool,
    ) -> None:
        self.started: list[FakeProcess] = []
        self.waiting = threading.Semaphore(0)
        self._output = output
        self._errors = errors
        self._exit_code = exit_code
        self._blocks = blocks
        self._missing = missing
        self._interrupted = interrupted
        self._lock = threading.Lock()

    def __call__(self, command: list[str], **options: object) -> FakeProcess:
        if self._missing:
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", command[0])
        with self._lock:
            process = FakeProcess(
                command,
                options,
                output=self._output,
                errors=self._errors,
                exit_code=self._exit_code,
                ended=not self._blocks and not self._interrupted,
                interrupted=self._interrupted,
                waiting=self.waiting,
            )
            self.started.append(process)
        return process

    def release(self) -> None:
        """End every process handed out, and let every later one end at once."""
        with self._lock:
            self._blocks = False
            for process in self.started:
                process.release()


# The type of the helper below.
type ReplacePopen = Callable[..., FakePopen]


@pytest.fixture
def replace_popen(monkeypatch: pytest.MonkeyPatch, start_call: StartCall) -> Iterator[ReplacePopen]:
    """Give a function that puts a stand-in where the runner starts a process, and returns it.

    A process from the stand-in has written `output` and `errors` and ends with `exit_code`.
    With `blocks` it is still running when it is waited for, and the wait lasts until the
    process is ended. With `missing` no process is started: the program counts as not there.
    With `interrupted` the process is still running when it is waited for, and that wait is
    left at once by a `KeyboardInterrupt`, as when Ctrl-C comes on the thread that waits.

    Every process still running when the test ends is ended then. `start_call` is asked for
    only so that this happens before the threads waiting on those processes are joined.
    """
    made: list[FakePopen] = []

    def replace(
        *,
        output: bytes = b"",
        errors: bytes = b"",
        exit_code: int = 0,
        blocks: bool = False,
        missing: bool = False,
        interrupted: bool = False,
    ) -> FakePopen:
        popen = FakePopen(
            output=output,
            errors=errors,
            exit_code=exit_code,
            blocks=blocks,
            missing=missing,
            interrupted=interrupted,
        )
        monkeypatch.setattr("mlx_music_similarity.audio._ffmpeg.Popen", popen)
        made.append(popen)
        return popen

    yield replace
    for popen in made:
        popen.release()


def test_command_reaches_the_process_as_the_list_it_was_given(replace_popen: ReplacePopen) -> None:
    popen = replace_popen()

    FfmpegRunner()(COMMAND)

    assert [process.command for process in popen.started] == [COMMAND]


def test_process_is_started_without_a_shell(replace_popen: ReplacePopen) -> None:
    popen = replace_popen()

    FfmpegRunner()(COMMAND)

    assert not popen.started[0].options.get("shell", False)


def test_process_is_given_no_standard_input(replace_popen: ReplacePopen) -> None:
    popen = replace_popen()

    FfmpegRunner()(COMMAND)

    assert popen.started[0].options.get("stdin") == subprocess.DEVNULL


def test_process_is_started_in_a_process_group_of_its_own(replace_popen: ReplacePopen) -> None:
    # A terminal sends Ctrl-C to every process of the group in front. A process left in the
    # caller's group would get it too, and end with part of the track written.
    popen = replace_popen()

    FfmpegRunner()(COMMAND)

    assert popen.started[0].options.get("process_group") == 0


def test_process_is_killed_and_waited_for_when_an_interrupt_ends_the_wait_for_it(
    replace_popen: ReplacePopen,
) -> None:
    # In a group of its own, the process does not get the Ctrl-C that the caller got. Left
    # alone, it would stay there for as long as the caller goes on.
    popen = replace_popen(output=TWO_SAMPLES, interrupted=True)

    with pytest.raises(KeyboardInterrupt):
        FfmpegRunner()(COMMAND)

    assert popen.started[0].killed
    assert popen.started[0].waited


def test_process_that_ended_by_itself_is_not_killed(replace_popen: ReplacePopen) -> None:
    popen = replace_popen(output=TWO_SAMPLES)

    FfmpegRunner()(COMMAND)

    assert not popen.started[0].killed


def test_both_outputs_of_the_process_are_collected_through_pipes(
    replace_popen: ReplacePopen,
) -> None:
    popen = replace_popen()

    FfmpegRunner()(COMMAND)

    options = popen.started[0].options
    assert (options.get("stdout"), options.get("stderr")) == (subprocess.PIPE, subprocess.PIPE)


def test_output_bytes_error_text_and_exit_code_of_the_process_are_returned(
    replace_popen: ReplacePopen,
) -> None:
    replace_popen(output=TWO_SAMPLES, errors=b"track.flac: damaged frame\n", exit_code=1)

    result = FfmpegRunner()(COMMAND)

    assert result == RunResult(
        output=TWO_SAMPLES, errors="track.flac: damaged frame\n", exit_code=1
    )


def test_error_output_is_read_as_utf_8(replace_popen: ReplacePopen) -> None:
    replace_popen(errors="/music/Élan.flac: Invalid data found\n".encode())

    result = FfmpegRunner()(COMMAND)

    assert result.errors == "/music/Élan.flac: Invalid data found\n"


def test_error_output_that_is_not_valid_text_is_returned_without_raising(
    replace_popen: ReplacePopen,
) -> None:
    replace_popen(errors=b"/music/\xff.flac: Invalid data found\n")

    result = FfmpegRunner()(COMMAND)

    assert result.errors.startswith("/music/")
    assert result.errors.endswith(".flac: Invalid data found\n")


def test_each_byte_of_the_error_output_that_is_not_utf_8_becomes_a_mark(
    replace_popen: ReplacePopen,
) -> None:
    replace_popen(errors=b"/music/\xff\xfe.flac: Invalid data found\n")

    result = FfmpegRunner()(COMMAND)

    assert result.errors == "/music/\ufffd\ufffd.flac: Invalid data found\n"


def test_stop_ends_a_process_that_is_running(
    replace_popen: ReplacePopen, start_call: StartCall
) -> None:
    popen = replace_popen(blocks=True)
    runner = FfmpegRunner()
    run = start_call(lambda: runner(COMMAND))
    assert popen.waiting.acquire(timeout=TIMEOUT)

    runner.stop()

    assert popen.started[0].killed
    # This only waits for the call to end, whichever way it ended.
    run.exception(timeout=TIMEOUT)


def test_stop_ends_every_process_that_is_running(
    replace_popen: ReplacePopen, start_call: StartCall
) -> None:
    popen = replace_popen(blocks=True)
    runner = FfmpegRunner()
    runs = [start_call(lambda: runner(COMMAND)) for _ in range(3)]
    for _ in runs:
        assert popen.waiting.acquire(timeout=TIMEOUT)

    runner.stop()

    assert [process.killed for process in popen.started] == [True, True, True]
    errors = [run.exception(timeout=TIMEOUT) for run in runs]
    assert all(isinstance(error, RunStoppedError) for error in errors)


def test_run_that_was_stopped_raises_run_stopped_error_and_returns_nothing(
    replace_popen: ReplacePopen, start_call: StartCall
) -> None:
    # The process had written whole samples when it was ended. Handed on, they would pass
    # for a track that was decoded to its end.
    popen = replace_popen(output=TWO_SAMPLES, blocks=True)
    runner = FfmpegRunner()
    run = start_call(lambda: runner(COMMAND))
    assert popen.waiting.acquire(timeout=TIMEOUT)

    runner.stop()
    error = run.exception(timeout=TIMEOUT)

    # A call that returned anything would have left the future with no error.
    assert isinstance(error, RunStoppedError)


def test_process_that_was_stopped_is_waited_for_until_it_has_ended(
    replace_popen: ReplacePopen, start_call: StartCall
) -> None:
    popen = replace_popen(blocks=True)
    runner = FfmpegRunner()
    run = start_call(lambda: runner(COMMAND))
    assert popen.waiting.acquire(timeout=TIMEOUT)

    runner.stop()
    error = run.exception(timeout=TIMEOUT)

    assert isinstance(error, RunStoppedError)
    assert popen.started[0].returncode is not None


def test_run_asked_for_after_a_stop_raises_run_stopped_error_and_starts_no_process(
    replace_popen: ReplacePopen,
) -> None:
    popen = replace_popen(output=TWO_SAMPLES)
    runner = FfmpegRunner()
    runner.stop()

    with pytest.raises(RunStoppedError):
        runner(COMMAND)

    assert popen.started == []


def test_second_stop_leaves_the_runner_stopped(replace_popen: ReplacePopen) -> None:
    popen = replace_popen(output=TWO_SAMPLES)
    runner = FfmpegRunner()
    runner.stop()

    runner.stop()

    with pytest.raises(RunStoppedError):
        runner(COMMAND)
    assert popen.started == []


def test_stop_leaves_alone_a_process_that_ended_by_itself_before(
    replace_popen: ReplacePopen,
) -> None:
    popen = replace_popen(output=TWO_SAMPLES)
    runner = FfmpegRunner()
    result = runner(COMMAND)

    runner.stop()

    assert result.output == TWO_SAMPLES
    assert not popen.started[0].killed


def test_stop_of_one_runner_leaves_another_runner_running_commands(
    replace_popen: ReplacePopen,
) -> None:
    replace_popen(output=TWO_SAMPLES)
    FfmpegRunner().stop()

    result = FfmpegRunner()(COMMAND)

    assert result.output == TWO_SAMPLES


def test_program_that_is_not_there_raises_missing_dependency_error(
    replace_popen: ReplacePopen,
) -> None:
    replace_popen(missing=True)

    with pytest.raises(MissingDependencyError):
        FfmpegRunner()(COMMAND)


def test_error_for_a_program_that_is_not_there_is_worded_as_the_one_from_the_search_for_it(
    replace_popen: ReplacePopen, put_ffmpeg_at: PutFfmpegAt
) -> None:
    put_ffmpeg_at(None)
    with pytest.raises(MissingDependencyError) as from_search:
        find_ffmpeg()
    replace_popen(missing=True)

    with pytest.raises(MissingDependencyError) as from_run:
        FfmpegRunner()(COMMAND)

    assert str(from_run.value) == str(from_search.value)


def test_decode_without_a_runner_runs_the_command_as_a_process(
    tmp_path: Path, replace_popen: ReplacePopen
) -> None:
    track = tmp_path / "track.flac"
    track.touch()
    popen = replace_popen(output=TWO_SAMPLES)

    samples = decode(track, SPEC)

    assert [process.command for process in popen.started] == [ffmpeg_command(track, SPEC)]
    assert samples.tolist() == pytest.approx([0.5, -0.25], abs=TOLERANCE)

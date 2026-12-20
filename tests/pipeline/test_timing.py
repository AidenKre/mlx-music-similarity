"""Recording where the time of a run goes, and writing a summary of it to the debug log.

No test here reads a real clock or waits for time to pass. The clock is a stand-in that stands
still until a test moves it, so every expected total is a sum that is written out in the test.

The stand-in keeps a time of its own for each thread: moving it on one thread does not move it
for any other. In a run, several threads are inside steps that are timed at the same moment.
With one time for all of them, the time of a step would depend on what the other threads
happened to do meanwhile. With a time for each thread, the time of a step is what was moved
inside that step, in whatever order the threads take their turns. A run is started and ended
on the thread that calls it, so the time of the whole run is what was moved on that thread.

Every call of the function that runs the tracks is made on a thread of its own, and the test
waits for it with a time limit, so that a call that never ends fails its test and does not
hang the run.
"""

import inspect
import logging
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest

from mlx_music_similarity import AudioDecodeError
from mlx_music_similarity.audio._spec import AudioSpec
from mlx_music_similarity.methods._base import Method
from mlx_music_similarity.pipeline._queue import ItemQueue
from mlx_music_similarity.pipeline._runner import analyze_tracks
from mlx_music_similarity.pipeline._timing import RunTimings, Stage

# The types of the helpers that the conftest file hands out.
type FakeMethod = Callable[..., Method]
type StartCall = Callable[[Callable[[], object]], Future[object]]

# How long a wait on another thread may take, in seconds. Nothing here takes more than a
# moment, so this only decides how soon a broken test fails.
TIMEOUT = 10.0

# Every time here is a whole number of eighths of a second, and sums of those are exact in
# floating point. So this allows for nothing, and is there because floats are never compared
# with `==`.
TOLERANCE = 1e-9

# The logger the summary is written to.
LOGGER = "mlx_music_similarity.pipeline"

# How long each step of a run takes by the stand-in clock, in seconds, in the runs that the
# `staged` helper makes.
DECODE = 3.0
PREPARE = 0.75
EVALUATE = 0.125
PUT = 1.25
TAKE = 0.5
COMPUTE = 1.5
COMBINE = 0.25
HAND_OVER = 2.0

# What a stand-in decoder does for a track: return these samples, or raise this error.
type Outcome = mx.array | Exception


def about(seconds: float) -> object:
    """Return what a number equals when it is within the tolerance of `seconds`."""
    return pytest.approx(seconds, abs=TOLERANCE)


def totals(timings: RunTimings) -> dict[Stage, float]:
    """Return the total of every stage."""
    return {stage: timings.seconds(stage) for stage in Stage}


class StandInClock:
    """A clock that stands still until a test moves it, with a time of its own for each thread.

    Every thread starts at 1000 seconds and not at 0, so that a reading of the clock cannot be
    taken for the time that passed.
    """

    def __init__(self) -> None:
        self._times = threading.local()

    def __call__(self) -> float:
        """Return the time of the thread that calls this, in seconds."""
        now: float = getattr(self._times, "now", 1000.0)
        return now

    def advance(self, seconds: float) -> None:
        """Move the time of the thread that calls this on by `seconds`."""
        self._times.now = self() + seconds


@pytest.fixture
def clock() -> StandInClock:
    """Give a stand-in clock that no time has passed on."""
    return StandInClock()


class SlowDecoder:
    """A stand-in for decoding, in which every track takes `DECODE` seconds by the clock.

    The time passes on the thread that makes the call, before the track gets what the test
    chose for it.

    Attributes:
        tracks: The tracks it knows, each with the path it is decoded from, in the order the
            test gave them.
    """

    def __init__(self, clock: StandInClock, outcomes: Mapping[str, Outcome]) -> None:
        self.tracks: list[tuple[object, Path]] = [
            (name, Path(f"/music/{name}.flac")) for name in outcomes
        ]
        self._clock = clock
        self._outcomes = {
            Path(f"/music/{name}.flac"): outcome for name, outcome in outcomes.items()
        }

    def __call__(self, path: Path, spec: AudioSpec) -> mx.array:
        """Let the time pass, then return the samples chosen for `path` or raise its error."""
        self._clock.advance(DECODE)
        outcome = self._outcomes[path]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def stop(self) -> None:
        """Do nothing: no call here goes on for longer than a moment."""


# The type of the helper below.
type Slow = Callable[[object, str, float], None]


@pytest.fixture
def slow(clock: StandInClock, monkeypatch: pytest.MonkeyPatch) -> Slow:
    """Give a function that makes every call of some function take time by the stand-in clock.

    It takes what holds the function, a class or a module, then the name of the function and
    a number of seconds. From then on each call moves the clock on by that much, on the thread
    making the call, before the function does its work.
    """

    def slow(holder: object, name: str, seconds: float) -> None:
        inner: Callable[..., Any] = getattr(holder, name)

        def slowed(*arguments: Any, **named: Any) -> Any:
            clock.advance(seconds)
            return inner(*arguments, **named)

        monkeypatch.setattr(holder, name, slowed)

    return slow


# The type of the helper below.
type Run = Callable[..., object]


@pytest.fixture
def run(start_call: StartCall) -> Run:
    """Give a function that makes one run on a thread of its own and waits for it to end.

    It takes the decoder, whose tracks are the tracks of the run, the method and the number
    of workers, and by name `timings` and `on_vector`. Left out, `timings` is left to the
    function under test and `on_vector` does nothing.

    It returns what the run returned or, if the run raised, what it raised. An error that is
    not an Exception is returned like any other: the thread the call is made on would not
    pass it on.
    """

    def run(
        decoder: SlowDecoder,
        method: Method,
        workers: int,
        *,
        timings: RunTimings | None = None,
        on_vector: Callable[[object, mx.array], None] = lambda track, vector: None,
    ) -> object:
        def call() -> object:
            try:
                return analyze_tracks(
                    decoder.tracks, method, workers, on_vector, decode=decoder, timings=timings
                )
            except BaseException as error:
                return error

        return start_call(call).result(TIMEOUT)

    return run


@pytest.fixture
def staged(clock: StandInClock, slow: Slow, run: Run, fake_method: FakeMethod) -> RunTimings:
    """Give the timings of a run in which every step took a set time by the stand-in clock.

    The run has two workers, batches of 4 items, and five tracks. "a", "b" and "c" hold 1, 3
    and 2 items and complete. "d" fails in its decoding, and "e" in its preparation, having
    no samples. So in whatever order the threads take their turns, the run makes:

    - 5 calls of the decoder, each of `DECODE` seconds.
    - 4 calls of the prepare step, for every track but "d", each of `PREPARE` seconds.
    - 3 evaluations on the decoding threads, of the items of "a", "b" and "c", and 2 on the
      calling thread, one for each batch, each of `EVALUATE` seconds.
    - 3 puts on the queue, each of `PUT` seconds.
    - 4 takes from the queue, each of `TAKE` seconds: one for each track that was put, and
      the one that finds the queue closed.
    - 2 calls of the compute step, since 6 items make a batch of 4 and one of 2, each of
      `COMPUTE` seconds.
    - 3 calls of the combine step, each of `COMBINE` seconds.
    - 3 vectors handed over, each taking `HAND_OVER` seconds, which is part of no stage.
    """
    method = fake_method(length=1, batch_size=4)
    slow(type(method), "prepare", PREPARE)
    slow(type(method), "compute", COMPUTE)
    slow(type(method), "combine", COMBINE)
    slow(mx, "eval", EVALUATE)
    slow(ItemQueue, "put", PUT)
    slow(ItemQueue, "take", TAKE)
    decoder = SlowDecoder(
        clock,
        {
            "a": mx.array([5.0]),
            "b": mx.array([1.0, 2.0, 3.0]),
            "c": mx.array([4.0, 6.0]),
            "d": AudioDecodeError("/music/d.flac could not be decoded: no audio"),
            "e": mx.zeros(0),
        },
    )
    timings = RunTimings(clock)

    failures = run(
        decoder,
        method,
        2,
        timings=timings,
        on_vector=lambda track, vector: clock.advance(HAND_OVER),
    )

    assert isinstance(failures, list)
    assert [track for track, _ in failures] == ["d", "e"]
    return timings


@pytest.fixture
def threads_take_turns_often() -> Iterator[None]:
    """Have Python switch between threads as often as it can, for this test only.

    Left alone, Python lets a thread run for milliseconds at a stretch, and threads that
    record at once would hardly ever cut in on each other in the middle of a recording. This
    does not make the outcome of a test depend on timing: recording that is right loses
    nothing however the threads take their turns. It only gives recording that is wrong the
    chance to show.
    """
    usual = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(usual)


class BrokenHandler(logging.Handler):
    """A log handler that fails to write whatever it is given.

    Attributes:
        attempts: How many records it was given to write.
    """

    def __init__(self) -> None:
        super().__init__()
        self.attempts = 0

    def emit(self, record: logging.LogRecord) -> None:
        """Count the record, and raise."""
        self.attempts += 1
        raise OSError("the log could not be written")


@pytest.fixture
def broken_log() -> Iterator[BrokenHandler]:
    """Turn the debug log of the pipeline on for this test, with a handler that cannot write."""
    logger = logging.getLogger(LOGGER)
    level = logger.level
    handler = BrokenHandler()
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    yield handler
    logger.setLevel(level)
    logger.removeHandler(handler)


def test_each_stage_adds_up_the_time_that_passed_inside_its_own_steps(clock: StandInClock) -> None:
    timings = RunTimings(clock)
    steps = [
        (Stage.DECODING, 2.0),
        (Stage.PREPARING, 0.5),
        (Stage.DECODING, 3.0),
        (Stage.WAITING_TO_PUT, 0.25),
        (Stage.WAITING_TO_TAKE, 4.0),
        (Stage.COMPUTING, 1.5),
        (Stage.PREPARING, 1.0),
        (Stage.COMPUTING, 0.125),
    ]

    for stage, seconds in steps:
        with timings.timed(stage):
            clock.advance(seconds)

    assert totals(timings) == {
        Stage.DECODING: about(2.0 + 3.0),
        Stage.PREPARING: about(0.5 + 1.0),
        Stage.WAITING_TO_PUT: about(0.25),
        Stage.WAITING_TO_TAKE: about(4.0),
        Stage.COMPUTING: about(1.5 + 0.125),
    }


def test_time_that_passes_outside_a_timed_step_is_added_to_no_stage(clock: StandInClock) -> None:
    timings = RunTimings(clock)

    clock.advance(8.0)
    with timings.timed(Stage.DECODING):
        clock.advance(2.5)
    clock.advance(16.0)

    assert totals(timings) == {
        Stage.DECODING: about(2.5),
        Stage.PREPARING: about(0.0),
        Stage.WAITING_TO_PUT: about(0.0),
        Stage.WAITING_TO_TAKE: about(0.0),
        Stage.COMPUTING: about(0.0),
    }


def test_time_of_a_step_that_raises_is_added_to_its_stage(clock: StandInClock) -> None:
    timings = RunTimings(clock)
    error = RuntimeError("the step went wrong")

    with pytest.raises(RuntimeError) as raised, timings.timed(Stage.WAITING_TO_PUT):
        clock.advance(1.75)
        raise error

    assert raised.value is error
    assert timings.seconds(Stage.WAITING_TO_PUT) == about(1.75)


def test_wall_time_is_what_passed_between_the_start_of_the_run_and_its_end(
    clock: StandInClock,
) -> None:
    timings = RunTimings(clock)

    clock.advance(4.0)
    timings.start(2)
    clock.advance(12.5)
    timings.end()
    clock.advance(8.0)

    assert timings.wall_seconds == about(12.5)


def test_completed_and_failed_tracks_are_counted_apart(clock: StandInClock) -> None:
    timings = RunTimings(clock)

    for _ in range(3):
        timings.count_completed()
    for _ in range(2):
        timings.count_failed()

    assert (timings.completed, timings.failed) == (3, 2)


def test_tracks_per_second_is_the_completed_tracks_over_the_wall_time(clock: StandInClock) -> None:
    timings = RunTimings(clock)

    timings.start(1)
    for _ in range(6):
        timings.count_completed()
    for _ in range(2):
        timings.count_failed()
    clock.advance(4.0)
    timings.end()

    # The 2 tracks that failed are left out: 6 / 4.
    assert timings.tracks_per_second == about(1.5)


def test_tracks_per_second_is_zero_when_no_time_passed(clock: StandInClock) -> None:
    timings = RunTimings(clock)

    timings.start(1)
    for _ in range(6):
        timings.count_completed()
    timings.end()

    assert timings.tracks_per_second == about(0.0)


def test_tracks_per_second_of_a_run_that_took_less_than_a_second(clock: StandInClock) -> None:
    timings = RunTimings(clock)

    timings.start(1)
    for _ in range(3):
        timings.count_completed()
    clock.advance(0.5)
    timings.end()

    assert timings.tracks_per_second == about(6.0)


def test_tracks_per_second_is_zero_when_the_clock_went_back(clock: StandInClock) -> None:
    timings = RunTimings(clock)

    timings.start(1)
    for _ in range(6):
        timings.count_completed()
    clock.advance(-2.0)
    timings.end()

    assert timings.tracks_per_second == about(0.0)


def test_tracks_per_second_is_zero_until_the_run_has_ended(clock: StandInClock) -> None:
    timings = RunTimings(clock)

    timings.start(1)
    for _ in range(6):
        timings.count_completed()
    clock.advance(4.0)

    assert timings.tracks_per_second == about(0.0)


def test_wall_time_may_be_longer_than_the_reading_of_the_clock_at_the_start(
    clock: StandInClock,
) -> None:
    timings = RunTimings(clock)

    timings.start(1)
    clock.advance(2500.0)
    timings.end()

    assert timings.wall_seconds == about(2500.0)


def test_time_of_a_step_may_be_longer_than_the_reading_of_the_clock_at_its_start(
    clock: StandInClock,
) -> None:
    timings = RunTimings(clock)

    with timings.timed(Stage.COMPUTING):
        clock.advance(2500.0)

    assert timings.seconds(Stage.COMPUTING) == about(2500.0)


def test_clock_that_is_used_when_none_is_given_never_goes_back() -> None:
    default = inspect.signature(RunTimings).parameters["clock"].default

    assert default is time.perf_counter


def test_times_recorded_by_several_threads_at_once_are_all_kept(
    clock: StandInClock, start_call: StartCall, threads_take_turns_often: None
) -> None:
    timings = RunTimings(clock)
    together = threading.Barrier(8, timeout=TIMEOUT)

    def record() -> None:
        together.wait()
        for _ in range(2000):
            with timings.timed(Stage.DECODING):
                clock.advance(0.25)

    for recording in [start_call(record) for _ in range(8)]:
        recording.result(TIMEOUT)

    assert timings.seconds(Stage.DECODING) == about(8 * 2000 * 0.25)


def test_tracks_counted_by_several_threads_at_once_are_all_counted(
    clock: StandInClock, start_call: StartCall, threads_take_turns_often: None
) -> None:
    timings = RunTimings(clock)
    together = threading.Barrier(8, timeout=TIMEOUT)

    def count() -> None:
        together.wait()
        for _ in range(2000):
            timings.count_completed()
            timings.count_failed()

    for counting in [start_call(count) for _ in range(8)]:
        counting.result(TIMEOUT)

    assert (timings.completed, timings.failed) == (8 * 2000, 8 * 2000)


def test_summary_gives_the_counts_the_wall_time_the_rate_and_the_total_of_each_stage(
    clock: StandInClock, start_call: StartCall
) -> None:
    timings = RunTimings(clock)

    def decode() -> None:
        # This is done on another thread, as it is in a run, so its time is not part of the
        # wall time.
        for stage, seconds in [
            (Stage.DECODING, 412.5),
            (Stage.PREPARING, 51.25),
            (Stage.WAITING_TO_PUT, 0.375),
        ]:
            with timings.timed(stage):
                clock.advance(seconds)
        for _ in range(3):
            timings.count_failed()

    timings.start(4)
    start_call(decode).result(TIMEOUT)
    with timings.timed(Stage.WAITING_TO_TAKE):
        clock.advance(2.125)
    with timings.timed(Stage.COMPUTING):
        clock.advance(119.75)
    for _ in range(1000):
        timings.count_completed()
    clock.advance(3.125)
    timings.end()

    # The wall time is 2.125 + 119.75 + 3.125 = 125, and 1000 / 125 = 8.
    assert timings.summary().splitlines() == [
        "analysis of tracks ended after 125.000 s: "
        "1000 completed, 3 failed, 8.00 completed per second",
        "  decoding threads (4, times added together): "
        "decoding 412.500 s, preparing 51.250 s, waiting for room on the queue 0.375 s",
        "  calling thread: "
        "waiting for tracks 2.125 s, computing batches (network and combining) 119.750 s",
    ]


def test_summary_is_logged_once_at_debug_level_when_the_run_ends(
    clock: StandInClock, caplog: pytest.LogCaptureFixture
) -> None:
    timings = RunTimings(clock)
    timings.start(1)

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        timings.end()

    logged = [(record.name, record.levelno, record.getMessage()) for record in caplog.records]
    assert logged == [(LOGGER, logging.DEBUG, timings.summary())]


def test_nothing_is_logged_when_debug_logging_is_off(
    clock: StandInClock, caplog: pytest.LogCaptureFixture
) -> None:
    timings = RunTimings(clock)
    timings.start(1)

    with caplog.at_level(logging.INFO, logger=LOGGER):
        timings.end()

    assert caplog.records == []


def test_summary_is_not_put_together_when_debug_logging_is_off(
    clock: StandInClock, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    timings = RunTimings(clock)
    timings.start(1)
    asked: list[RunTimings] = []
    summary = RunTimings.summary

    def watched_summary(self: RunTimings) -> str:
        asked.append(self)
        return summary(self)

    monkeypatch.setattr(RunTimings, "summary", watched_summary)

    with caplog.at_level(logging.INFO, logger=LOGGER):
        timings.end()

    assert asked == []


def test_ending_the_run_raises_nothing_when_the_summary_cannot_be_logged(
    clock: StandInClock, broken_log: BrokenHandler
) -> None:
    timings = RunTimings(clock)
    timings.start(1)
    clock.advance(2.0)

    timings.end()

    assert broken_log.attempts == 1
    assert timings.wall_seconds == about(2.0)


def test_time_in_the_decoder_counts_as_decoding_for_tracks_that_fail_as_well(
    staged: RunTimings,
) -> None:
    assert staged.seconds(Stage.DECODING) == about(5 * DECODE)


def test_time_in_the_prepare_step_and_in_evaluating_the_items_counts_as_preparing(
    staged: RunTimings,
) -> None:
    assert staged.seconds(Stage.PREPARING) == about(4 * PREPARE + 3 * EVALUATE)


def test_time_a_decoding_thread_takes_to_put_a_track_on_the_queue_counts_as_waiting_to_put(
    staged: RunTimings,
) -> None:
    assert staged.seconds(Stage.WAITING_TO_PUT) == about(3 * PUT)


def test_time_the_calling_thread_takes_to_take_from_the_queue_counts_as_waiting_to_take(
    staged: RunTimings,
) -> None:
    assert staged.seconds(Stage.WAITING_TO_TAKE) == about(4 * TAKE)


def test_time_in_computing_combining_and_evaluating_a_batch_counts_as_computing(
    staged: RunTimings,
) -> None:
    assert staged.seconds(Stage.COMPUTING) == about(2 * COMPUTE + 3 * COMBINE + 2 * EVALUATE)


def test_wall_time_of_a_run_is_all_the_time_that_passed_on_the_calling_thread(
    staged: RunTimings,
) -> None:
    # The takes come to 2 seconds, the batches to 4 and the handing over to 6. Nothing that
    # passed on a decoding thread is in it.
    taking = 4 * TAKE
    computing = 2 * COMPUTE + 3 * COMBINE + 2 * EVALUATE
    handing_over = 3 * HAND_OVER
    assert staged.wall_seconds == about(taking + computing + handing_over)


def test_run_counts_the_tracks_it_completed_and_the_tracks_that_failed(
    staged: RunTimings,
) -> None:
    assert (staged.completed, staged.failed) == (3, 2)


def test_run_logs_its_summary_once_at_debug_level(
    clock: StandInClock, run: Run, fake_method: FakeMethod, caplog: pytest.LogCaptureFixture
) -> None:
    decoder = SlowDecoder(clock, {"a": mx.array([5.0, 10.0, 15.0])})
    timings = RunTimings(clock)

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        outcome = run(decoder, fake_method(), 1, timings=timings)

    assert outcome == []
    logged = [(record.name, record.levelno, record.getMessage()) for record in caplog.records]
    assert logged == [(LOGGER, logging.DEBUG, timings.summary())]


def test_summary_of_a_run_with_more_workers_than_tracks_counts_the_threads_it_started(
    clock: StandInClock, run: Run, fake_method: FakeMethod, caplog: pytest.LogCaptureFixture
) -> None:
    decoder = SlowDecoder(clock, {"a": mx.array([5.0, 10.0, 15.0]), "b": mx.array([1.0, 2.0, 3.0])})

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        outcome = run(decoder, fake_method(), 4, timings=RunTimings(clock))

    assert outcome == []
    # Two tracks need no more than two threads, however many workers were asked for.
    assert "  decoding threads (2, times added together): " in caplog.records[0].getMessage()


def test_run_logs_nothing_when_debug_logging_is_off(
    clock: StandInClock, run: Run, fake_method: FakeMethod, caplog: pytest.LogCaptureFixture
) -> None:
    decoder = SlowDecoder(clock, {"a": mx.array([5.0, 10.0, 15.0])})

    with caplog.at_level(logging.INFO, logger=LOGGER):
        outcome = run(decoder, fake_method(), 1, timings=RunTimings(clock))

    assert outcome == []
    assert caplog.records == []


def test_run_that_is_given_no_timings_logs_a_summary_all_the_same(
    clock: StandInClock, run: Run, fake_method: FakeMethod, caplog: pytest.LogCaptureFixture
) -> None:
    decoder = SlowDecoder(clock, {"a": mx.array([5.0, 10.0, 15.0])})

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        outcome = run(decoder, fake_method(), 1)

    assert outcome == []
    # The times in it are read from the real clock, so only the counts are looked at.
    assert [(record.name, record.levelno) for record in caplog.records] == [(LOGGER, logging.DEBUG)]
    assert "1 completed, 0 failed" in caplog.records[0].getMessage()


def test_run_with_no_tracks_logs_nothing(
    clock: StandInClock, run: Run, fake_method: FakeMethod, caplog: pytest.LogCaptureFixture
) -> None:
    decoder = SlowDecoder(clock, {})

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        outcome = run(decoder, fake_method(), 1, timings=RunTimings(clock))

    assert outcome == []
    assert caplog.records == []


@pytest.mark.parametrize("kind", [RuntimeError, KeyboardInterrupt])
def test_run_that_an_error_on_the_calling_thread_ends_logs_its_summary(
    clock: StandInClock,
    run: Run,
    fake_method: FakeMethod,
    caplog: pytest.LogCaptureFixture,
    kind: type[BaseException],
) -> None:
    # A batch is one item, so "a" is handed over before the batch that holds "b" is computed.
    decoder = SlowDecoder(clock, {"a": mx.array([5.0, 10.0, 15.0]), "b": mx.array([1.0, 2.0, 3.0])})
    timings = RunTimings(clock)
    error = kind("the vector could not be stored")
    handed: list[object] = []

    def fail_the_second(track: object, vector: mx.array) -> None:
        handed.append(track)
        if len(handed) == 2:
            raise error

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        outcome = run(
            decoder, fake_method(batch_size=1), 1, timings=timings, on_vector=fail_the_second
        )

    assert outcome is error
    assert [record.getMessage() for record in caplog.records] == [timings.summary()]
    # The track whose handing over failed does not count as completed.
    assert timings.completed == 1


def test_run_that_an_error_on_a_decoding_thread_ends_logs_its_summary(
    clock: StandInClock, run: Run, fake_method: FakeMethod, caplog: pytest.LogCaptureFixture
) -> None:
    error = RuntimeError("ffmpeg was not found")
    decoder = SlowDecoder(clock, {"a": error})
    timings = RunTimings(clock)

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        outcome = run(decoder, fake_method(), 1, timings=timings)

    assert outcome is error
    assert [record.getMessage() for record in caplog.records] == [timings.summary()]


@pytest.mark.parametrize("kind", [RuntimeError, KeyboardInterrupt])
def test_error_that_ends_a_run_is_the_one_raised_when_the_summary_cannot_be_logged(
    clock: StandInClock,
    run: Run,
    fake_method: FakeMethod,
    broken_log: BrokenHandler,
    kind: type[BaseException],
) -> None:
    decoder = SlowDecoder(clock, {"a": mx.array([5.0, 10.0, 15.0])})
    error = kind("the vector could not be stored")

    def fail(track: object, vector: mx.array) -> None:
        raise error

    outcome = run(decoder, fake_method(), 1, timings=RunTimings(clock), on_vector=fail)

    assert broken_log.attempts == 1
    assert outcome is error


def test_run_returns_its_failures_when_the_summary_cannot_be_logged(
    clock: StandInClock, run: Run, fake_method: FakeMethod, broken_log: BrokenHandler
) -> None:
    error = AudioDecodeError("/music/a.flac could not be decoded: no audio")
    decoder = SlowDecoder(clock, {"a": error})

    outcome = run(decoder, fake_method(), 1, timings=RunTimings(clock))

    assert broken_log.attempts == 1
    assert outcome == [("a", error)]

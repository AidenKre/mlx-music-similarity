"""Analysing many tracks, decoding on worker threads and computing on the calling thread.

No test here decodes anything or starts a program. What decodes a track is replaced by a
stand-in that gives each path the samples, or raises the error, that the test chose for it.

The call under test is always made on a thread of its own, and the test waits for it with a
time limit, so that a call that never ends fails its test and does not hang the run. Where
threads have to be in a certain state, they are brought there with events and barriers, never
with sleeps, and every such wait has a time limit too. No test looks at the order in which
tracks finish.

A track is written as one number for each of its items. The item for the number v is the
three samples v, 2v and 3v. The stand-in method doubles every value and gives a track the mean
of its results, so the vector of a track is twice the mean of its numbers, then two and three
times that: a track written 1, 2, 3 has the vector 4, 8, 12.

Where a test needs a vector that cannot be used, the samples of a track are written out
instead: a track of the three samples 1, NaN and 3 has the vector 2, NaN, 6.
"""

import errno
import math
import struct
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import pytest

from mlx_music_similarity import AnalysisError, AudioDecodeError, MissingDependencyError
from mlx_music_similarity._mlx import to_list
from mlx_music_similarity.audio._ffmpeg import RunResult, RunStoppedError
from mlx_music_similarity.audio._spec import AudioSpec
from mlx_music_similarity.methods._base import Method
from mlx_music_similarity.pipeline._batching import Batcher
from mlx_music_similarity.pipeline._runner import Decoder, analyze_tracks, check_default_decoder
from mlx_music_similarity.pipeline._timing import RunTimings

# The types of the helpers that the conftest file hands out.
type FakeMethod = Callable[..., Method]
type BeforeStep = Callable[[str, Callable[[mx.array], object]], None]
type IsEvaluated = Callable[[mx.array], bool]
type PutFfmpegAt = Callable[[str | None], None]
type StartCall = Callable[[Callable[[], object]], Future[object]]

# How long a wait on another thread may take, in seconds. Nothing here takes more than a
# moment, so this only decides how soon a broken test fails.
TIMEOUT = 10.0

# No value here is above 128, and float32 values that size are less than 1e-5 apart. So this
# allows for the rounding of a mean and for nothing else.
TOLERANCE = 1e-4

# What a stand-in decoder does for a track: return these samples, or raise this error.
type Outcome = mx.array | Exception


def samples(*numbers: float, over: int = 0) -> mx.array:
    """Return the samples of a track with one item for each number, and `over` samples more."""
    values = [number * factor for number in numbers for factor in (1.0, 2.0, 3.0)]
    return mx.array(values + [0.0] * over)


def wait_for(event: threading.Event) -> None:
    """Wait for `event` on the thread that calls this, and fail if it does not come in time."""
    if not event.wait(TIMEOUT):
        raise AssertionError("a thread waited for something that never happened")


def mixed() -> dict[str, Outcome]:
    """Give seven tracks of 23 items between them, which fill five batches of 4 and one of 3.

    One has a single item, one exactly a batch of 4, one several batches, and one has samples
    left over that make no item. Only one of them fills whole batches, so in whatever order
    they arrive, batches hold items of more than one track.
    """
    return {
        "a": samples(5),
        "b": samples(1, 2, 4, 5),
        "c": samples(1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
        "d": samples(10, 20, 30),
        "e": samples(6, 8),
        "f": samples(9),
        "g": samples(3, 5, over=2),
    }


# The vector of each of those tracks. The means of their numbers are 5, 3, 5.5, 20, 7, 9 and 4.
MIXED_VECTORS = {
    "a": pytest.approx([10, 20, 30], abs=TOLERANCE),
    "b": pytest.approx([6, 12, 18], abs=TOLERANCE),
    "c": pytest.approx([11, 22, 33], abs=TOLERANCE),
    "d": pytest.approx([40, 80, 120], abs=TOLERANCE),
    "e": pytest.approx([14, 28, 42], abs=TOLERANCE),
    "f": pytest.approx([18, 36, 54], abs=TOLERANCE),
    "g": pytest.approx([8, 16, 24], abs=TOLERANCE),
}


def ones(count: int) -> dict[str, Outcome]:
    """Give `count` tracks of one item each, named "0", "1" and so on."""
    return {str(number): samples(number + 1) for number in range(count)}


class StandInDecoder:
    """A stand-in for decoding, which gives each track what the test chose for it.

    Attributes:
        tracks: The tracks it knows, each with the path it is decoded from, in the order
            the test gave them.
        calls: The path of each call, in the order the calls were made.
        specs: The form the audio was asked for in, for each call.
        before: Called with the path at the start of each call, on the thread making it. A
            test puts its own function here to hold a call up or to learn of it.
        stopped: Set from the moment the decoder is asked to stop.
        after_stop: Called each time the decoder is asked to stop, once that has been noted,
            on the thread asking. A test puts its own function here to hold the asking up.
        ended_by_stop: The path of each call that went on until the decoder was asked to stop.
    """

    def __init__(self, outcomes: Mapping[str, Outcome]) -> None:
        self.tracks: list[tuple[object, Path]] = [
            (name, Path(f"/music/{name}.flac")) for name in outcomes
        ]
        self._outcomes = {
            Path(f"/music/{name}.flac"): outcome for name, outcome in outcomes.items()
        }
        self.calls: list[Path] = []
        self.specs: list[AudioSpec] = []
        self.before: Callable[[Path], object] = lambda path: None
        self.stopped = threading.Event()
        self.after_stop: Callable[[], object] = lambda: None
        self.ended_by_stop: list[Path] = []

    def __call__(self, path: Path, spec: AudioSpec) -> mx.array:
        """Return the samples chosen for `path`, or raise the error chosen for it."""
        self.calls.append(path)
        self.specs.append(spec)
        self.before(path)
        outcome = self._outcomes[path]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def stop(self) -> None:
        """Note that the decoder was asked to stop. No call is ended by that alone."""
        self.stopped.set()
        self.after_stop()

    def until_stopped(self, path: Path) -> None:
        """Stay in the call for `path` until the decoder is asked to stop, then raise for it.

        A test calls this from its `before`. The call then ends the way a decode by ffmpeg
        does when its runner is stopped. If the decoder is never asked to stop, the wait runs
        out and the call is not noted as ended by a stop.
        """
        wait_for(self.stopped)
        self.ended_by_stop.append(path)
        raise RunStoppedError(f"the decoding of {path} was stopped")


@dataclass
class Analysis:
    """One call of the function under test, made on a thread of its own.

    Attributes:
        future: What tells that the call has ended, and how.
        handed: Each track that was handed back with its vector, in the order that happened.
        handed_on: The thread each of them was handed back on.
        callers: The thread the call was made on, once the call has started.
        returned: What the call returned, once it has.
    """

    future: Future[object]
    handed: list[tuple[object, mx.array]]
    handed_on: list[int]
    callers: list[int]
    returned: list[list[tuple[object, Exception]]]

    def failures(self) -> list[tuple[object, Exception]]:
        """Wait for the call to end, and give what it returned. Fail if it raised instead."""
        assert self.future.result(TIMEOUT) is None
        return self.returned[0]

    def error(self) -> BaseException | None:
        """Wait for the call to end, and give the error it raised, or None if it returned."""
        error = self.future.exception(TIMEOUT)
        if error is not None:
            return error
        # What is not an Exception reaches the future as its result: see `analyze`.
        result = self.future.result(TIMEOUT)
        return result if isinstance(result, BaseException) else None

    @property
    def caller(self) -> int:
        """The thread the call was made on. Ask only once the call has ended."""
        return self.callers[0]

    @property
    def vectors(self) -> dict[object, list[float]]:
        """The vector of each track that was handed back, as numbers."""
        return {track: to_list(vector, float) for track, vector in self.handed}


# The type of the helper below.
type Analyze = Callable[..., Analysis]


@pytest.fixture
def analyze(start_call: StartCall) -> Analyze:
    """Give a function that makes the call under test on a thread of its own.

    It takes the tracks, the method and the number of workers, and by name `decode`,
    `queue_bound`, `timings`, `files`, `on_vector` and `at_the_end`. `on_vector` is called for each
    track handed back, after the track has been noted, on the thread it was handed back on.
    `at_the_end` is called on the thread that made the call, the moment the call ends,
    however it ends.

    The thread the call is made on passes on an error that is an Exception and no other. A
    `KeyboardInterrupt` would end that thread and leave the test waiting for a call that was
    over. So what the call raises that is not an Exception is caught here and returned, and
    `Analysis.error` gives it like any other error.
    """

    def analyze(
        tracks: Sequence[tuple[object, Path]],
        method: Method,
        workers: int,
        *,
        decode: Decoder | None = None,
        queue_bound: int | None = None,
        timings: RunTimings | None = None,
        files: Path | None = None,
        on_vector: Callable[[object, mx.array], object] = lambda track, vector: None,
        at_the_end: Callable[[], object] = lambda: None,
    ) -> Analysis:
        handed: list[tuple[object, mx.array]] = []
        handed_on: list[int] = []
        callers: list[int] = []
        returned: list[list[tuple[object, Exception]]] = []

        def hand_back(track: object, vector: mx.array) -> None:
            handed.append((track, vector))
            handed_on.append(threading.get_ident())
            on_vector(track, vector)

        def call() -> BaseException | None:
            callers.append(threading.get_ident())
            try:
                returned.append(
                    analyze_tracks(
                        tracks,
                        method,
                        workers,
                        hand_back,
                        decode=decode,
                        queue_bound=queue_bound,
                        timings=timings,
                        files=files,
                    )
                )
            except Exception:
                raise
            except BaseException as error:
                return error
            finally:
                at_the_end()
            return None

        return Analysis(start_call(call), handed, handed_on, callers, returned)

    return analyze


class WatchedThread(threading.Thread):
    """A thread that tells a test whether it was waited for.

    Attributes:
        joined: Whether something has waited for the thread and found it ended.
    """

    joined = False

    def join(self, timeout: float | None = None) -> None:
        """Wait for the thread as asked, and note it if the thread has ended by then."""
        super().join(timeout)
        self.joined = not self.is_alive()


@pytest.fixture
def threads(monkeypatch: pytest.MonkeyPatch) -> list[WatchedThread]:
    """Give the list that every thread the function starts is added to as it is started.

    Each of them is a watched thread, put where the function makes its threads.
    """
    started: list[WatchedThread] = []

    class StartedThread(WatchedThread):
        def start(self) -> None:
            started.append(self)
            super().start()

    monkeypatch.setattr("mlx_music_similarity.pipeline._runner.Thread", StartedThread)
    return started


@pytest.fixture
def device() -> Iterator[mx.Device]:
    """Give the default device as the test finds it, and put it back when the test ends."""
    found = mx.default_device()
    yield found
    mx.set_default_device(found)


class StandInRunner:
    """A stand-in for the ffmpeg runner, which starts nothing.

    Every command gets the same audio: the three samples 5, 10 and 15, which make one item.

    Attributes:
        commands: The commands it was called with.
        stopped: Whether it has been told to stop.
    """

    def __init__(self) -> None:
        self.commands: list[list[str]] = []
        self.stopped = False

    def __call__(self, command: list[str]) -> RunResult:
        """Note the command, and return the audio as ffmpeg would have written it."""
        self.commands.append(command)
        return RunResult(output=struct.pack("<3f", 5.0, 10.0, 15.0), errors="", exit_code=0)

    def stop(self) -> None:
        """Note that the runner was told to stop. Nothing else is done about it."""
        self.stopped = True


@pytest.fixture
def runners(monkeypatch: pytest.MonkeyPatch) -> list[StandInRunner]:
    """Put a stand-in where the function makes its ffmpeg runner, and list each one made."""
    made: list[StandInRunner] = []

    def make() -> StandInRunner:
        made.append(StandInRunner())
        return made[-1]

    monkeypatch.setattr("mlx_music_similarity.pipeline._runner.FfmpegRunner", make)
    return made


@dataclass
class StoppedRun:
    """A run that an error in its second batch ended while tracks were being decoded.

    Attributes:
        error: What the call raised, or None if it returned.
        vectors: The vector of each track that was handed back, as numbers.
        joined: For each thread the run started, whether it had been waited for to its end
            the moment the call ended.
        ended_by_stop: The path of each decode that went on until it was asked to stop.
    """

    error: BaseException | None
    vectors: dict[object, list[float]]
    joined: list[bool]
    ended_by_stop: list[Path]


# The type of the helper below.
type FailTheSecondBatch = Callable[[BaseException], StoppedRun]


@pytest.fixture
def fail_the_second_batch(
    analyze: Analyze,
    fake_method: FakeMethod,
    before_step: BeforeStep,
    threads: list[WatchedThread],
) -> FailTheSecondBatch:
    """Give a function that makes a run whose second batch raises the error it is given.

    The run has two workers and batches of 4 items. Tracks "a" and "b" hold 4 items between
    them and so make the first batch, which completes both. Track "c" holds 4 and is the
    second batch, since it is not decoded until "a" and "b" have been handed back. The
    compute step raises the error once "d" and "e" are both being decoded, and each of those
    two decodes goes on until it is asked to stop. The function waits for the call to end.
    """

    def fail_the_second_batch(error: BaseException) -> StoppedRun:
        decoder = StandInDecoder(
            {
                "a": samples(5),
                "b": samples(1, 2, 6),
                "c": samples(1, 2, 3, 4),
                "d": samples(7),
                "e": samples(8),
            }
        )
        first_batch_is_back = threading.Event()
        both_are_decoding = threading.Event()
        back: list[object] = []
        decoding: list[Path] = []
        batches: list[int] = []
        joined: list[bool] = []

        def hold(path: Path) -> None:
            if path.stem == "c":
                wait_for(first_batch_is_back)
            elif path.stem in ("d", "e"):
                decoding.append(path)
                if len(decoding) >= 2:
                    both_are_decoding.set()
                decoder.until_stopped(path)

        def fail_the_second(items: mx.array) -> None:
            batches.append(items.shape[0])
            if len(batches) == 2:
                wait_for(both_are_decoding)
                raise error

        def note(track: object, vector: mx.array) -> None:
            back.append(track)
            if len(back) == 2:
                first_batch_is_back.set()

        decoder.before = hold
        before_step("compute", fail_the_second)
        analysis = analyze(
            decoder.tracks,
            fake_method(batch_size=4),
            2,
            decode=decoder,
            on_vector=note,
            at_the_end=lambda: joined.extend(thread.joined for thread in threads),
        )
        return StoppedRun(analysis.error(), analysis.vectors, joined, decoder.ended_by_stop)

    return fail_the_second_batch


@pytest.mark.parametrize("workers", [1, 4])
def test_every_track_gets_the_same_vector_with_one_worker_and_with_four(
    analyze: Analyze, fake_method: FakeMethod, workers: int
) -> None:
    decoder = StandInDecoder(mixed())

    analysis = analyze(decoder.tracks, fake_method(batch_size=4), workers, decode=decoder)

    assert analysis.failures() == []
    assert analysis.vectors == MIXED_VECTORS


def test_batches_are_filled_across_tracks_to_the_size_the_method_declares(
    analyze: Analyze, fake_method: FakeMethod, before_step: BeforeStep
) -> None:
    decoder = StandInDecoder(mixed())
    sizes: list[int] = []
    before_step("compute", lambda items: sizes.append(items.shape[0]))

    analysis = analyze(decoder.tracks, fake_method(batch_size=4), 4, decode=decoder)

    assert analysis.failures() == []
    # Batches that each held one track would have been ten, since "c" alone takes three.
    assert sizes == [4, 4, 4, 4, 4, 3]


def test_decoder_is_given_each_path_and_the_form_of_audio_the_method_declares(
    analyze: Analyze, fake_method: FakeMethod
) -> None:
    decoder = StandInDecoder(mixed())
    method = fake_method()

    analysis = analyze(decoder.tracks, method, 4, decode=decoder)

    assert analysis.failures() == []
    assert sorted(decoder.calls) == sorted(path for _, path in decoder.tracks)
    assert decoder.specs == [method.audio] * 7


def test_one_worker_decodes_the_tracks_in_the_order_given(
    analyze: Analyze, fake_method: FakeMethod
) -> None:
    decoder = StandInDecoder(mixed())

    analysis = analyze(decoder.tracks, fake_method(), 1, decode=decoder)

    assert analysis.failures() == []
    assert decoder.calls == [path for _, path in decoder.tracks]


@pytest.mark.parametrize(
    "error",
    [
        AudioDecodeError("/music/b.flac could not be decoded: no audio"),
        FileNotFoundError("there is no file at /music/b.flac"),
        IsADirectoryError("/music/b.flac is a directory, not a file"),
        PermissionError("/music/b.flac cannot be read by the current user"),
    ],
    ids=["not audio", "missing", "a directory", "unreadable"],
)
def test_track_whose_decoding_fails_is_reported_and_the_others_complete(
    analyze: Analyze, fake_method: FakeMethod, error: Exception
) -> None:
    decoder = StandInDecoder({"a": samples(5), "b": error, "c": samples(6, 8)})

    analysis = analyze(decoder.tracks, fake_method(), 4, decode=decoder)

    failures = analysis.failures()
    assert [track for track, _ in failures] == ["b"]
    assert failures[0][1] is error
    assert analysis.vectors == {
        "a": pytest.approx([10, 20, 30], abs=TOLERANCE),
        "c": pytest.approx([14, 28, 42], abs=TOLERANCE),
    }


def test_track_whose_preparation_fails_is_reported_and_the_others_complete(
    analyze: Analyze, fake_method: FakeMethod
) -> None:
    # The method turns away a track of fewer than 6 samples, and "b" has 3.
    decoder = StandInDecoder({"a": samples(1, 2), "b": samples(5), "c": samples(6, 8)})

    analysis = analyze(decoder.tracks, fake_method(shortest=6), 4, decode=decoder)

    failures = analysis.failures()
    assert [track for track, _ in failures] == ["b"]
    assert isinstance(failures[0][1], AnalysisError)
    assert str(failures[0][1]) == "a track needs at least 6 samples, and this one has 3"
    assert analysis.vectors == {
        "a": pytest.approx([3, 6, 9], abs=TOLERANCE),
        "c": pytest.approx([14, 28, 42], abs=TOLERANCE),
    }


def test_track_too_short_to_give_an_item_is_reported_and_the_others_complete(
    analyze: Analyze, fake_method: FakeMethod
) -> None:
    # An item takes 3 samples, and "b" has 2.
    decoder = StandInDecoder({"a": samples(5), "b": samples(over=2), "c": samples(6, 8)})

    analysis = analyze(decoder.tracks, fake_method(length=3), 4, decode=decoder)

    failures = analysis.failures()
    assert [track for track, _ in failures] == ["b"]
    assert isinstance(failures[0][1], AnalysisError)
    assert "/music/b.flac is too short to analyse" in str(failures[0][1])
    assert analysis.vectors == {
        "a": pytest.approx([10, 20, 30], abs=TOLERANCE),
        "c": pytest.approx([14, 28, 42], abs=TOLERANCE),
    }


# The samples of a track whose vector cannot be used, with the words its error says that in.
# The first three make one item and the vector 2, the value that is not finite, 6. The last
# makes two items and a vector of zeros.
UNUSABLE = pytest.mark.parametrize(
    ("unusable", "words"),
    [
        ([1.0, math.nan, 3.0], "not finite"),
        ([1.0, math.inf, 3.0], "not finite"),
        ([1.0, -math.inf, 3.0], "not finite"),
        ([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "nothing but zeros"),
    ],
    ids=["NaN", "infinity", "minus infinity", "all zeros"],
)


@UNUSABLE
def test_track_whose_vector_cannot_be_used_is_reported_and_the_others_in_its_batch_complete(
    analyze: Analyze,
    fake_method: FakeMethod,
    before_step: BeforeStep,
    unusable: list[float],
    words: str,
) -> None:
    decoder = StandInDecoder({"a": samples(5), "b": mx.array(unusable), "c": samples(6, 8)})
    sizes: list[int] = []
    before_step("compute", lambda items: sizes.append(items.shape[0]))

    analysis = analyze(decoder.tracks, fake_method(batch_size=8), 4, decode=decoder)

    failures = analysis.failures()
    assert [track for track, _ in failures] == ["b"]
    assert isinstance(failures[0][1], AnalysisError)
    assert "/music/b.flac" in str(failures[0][1])
    assert words in str(failures[0][1])
    # The tracks have fewer than 8 items between them, so one batch held them all.
    assert len(sizes) == 1
    assert analysis.vectors == {
        "a": pytest.approx([10, 20, 30], abs=TOLERANCE),
        "c": pytest.approx([14, 28, 42], abs=TOLERANCE),
    }


@UNUSABLE
def test_track_whose_vector_cannot_be_used_is_reported_when_a_batch_completes_it_alone(
    analyze: Analyze,
    fake_method: FakeMethod,
    before_step: BeforeStep,
    unusable: list[float],
    words: str,
) -> None:
    decoder = StandInDecoder({"a": samples(5), "b": mx.array(unusable), "c": samples(9)})
    sizes: list[int] = []
    before_step("compute", lambda items: sizes.append(items.shape[0]))

    # A batch is one item, so no batch completes more than one track.
    analysis = analyze(decoder.tracks, fake_method(batch_size=1), 1, decode=decoder)

    failures = analysis.failures()
    assert [track for track, _ in failures] == ["b"]
    assert isinstance(failures[0][1], AnalysisError)
    assert "/music/b.flac" in str(failures[0][1])
    assert words in str(failures[0][1])
    assert set(sizes) == {1}
    assert analysis.vectors == {
        "a": pytest.approx([10, 20, 30], abs=TOLERANCE),
        "c": pytest.approx([18, 36, 54], abs=TOLERANCE),
    }


def test_track_whose_vector_cannot_be_used_counts_as_failed_and_not_as_completed(
    analyze: Analyze, fake_method: FakeMethod
) -> None:
    # "b" is silent, so its vector is all zeros.
    decoder = StandInDecoder({"a": samples(5), "b": samples(0), "c": samples(6, 8)})
    timings = RunTimings()

    analysis = analyze(decoder.tracks, fake_method(), 2, decode=decoder, timings=timings)

    assert [track for track, _ in analysis.failures()] == ["b"]
    assert (timings.completed, timings.failed) == (2, 1)


def test_tracks_whose_vectors_cannot_be_used_are_returned_in_their_places_among_the_failures(
    analyze: Analyze, fake_method: FakeMethod
) -> None:
    # "b" and "e" cannot be decoded. "d" and "h" are silent, and "f" has a NaN.
    outcomes: dict[str, Outcome] = {name: samples(5) for name in "abcdefghi"}
    outcomes.update({name: AudioDecodeError(f"{name} could not be decoded") for name in "be"})
    outcomes.update({"d": samples(0), "f": mx.array([1.0, math.nan, 3.0]), "h": samples(0, 0)})
    decoder = StandInDecoder(outcomes)

    # The tracks have fewer than 8 items between them, so they are computed in one batch, when
    # every decoding is over. So "b" and "e" have both failed before "d", "f" and "h" do.
    analysis = analyze(decoder.tracks, fake_method(batch_size=8), 4, decode=decoder)

    assert [(track, type(error)) for track, error in analysis.failures()] == [
        ("b", AudioDecodeError),
        ("d", AnalysisError),
        ("e", AudioDecodeError),
        ("f", AnalysisError),
        ("h", AnalysisError),
    ]
    assert set(analysis.vectors) == {"a", "c", "g", "i"}


def test_failures_are_returned_in_the_order_the_tracks_were_given(
    analyze: Analyze, fake_method: FakeMethod
) -> None:
    errors = {name: AudioDecodeError(f"{name} could not be decoded") for name in "bdefh"}
    decoder = StandInDecoder({name: errors.get(name, samples(5)) for name in "abcdefghi"})

    analysis = analyze(decoder.tracks, fake_method(), 4, decode=decoder)

    assert analysis.failures() == [(name, errors[name]) for name in "bdefh"]
    assert set(analysis.vectors) == {"a", "c", "g", "i"}


def test_what_identifies_a_track_is_handed_back_as_it_is(
    analyze: Analyze, fake_method: FakeMethod
) -> None:
    # A list cannot be hashed, so this also shows that tracks are not looked up by what
    # identifies them.
    kept, failed = ["kept"], ["failed"]
    decoder = StandInDecoder({"a": samples(5), "b": AudioDecodeError("not audio")})
    tracks = [(kept, decoder.tracks[0][1]), (failed, decoder.tracks[1][1])]

    analysis = analyze(tracks, fake_method(), 2, decode=decoder)

    failures = analysis.failures()
    assert len(failures) == 1
    assert failures[0][0] is failed
    assert len(analysis.handed) == 1
    assert analysis.handed[0][0] is kept


def test_vector_is_handed_back_as_soon_as_its_track_is_complete(
    analyze: Analyze, fake_method: FakeMethod
) -> None:
    decoder = StandInDecoder({"a": samples(5), "b": samples(9)})
    first_is_back = threading.Event()

    def hold_the_second(path: Path) -> None:
        # The second track is not decoded until the vector of the first has been handed back,
        # which never happens if vectors are kept until the end.
        if len(decoder.calls) == 2:
            wait_for(first_is_back)

    decoder.before = hold_the_second

    # A batch is one item, so the first track is complete without the second.
    analysis = analyze(
        decoder.tracks,
        fake_method(batch_size=1),
        1,
        decode=decoder,
        on_vector=lambda track, vector: first_is_back.set(),
    )

    assert analysis.failures() == []
    assert analysis.vectors == {
        "a": pytest.approx([10, 20, 30], abs=TOLERANCE),
        "b": pytest.approx([18, 36, 54], abs=TOLERANCE),
    }


def test_vectors_are_handed_back_on_the_calling_thread(
    analyze: Analyze, fake_method: FakeMethod
) -> None:
    decoder = StandInDecoder(mixed())

    analysis = analyze(decoder.tracks, fake_method(batch_size=4), 4, decode=decoder)

    assert analysis.failures() == []
    assert analysis.handed_on == [analysis.caller] * 7


@pytest.fixture
def folders_given(fake_method: FakeMethod, monkeypatch: pytest.MonkeyPatch) -> list[Path | None]:
    """Give the list that the folder of files is added to each time the compute step is called.

    Each call adds what it was given for `files`, and then computes as before.
    """
    given: list[Path | None] = []
    stand_in = type(fake_method())
    compute = stand_in.compute

    def watched(self: Method, items: mx.array, files: Path | None = None) -> mx.array:
        given.append(files)
        return compute(self, items, files)

    monkeypatch.setattr(stand_in, "compute", watched)
    return given


def test_compute_step_is_given_the_folder_of_the_files_with_every_batch(
    analyze: Analyze, fake_method: FakeMethod, folders_given: list[Path | None]
) -> None:
    decoder = StandInDecoder(mixed())
    folder = Path("/cache/fake/1")

    analysis = analyze(decoder.tracks, fake_method(batch_size=4), 2, decode=decoder, files=folder)

    assert analysis.failures() == []
    # 23 items make five batches of 4 and one of 3.
    assert folders_given == [folder] * 6


def test_compute_step_is_given_no_folder_when_the_caller_gives_none(
    analyze: Analyze, fake_method: FakeMethod, folders_given: list[Path | None]
) -> None:
    decoder = StandInDecoder(mixed())

    analysis = analyze(decoder.tracks, fake_method(batch_size=4), 2, decode=decoder)

    assert analysis.failures() == []
    assert folders_given == [None] * 6


def test_preparation_runs_on_the_decoding_threads_and_not_on_the_calling_thread(
    analyze: Analyze,
    fake_method: FakeMethod,
    before_step: BeforeStep,
    threads: list[WatchedThread],
) -> None:
    decoder = StandInDecoder(mixed())
    prepared_on: list[int | None] = []
    before_step("prepare", lambda samples: prepared_on.append(threading.get_ident()))

    analysis = analyze(decoder.tracks, fake_method(batch_size=4), 4, decode=decoder)

    assert analysis.failures() == []
    assert len(prepared_on) == 7
    assert analysis.caller not in prepared_on
    assert set(prepared_on) <= {thread.ident for thread in threads}


def test_compute_step_runs_on_the_calling_thread(
    analyze: Analyze, fake_method: FakeMethod, before_step: BeforeStep
) -> None:
    decoder = StandInDecoder(mixed())
    computed_on: list[int] = []
    before_step("compute", lambda items: computed_on.append(threading.get_ident()))

    analysis = analyze(decoder.tracks, fake_method(batch_size=4), 4, decode=decoder)

    assert analysis.failures() == []
    assert computed_on == [analysis.caller] * 6


def test_items_hold_their_values_when_they_reach_the_calling_thread(
    analyze: Analyze,
    fake_method: FakeMethod,
    is_evaluated: IsEvaluated,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A batch is cut from the items of its tracks, and what is cut holds no values of its own
    # until the batch is computed. So the items are looked at as the batcher is given them.
    decoder = StandInDecoder(mixed())
    held: list[bool] = []
    added_on: list[int] = []
    add = Batcher.add

    def watched_add(self: Batcher[object], track: object, items: mx.array) -> None:
        held.append(is_evaluated(items))
        added_on.append(threading.get_ident())
        add(self, track, items)

    monkeypatch.setattr(Batcher, "add", watched_add)

    analysis = analyze(decoder.tracks, fake_method(batch_size=4), 4, decode=decoder)

    assert analysis.failures() == []
    assert held == [True] * 7
    assert added_on == [analysis.caller] * 7


def test_items_of_a_track_are_evaluated_once_on_the_thread_that_prepared_them(
    analyze: Analyze,
    fake_method: FakeMethod,
    before_step: BeforeStep,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decoder = StandInDecoder(mixed())
    prepared_on: list[int] = []
    evaluated_on: list[int] = []
    before_step("prepare", lambda samples: prepared_on.append(threading.get_ident()))
    evaluate = mx.eval

    def watched_eval(*arrays: object) -> None:
        evaluated_on.append(threading.get_ident())
        evaluate(*arrays)

    monkeypatch.setattr(mx, "eval", watched_eval)

    analysis = analyze(decoder.tracks, fake_method(batch_size=4), 4, decode=decoder)

    assert analysis.failures() == []
    # Whatever was evaluated on the calling thread was a batch. The rest is one evaluation
    # for each track, by each thread as many as it prepared.
    elsewhere = [thread for thread in evaluated_on if thread != analysis.caller]
    assert len(elsewhere) == 7
    assert sorted(elsewhere) == sorted(prepared_on)


def test_compute_step_sees_the_default_device_the_run_started_with(
    analyze: Analyze, fake_method: FakeMethod, before_step: BeforeStep, device: mx.Device
) -> None:
    decoder = StandInDecoder({"a": samples(5), "b": samples(9)})
    computing = threading.Event()
    preparations: list[None] = []
    seen: list[mx.Device] = []

    def hold_the_second(samples: mx.array) -> None:
        # The second track stays in its preparation until a batch is being computed, so that
        # the device is looked at while a track is being prepared.
        preparations.append(None)
        if len(preparations) == 2:
            wait_for(computing)

    def look(items: mx.array) -> None:
        seen.append(mx.default_device())
        computing.set()

    before_step("prepare", hold_the_second)
    before_step("compute", look)

    # A batch is one item, so the first track is computed without the second.
    analysis = analyze(decoder.tracks, fake_method(batch_size=1), 1, decode=decoder)

    assert analysis.failures() == []
    assert seen == [device, device]


def test_run_leaves_the_default_device_as_it_found_it(
    analyze: Analyze, fake_method: FakeMethod, before_step: BeforeStep, device: mx.Device
) -> None:
    decoder = StandInDecoder({"a": samples(5), "b": samples(9)})
    both_preparing = threading.Barrier(2, timeout=TIMEOUT)
    first_is_back = threading.Event()
    entered: list[int] = []

    def overlap(samples: mx.array) -> None:
        # Both tracks are in their preparation at once. The one that got there first leaves
        # first, and the other only once the vector of the first has been handed back. That
        # is the order in which two blocks that each switched the device and put it back
        # would leave it switched.
        entered.append(threading.get_ident())
        both_preparing.wait()
        if entered[0] != threading.get_ident():
            wait_for(first_is_back)

    before_step("prepare", overlap)

    # A batch is one item, so the first track is complete without the second.
    analysis = analyze(
        decoder.tracks,
        fake_method(batch_size=1),
        2,
        decode=decoder,
        on_vector=lambda track, vector: first_is_back.set(),
    )

    assert analysis.failures() == []
    assert set(analysis.vectors) == {"a", "b"}
    assert mx.default_device() == device


def test_one_thread_is_started_for_each_worker_when_there_are_more_tracks_than_workers(
    analyze: Analyze, fake_method: FakeMethod, threads: list[WatchedThread]
) -> None:
    decoder = StandInDecoder(mixed())

    analysis = analyze(decoder.tracks, fake_method(), 4, decode=decoder)

    assert analysis.failures() == []
    assert len(threads) == 4


def test_no_more_threads_are_started_than_there_are_tracks(
    analyze: Analyze, fake_method: FakeMethod, threads: list[WatchedThread]
) -> None:
    decoder = StandInDecoder({"a": samples(5), "b": samples(9)})

    analysis = analyze(decoder.tracks, fake_method(), 4, decode=decoder)

    assert analysis.failures() == []
    assert len(threads) == 2
    assert set(analysis.vectors) == {"a", "b"}


def test_no_thread_is_started_when_there_are_no_tracks(
    analyze: Analyze, fake_method: FakeMethod, threads: list[WatchedThread]
) -> None:
    decoder = StandInDecoder({})

    analysis = analyze([], fake_method(), 4, decode=decoder)

    assert analysis.failures() == []
    assert threads == []
    assert analysis.handed == []


def test_every_thread_has_been_waited_for_to_its_end_when_the_call_returns(
    analyze: Analyze, fake_method: FakeMethod, threads: list[WatchedThread]
) -> None:
    decoder = StandInDecoder(mixed())
    joined: list[bool] = []

    analysis = analyze(
        decoder.tracks,
        fake_method(),
        4,
        decode=decoder,
        at_the_end=lambda: joined.extend(thread.joined for thread in threads),
    )

    assert analysis.failures() == []
    assert joined == [True] * 4


def test_several_workers_decode_at_the_same_time(analyze: Analyze, fake_method: FakeMethod) -> None:
    decoder = StandInDecoder({"a": samples(5), "b": samples(9)})
    # A decode only ends once another one has started, which one worker at a time never
    # brings about.
    together = threading.Barrier(2, timeout=TIMEOUT)
    decoder.before = lambda path: together.wait()

    analysis = analyze(decoder.tracks, fake_method(), 2, decode=decoder)

    assert analysis.failures() == []
    assert analysis.vectors == {
        "a": pytest.approx([10, 20, 30], abs=TOLERANCE),
        "b": pytest.approx([18, 36, 54], abs=TOLERANCE),
    }


def test_decoders_wait_for_room_on_a_full_queue_and_every_track_still_completes(
    analyze: Analyze, fake_method: FakeMethod
) -> None:
    decoder = StandInDecoder(ones(10))
    all_held_up = threading.Event()
    decoded_by_then: list[int] = []

    def count(path: Path) -> None:
        if len(decoder.calls) >= 5:
            all_held_up.set()

    def hold_the_first(track: object, vector: mx.array) -> None:
        # While the first vector is being handed back, nothing is taken off the queue. One
        # track has been taken, the queue has room for one, and each of the three workers can
        # have one in hand. So once five decodes have started, the queue is full and every
        # worker has a track it cannot put there, and no sixth decode can start.
        if not decoded_by_then:
            wait_for(all_held_up)
            decoded_by_then.append(len(decoder.calls))

    decoder.before = count

    # A batch is one item, so the first vector is handed back when one track has been taken.
    analysis = analyze(
        decoder.tracks,
        fake_method(batch_size=1),
        3,
        decode=decoder,
        queue_bound=1,
        on_vector=hold_the_first,
    )

    assert analysis.failures() == []
    assert decoded_by_then == [5]
    assert set(analysis.vectors) == {str(number) for number in range(10)}


def test_queue_takes_no_more_than_a_few_batches_when_the_caller_gives_no_bound(
    analyze: Analyze,
    fake_method: FakeMethod,
    before_step: BeforeStep,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decoder = StandInDecoder(ones(12))
    computing = threading.Event()
    worker_got_as_far_as_it_can = threading.Event()
    decoded_by_then: list[int] = []

    class WatchedCondition(threading.Condition):
        """A condition that tells the test when the worker starts to wait for room."""

        def wait(self, timeout: float | None = None) -> bool:
            """Note a wait that starts while the first batch is held, then wait as asked."""
            # The calling thread is in its compute step from then on and waits for nothing
            # here, so whoever does is the worker, with a track the queue has no room for.
            if computing.is_set():
                worker_got_as_far_as_it_can.set()
            return super().wait(timeout)

    def hold_the_second(path: Path) -> None:
        # The second track is not decoded until the first batch is being held. Up to then the
        # worker has put one track on the queue, which is too few for it to have to wait.
        if len(decoder.calls) == 2:
            wait_for(computing)
        # On a queue that takes whatever comes, the worker never waits and gets to the end.
        if len(decoder.calls) == 12:
            worker_got_as_far_as_it_can.set()

    def hold_the_first(items: mx.array) -> None:
        # While the first batch is held here, nothing is taken off the queue.
        if not decoded_by_then:
            computing.set()
            wait_for(worker_got_as_far_as_it_can)
            decoded_by_then.append(len(decoder.calls))

    monkeypatch.setattr("mlx_music_similarity.pipeline._queue.Condition", WatchedCondition)
    decoder.before = hold_the_second
    before_step("compute", hold_the_first)

    # A batch is one item, so the first batch is held when one track has been taken.
    analysis = analyze(decoder.tracks, fake_method(batch_size=1), 1, decode=decoder)

    assert analysis.failures() == []
    # One track is in the batch that is held. The queue takes four batches, which is four
    # tracks here, and the worker has one more in hand. The other six have to wait.
    assert len(decoded_by_then) == 1
    assert decoded_by_then[0] <= 6
    assert set(analysis.vectors) == {str(number) for number in range(12)}


def test_queue_given_no_bound_counts_the_items_of_its_tracks_against_batches_of_items(
    analyze: Analyze,
    fake_method: FakeMethod,
    before_step: BeforeStep,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decoder = StandInDecoder({str(number): samples(1, 2, 3, 4) for number in range(12)})
    computing = threading.Event()
    worker_got_as_far_as_it_can = threading.Event()
    decoded_by_then: list[int] = []

    class WatchedCondition(threading.Condition):
        """A condition that tells the test when the worker starts to wait for room."""

        def wait(self, timeout: float | None = None) -> bool:
            """Note a wait that starts while the first batch is held, then wait as asked."""
            # The calling thread is in its compute step from then on and waits for nothing
            # here, so whoever does is the worker, with a track the queue has no room for.
            if computing.is_set():
                worker_got_as_far_as_it_can.set()
            return super().wait(timeout)

    def hold_the_second(path: Path) -> None:
        # The second track is not decoded until the first batch is being held, so by then the
        # first track has been taken off the queue and the queue is empty.
        if len(decoder.calls) == 2:
            wait_for(computing)
        # On a queue that takes whatever comes, the worker never waits and gets to the end.
        if len(decoder.calls) == 12:
            worker_got_as_far_as_it_can.set()

    def hold_the_first(items: mx.array) -> None:
        # While the first batch is held here, nothing is taken off the queue.
        if not decoded_by_then:
            computing.set()
            wait_for(worker_got_as_far_as_it_can)
            decoded_by_then.append(len(decoder.calls))

    monkeypatch.setattr("mlx_music_similarity.pipeline._queue.Condition", WatchedCondition)
    decoder.before = hold_the_second
    before_step("compute", hold_the_first)

    # A batch is two items and a track holds four, so the first batch is held when one track
    # has been taken.
    analysis = analyze(decoder.tracks, fake_method(batch_size=2), 1, decode=decoder)

    assert analysis.failures() == []
    # The queue takes four batches, which is eight items: two tracks of four. The worker has
    # decoded those two after the first, and holds a fourth that it cannot put. A queue that
    # counted tracks, or batches, in place of items would have let a different number in.
    assert decoded_by_then == [4]
    assert set(analysis.vectors) == {str(number) for number in range(12)}


def test_error_raised_while_decoders_wait_on_a_full_queue_is_raised_once_every_thread_has_ended(
    analyze: Analyze, fake_method: FakeMethod, threads: list[WatchedThread]
) -> None:
    decoder = StandInDecoder(ones(10))
    all_held_up = threading.Event()
    error = RuntimeError("the vector could not be stored")
    joined: list[bool] = []

    def count(path: Path) -> None:
        if len(decoder.calls) >= 5:
            all_held_up.set()

    def fail(track: object, vector: mx.array) -> None:
        # As in the test above, by now every worker has a track that the full queue has no
        # room for, and from here on nothing takes a track off it.
        wait_for(all_held_up)
        raise error

    decoder.before = count

    # A batch is one item, so the first vector is handed back when one track has been taken.
    analysis = analyze(
        decoder.tracks,
        fake_method(batch_size=1),
        3,
        decode=decoder,
        queue_bound=1,
        on_vector=fail,
        at_the_end=lambda: joined.extend(thread.joined for thread in threads),
    )

    assert analysis.error() is error
    assert joined == [True] * 3


def test_error_that_is_not_about_a_track_is_raised_once_every_thread_has_ended(
    analyze: Analyze, fake_method: FakeMethod, threads: list[WatchedThread]
) -> None:
    error = MissingDependencyError("ffmpeg was not found")
    decoder = StandInDecoder({"a": samples(5), "b": error, "c": samples(6, 8), "d": samples(9)})
    joined: list[bool] = []

    analysis = analyze(
        decoder.tracks,
        fake_method(),
        2,
        decode=decoder,
        at_the_end=lambda: joined.extend(thread.joined for thread in threads),
    )

    assert analysis.error() is error
    assert joined == [True] * 2


def test_error_from_the_system_other_than_the_three_about_a_file_stops_the_run_and_is_raised(
    analyze: Analyze, fake_method: FakeMethod
) -> None:
    # A file that is missing, is a directory or may not be read is the matter of its own track.
    # Any other error from the system may as well be about the machine, as when a disk fails
    # or no more files can be opened, so it is not put down to the track it came up on.
    error = OSError(errno.EIO, "Input/output error")
    decoder = StandInDecoder({"a": samples(5), "b": error, "c": samples(6, 8)})

    analysis = analyze(decoder.tracks, fake_method(), 2, decode=decoder)

    assert analysis.error() is error
    assert analysis.returned == []


def test_error_on_a_decoding_thread_that_is_not_an_exception_is_raised_once_every_thread_has_ended(
    analyze: Analyze, fake_method: FakeMethod, threads: list[WatchedThread]
) -> None:
    # What a call to exit raises is no Exception. Left to end its thread, it would take the
    # track in hand with it, and the call would return as if nothing had gone wrong.
    error = SystemExit("the decoding thread was told to exit")
    decoder = StandInDecoder(
        {"a": samples(5), "b": samples(9), "c": samples(6, 8), "d": samples(9)}
    )
    joined: list[bool] = []

    def exit_at_b(path: Path) -> None:
        if path.stem == "b":
            raise error

    decoder.before = exit_at_b

    analysis = analyze(
        decoder.tracks,
        fake_method(),
        2,
        decode=decoder,
        at_the_end=lambda: joined.extend(thread.joined for thread in threads),
    )

    assert analysis.error() is error
    assert joined == [True] * 2


def test_error_on_a_decoding_thread_that_is_not_about_a_track_gets_a_note_naming_the_file(
    analyze: Analyze, fake_method: FakeMethod
) -> None:
    # The error itself says nothing of the file, and with several workers nothing else tells
    # which track it came up on.
    error = RuntimeError("the memory for the samples could not be had")
    decoder = StandInDecoder({"a": samples(5), "b": samples(9), "c": error, "d": samples(6, 8)})

    analysis = analyze(decoder.tracks, fake_method(), 2, decode=decoder)

    assert analysis.error() is error
    assert str(error) == "the memory for the samples could not be had"
    notes: list[str] = getattr(error, "__notes__", [])
    assert len(notes) == 1
    assert "/music/c.flac" in notes[0]


def test_error_on_a_decoding_thread_that_is_not_an_exception_gets_a_note_naming_the_file(
    analyze: Analyze, fake_method: FakeMethod
) -> None:
    # What a call to exit raises while a track is decoded stops the run like any other error
    # that is not about a track, and says as little of the file.
    error = SystemExit("the decoding thread was told to exit")
    decoder = StandInDecoder({"a": samples(5), "b": samples(9), "c": samples(6, 8)})

    def exit_at_b(path: Path) -> None:
        if path.stem == "b":
            raise error

    decoder.before = exit_at_b

    analysis = analyze(decoder.tracks, fake_method(), 2, decode=decoder)

    assert analysis.error() is error
    notes: list[str] = getattr(error, "__notes__", [])
    assert len(notes) == 1
    assert "/music/b.flac" in notes[0]


class ErrorThatRefusesANote(RuntimeError):
    """An error whose own way of taking a note raises."""

    def add_note(self, note: str, /) -> None:
        """Take no note, and raise an error of another type for the attempt."""
        raise AttributeError("this error takes no notes")


def test_error_on_a_decoding_thread_that_takes_no_note_is_raised_as_it_is(
    analyze: Analyze, fake_method: FakeMethod
) -> None:
    # The note is a help for whoever reads the error. Where it cannot be added, the error
    # that came up is still the one the caller has to get, not one about the note.
    error = ErrorThatRefusesANote("the decoder gave up")
    decoder = StandInDecoder({"a": samples(5), "b": error, "c": samples(6, 8)})

    analysis = analyze(decoder.tracks, fake_method(), 2, decode=decoder)

    assert analysis.error() is error


# What stops a run from the calling thread: an error, and what Ctrl-C raises there.
STOPPERS = pytest.mark.parametrize("kind", [RuntimeError, KeyboardInterrupt])


@STOPPERS
def test_error_raised_by_a_batch_is_raised_as_it_is(
    fail_the_second_batch: FailTheSecondBatch, kind: type[BaseException]
) -> None:
    error = kind("the batch could not be computed")

    run = fail_the_second_batch(error)

    assert run.error is error


@STOPPERS
def test_tracks_completed_before_a_batch_fails_were_handed_back_with_their_vectors(
    fail_the_second_batch: FailTheSecondBatch, kind: type[BaseException]
) -> None:
    run = fail_the_second_batch(kind("the batch could not be computed"))

    # The numbers of "a" and "b" have the means 5 and 3. "c" was in the batch that failed.
    assert run.vectors == {
        "a": pytest.approx([10, 20, 30], abs=TOLERANCE),
        "b": pytest.approx([6, 12, 18], abs=TOLERANCE),
    }


@STOPPERS
def test_every_thread_has_been_waited_for_to_its_end_when_a_batch_fails(
    fail_the_second_batch: FailTheSecondBatch, kind: type[BaseException]
) -> None:
    run = fail_the_second_batch(kind("the batch could not be computed"))

    assert run.joined == [True] * 2


@STOPPERS
def test_every_decode_that_is_running_when_a_batch_fails_is_asked_to_stop(
    fail_the_second_batch: FailTheSecondBatch, kind: type[BaseException]
) -> None:
    run = fail_the_second_batch(kind("the batch could not be computed"))

    assert sorted(run.ended_by_stop) == [Path("/music/d.flac"), Path("/music/e.flac")]


def test_worker_takes_no_new_track_once_the_decodes_have_been_asked_to_stop(
    analyze: Analyze,
    fake_method: FakeMethod,
    before_step: BeforeStep,
    threads: list[WatchedThread],
) -> None:
    decoder = StandInDecoder({"a": samples(5), "b": AudioDecodeError("not audio"), "c": samples(9)})
    decoding_b = threading.Event()
    error = RuntimeError("the batch could not be computed")

    def hold_b(path: Path) -> None:
        # "b" is being decoded when the run is stopped, and fails for a reason of its own
        # after that. A track that fails is not put on the queue, so nothing but the stop
        # itself keeps the worker from going on to "c".
        if path.stem == "b":
            decoding_b.set()
            wait_for(decoder.stopped)

    def fail(items: mx.array) -> None:
        wait_for(decoding_b)
        raise error

    def wait_for_the_worker() -> None:
        # The asking does not end before the one worker has. So whatever the worker does
        # after "b", it does with nothing in its way that is only put there afterwards.
        threads[0].join(TIMEOUT)

    decoder.before = hold_b
    decoder.after_stop = wait_for_the_worker
    before_step("compute", fail)

    # A batch is one item, so the first batch is computed without the second track.
    analysis = analyze(decoder.tracks, fake_method(batch_size=1), 1, decode=decoder)

    assert analysis.error() is error
    assert decoder.calls == [Path("/music/a.flac"), Path("/music/b.flac")]


def test_error_on_a_decoding_thread_is_raised_once_running_decodes_were_stopped_and_threads_ended(
    analyze: Analyze, fake_method: FakeMethod, threads: list[WatchedThread]
) -> None:
    error = MissingDependencyError("ffmpeg was not found")
    decoder = StandInDecoder({"a": error, "b": samples(9)})
    decoding_b = threading.Event()
    joined: list[bool] = []

    def hold(path: Path) -> None:
        # "a" fails only once "b" is being decoded, and "b" goes on until it is asked to
        # stop. Meanwhile the calling thread waits for a track that never comes.
        if path.stem == "a":
            wait_for(decoding_b)
        else:
            decoding_b.set()
            decoder.until_stopped(path)

    decoder.before = hold

    analysis = analyze(
        decoder.tracks,
        fake_method(),
        2,
        decode=decoder,
        at_the_end=lambda: joined.extend(thread.joined for thread in threads),
    )

    assert analysis.error() is error
    assert decoder.ended_by_stop == [Path("/music/b.flac")]
    assert joined == [True] * 2


def test_tracks_waiting_to_be_computed_are_dropped_when_a_decoding_thread_fails(
    analyze: Analyze,
    fake_method: FakeMethod,
    before_step: BeforeStep,
    threads: list[WatchedThread],
) -> None:
    error = MissingDependencyError("ffmpeg was not found")
    decoder = StandInDecoder({"a": samples(5), "b": samples(9), "c": error})
    computing = threading.Event()

    def hold_c(path: Path) -> None:
        # "c" fails only once the first batch is being computed, so that "a" is not among
        # the tracks that are waiting by then. "b" is, since the one worker decoded it first.
        if path.stem == "c":
            wait_for(computing)

    def wait_for_the_worker(items: mx.array) -> None:
        # The first batch is held until the one worker has ended, which the error of "c"
        # brings about.
        computing.set()
        threads[0].join(TIMEOUT)
        assert threads[0].joined

    decoder.before = hold_c
    before_step("compute", wait_for_the_worker)

    # A batch is one item, so the first batch is "a" alone.
    analysis = analyze(decoder.tracks, fake_method(batch_size=1), 1, decode=decoder)

    assert analysis.error() is error
    assert analysis.vectors == {"a": pytest.approx([10, 20, 30], abs=TOLERANCE)}


@STOPPERS
def test_error_on_the_calling_thread_is_the_one_raised_when_a_decoding_thread_failed_as_well(
    analyze: Analyze,
    fake_method: FakeMethod,
    before_step: BeforeStep,
    threads: list[WatchedThread],
    kind: type[BaseException],
) -> None:
    decoder = StandInDecoder({"a": samples(5), "b": MissingDependencyError("ffmpeg was not found")})
    error = kind("the batch could not be computed")
    computing = threading.Event()

    def hold_b(path: Path) -> None:
        # "b" fails only once the batch that holds "a" is being computed.
        if path.stem == "b":
            wait_for(computing)

    def fail_after_the_worker(items: mx.array) -> None:
        # The batch fails only once the one worker has ended, which the error of "b" brings
        # about. So both errors are there by the time the call ends.
        computing.set()
        threads[0].join(TIMEOUT)
        assert threads[0].joined
        raise error

    decoder.before = hold_b
    before_step("compute", fail_after_the_worker)

    analysis = analyze(decoder.tracks, fake_method(batch_size=1), 1, decode=decoder)

    assert analysis.error() is error


def test_without_a_decoder_tracks_are_decoded_by_ffmpeg_through_one_runner_for_every_thread(
    analyze: Analyze, fake_method: FakeMethod, runners: list[StandInRunner], tmp_path: Path
) -> None:
    tracks: list[tuple[object, Path]] = [(name, tmp_path / f"{name}.flac") for name in "abc"]
    for _, path in tracks:
        path.write_bytes(b"")

    analysis = analyze(tracks, fake_method(), 3)

    assert analysis.failures() == []
    assert len(runners) == 1
    decoded = sorted(command[command.index("-i") + 1] for command in runners[0].commands)
    assert decoded == sorted(str(path) for _, path in tracks)
    assert analysis.vectors == {name: pytest.approx([10, 20, 30], abs=TOLERANCE) for name in "abc"}


def test_without_a_decoder_a_missing_file_is_reported_and_nothing_is_run_for_it(
    analyze: Analyze, fake_method: FakeMethod, runners: list[StandInRunner], tmp_path: Path
) -> None:
    tracks: list[tuple[object, Path]] = [("a", tmp_path / "a.flac"), ("b", tmp_path / "b.flac")]
    tracks[0][1].write_bytes(b"")

    analysis = analyze(tracks, fake_method(), 2)

    failures = analysis.failures()
    assert [track for track, _ in failures] == ["b"]
    assert isinstance(failures[0][1], FileNotFoundError)
    assert len(runners[0].commands) == 1
    assert set(analysis.vectors) == {"a"}


def test_without_a_decoder_the_one_runner_is_told_to_stop_when_the_run_goes_wrong(
    analyze: Analyze, fake_method: FakeMethod, runners: list[StandInRunner], tmp_path: Path
) -> None:
    tracks: list[tuple[object, Path]] = [("a", tmp_path / "a.flac")]
    tracks[0][1].write_bytes(b"")
    error = RuntimeError("the vector could not be stored")

    def fail(track: object, vector: mx.array) -> None:
        raise error

    analysis = analyze(tracks, fake_method(), 1, on_vector=fail)

    assert analysis.error() is error
    assert [runner.stopped for runner in runners] == [True]


def test_default_decoder_passes_its_check_when_ffmpeg_is_installed(
    put_ffmpeg_at: PutFfmpegAt,
) -> None:
    put_ffmpeg_at("/opt/homebrew/bin/ffmpeg")

    check_default_decoder()


def test_default_decoder_fails_its_check_with_missing_dependency_error_when_ffmpeg_is_missing(
    put_ffmpeg_at: PutFfmpegAt,
) -> None:
    put_ffmpeg_at(None)

    with pytest.raises(MissingDependencyError, match="ffmpeg"):
        check_default_decoder()

"""Analysing many tracks: decoding on worker threads, computing on the thread that asked."""

from collections.abc import Callable, Sequence
from contextlib import suppress
from operator import attrgetter
from pathlib import Path
from threading import Lock, Thread
from typing import NamedTuple, Protocol

import mlx.core as mx

from mlx_music_similarity.audio._ffmpeg import FfmpegRunner, RunStoppedError, find_ffmpeg
from mlx_music_similarity.audio._ffmpeg import decode as decode_with_ffmpeg
from mlx_music_similarity.audio._spec import AudioSpec
from mlx_music_similarity.errors import AnalysisError, AudioDecodeError
from mlx_music_similarity.methods._base import Method

from ._batching import Batcher
from ._queue import ItemQueue, QueueAbortedError
from ._timing import RunTimings, Stage


class Decoder(Protocol):
    """What decodes the tracks of a run, and can be told to stop.

    `analyze_tracks` reaches ffmpeg only through its decoder, so a test can hand it one that
    starts nothing. One decoder is called from several threads at once.
    """

    def __call__(self, path: Path, spec: AudioSpec) -> mx.array:
        """Decode the file at `path` and return its samples in the form `spec` asks for.

        Raises:
            RunStoppedError: If the decoder was told to stop before the decoding was over.
        """
        ...

    def stop(self) -> None:
        """End every decode that is running as soon as can be, and let no other start.

        This may be called from any thread, and more than once.
        """
        ...


class _FfmpegDecoder:
    """The decoder that runs ffmpeg, through one runner that serves every thread."""

    def __init__(self) -> None:
        """Make a decoder with a runner of its own, which has not been told to stop."""
        self._run = FfmpegRunner()

    def __call__(self, path: Path, spec: AudioSpec) -> mx.array:
        """Decode the file at `path` with ffmpeg, as `decode` in the audio part describes."""
        return decode_with_ffmpeg(path, spec, run=self._run)

    def stop(self) -> None:
        """End every ffmpeg process the decoder has running, and let no other start."""
        self._run.stop()


def check_default_decoder() -> None:
    """Check that the decoder a run uses when it is given none can work on this machine.

    Whoever is about to start such a run can ask this first, and so learn of a missing
    program before any track is taken up.

    Raises:
        MissingDependencyError: If ffmpeg, which that decoder runs, is not installed.
    """
    find_ffmpeg()


# The errors that say something about one track when they are raised while it is decoded or
# prepared. Such a track is reported with its error, and the others go on. Any other error is
# about the run as a whole.
_TRACK_ERRORS = (
    FileNotFoundError,
    IsADirectoryError,
    PermissionError,
    AudioDecodeError,
    AnalysisError,
)


class _Placed[T](NamedTuple):
    """A track as it goes from thread to thread.

    The place puts a failure in order, and the file is named in one.
    """

    # Its place among the tracks given.
    place: int
    # What identifies it.
    track: T
    # Where its file is.
    path: Path


# How many full batches of items the queue takes before the decoding threads have to wait
# for the computing to catch up. This is a provisional number: the right one has to be found
# by measuring, which needs a real model to measure with.
_QUEUED_BATCHES = 4


class _Failure[T](NamedTuple):
    """A track that failed for a reason of its own."""

    # Its place among the tracks given, which puts the failures in order.
    place: int
    # What identifies it.
    track: T
    # What was wrong with it.
    error: Exception


class _Decoders[T]:
    """The threads that decode and prepare the tracks, and put each of them on the queue.

    Each thread takes the next track that no thread has taken yet, in the order the tracks
    were given, and ends when none is left. A track goes on the queue as its place among the
    tracks given, what identifies it and where its file is, together with its items, which
    hold their values by then. A track that fails for a reason of its own is noted with its
    error and does not reach the queue. The thread that ends last closes the queue.

    The tracks that fail are kept here, whichever thread finds that one did: a track that got
    through its decoding can still fail on the calling thread, which notes it with `fail`.

    A thread that meets any other error notes it and stops the run, as `stop` describes.
    """

    def __init__(
        self,
        tracks: Sequence[tuple[T, Path]],
        method: Method,
        decode: Decoder,
        queue: ItemQueue[tuple[_Placed[T], mx.array]],
        timings: RunTimings,
    ) -> None:
        """Get ready to decode `tracks` for `method` and put them on `queue`. Start nothing.

        The time of each step, and each track that fails, is recorded in `timings`.
        """
        self._method = method
        self._decode = decode
        self._queue = queue
        self._timings = timings
        self._threads: list[Thread] = []
        # The lock guards the five fields below.
        self._lock = Lock()
        # The tracks no thread has taken yet, each with its place among the tracks given.
        self._remaining = (
            _Placed(place, track, path) for place, (track, path) in enumerate(tracks)
        )
        # Whether the run was stopped, after which no thread takes a track.
        self._stopped = False
        # How many of the threads have not ended yet.
        self._running = 0
        self._failures: list[_Failure[T]] = []
        # The errors that ended a thread, which are not about any one track.
        self._unexpected: list[BaseException] = []

    def start(self, count: int) -> None:
        """Start `count` threads, which has to be at least 1."""
        self._running = count
        for _ in range(count):
            thread = Thread(target=self._work)
            thread.start()
            self._threads.append(thread)

    def join(self) -> None:
        """Wait until every thread that was started has ended."""
        for thread in self._threads:
            thread.join()

    def stop(self) -> None:
        """End the run before every track is done, as soon as can be.

        From here on no thread takes a track, the queue is aborted, and the decoder is told to
        stop. So each thread ends without finishing the track it has in hand, unless that
        track is past its decoding and its preparation takes a while. This may be called from
        any thread, and calling it again changes nothing.
        """
        with self._lock:
            self._stopped = True
        self._queue.abort()
        self._decode.stop()

    def fail(self, place: int, track: T, error: Exception) -> None:
        """Note that a track failed for a reason of its own, and count it in the timings.

        This may be called from any thread.

        Args:
            place: The place of the track among the tracks given.
            track: What identifies the track.
            error: What was wrong with it.
        """
        with self._lock:
            self._failures.append(_Failure(place, track, error))
        self._timings.count_failed()

    def raise_unexpected(self) -> None:
        """Raise the error that ended a thread, if an error that was not about a track ended one.

        This is for when every thread has ended.
        """
        if self._unexpected:
            raise self._unexpected[0]

    def failures(self) -> list[tuple[T, Exception]]:
        """Give the tracks that failed, each with its error, in the order they were given in.

        This is for when every thread has ended and the calling thread notes no more.
        """
        # Each failure is noted with the place of its track among the tracks given.
        in_order = sorted(self._failures, key=attrgetter("place"))
        return [(failure.track, failure.error) for failure in in_order]

    def _work(self) -> None:
        """Decode and prepare one track after another until none is left. A thread runs this."""
        try:
            while (placed := self._next()) is not None:
                try:
                    items = self._prepared(placed.path)
                except _TRACK_ERRORS as error:
                    self.fail(placed.place, placed.track, error)
                except BaseException as error:
                    # Such an error need not say which file it came up on, and nothing else
                    # does. The note is shown with it, and leaves its type and words alone.
                    # An error that takes no note goes on without one: a failure to add the
                    # note must not be raised in its place. An error object that is raised
                    # more than once gets a note each time, which is left as it is.
                    with suppress(Exception):
                        error.add_note(
                            f"raised on a decoding thread, which had {placed.path} in hand"
                        )
                    raise
                else:
                    with self._timings.timed(Stage.WAITING_TO_PUT):
                        self._queue.put((placed, items), count=items.shape[0])
        except (QueueAbortedError, RunStoppedError):
            # The run was stopped, and whichever thread stopped it has the reason for it.
            pass
        except BaseException as error:
            # This takes what is not an Exception as well, such as what a call to exit raises.
            # Left to end the thread, it would lose the track in hand without a word.
            with self._lock:
                self._unexpected.append(error)
            # The error is noted first, so that it is there for whoever the stop wakes.
            self.stop()
        finally:
            with self._lock:
                self._running -= 1
                last = self._running == 0
            if last:
                self._queue.close()

    def _next(self) -> _Placed[T] | None:
        """Take the next track that no thread has taken, with its place.

        None is returned at the end, and from the moment the run is stopped.
        """
        with self._lock:
            return None if self._stopped else next(self._remaining, None)

    def _prepared(self, path: Path) -> mx.array:
        """Decode the file at `path` and return the items of the track, holding their values.

        Raises:
            AnalysisError: If the prepare step of the method turns the track away, or if
                the track is too short to give a single item.
        """
        with self._timings.timed(Stage.DECODING):
            samples = self._decode(path, self._method.audio)
        with self._timings.timed(Stage.PREPARING):
            # No device is chosen for this. MLX keeps one default device for the whole
            # process, so a block that switched it here would switch it for every other
            # thread too. A method that wants its preparation on a certain device says so in
            # its own steps.
            items = self._method.prepare(samples)
            if items.shape[0] == 0:
                raise AnalysisError(f"{path} is too short to analyse")
            # The items have to hold their values before they leave this thread: MLX cannot
            # work out on one thread what was set up on another. For most methods this is
            # the one evaluation of the track on this thread. A method whose prepare step had
            # to look at values has made that one evaluation itself, and its items hold
            # their values already, so that asking again here costs nothing.
            mx.eval(items)
        return items


def analyze_tracks[T](
    tracks: Sequence[tuple[T, Path]],
    method: Method,
    workers: int,
    on_vector: Callable[[T, mx.array], None],
    *,
    decode: Decoder | None = None,
    queue_bound: int | None = None,
    timings: RunTimings | None = None,
    files: Path | None = None,
) -> list[tuple[T, Exception]]:
    """Work out the vector of each track, decoding on threads of its own and computing here.

    The tracks are decoded and prepared on `workers` threads, or on as many as there are
    tracks if that is fewer. Their items are computed on the calling thread, in batches of the
    size the method declares that are filled without regard to where one track ends and the
    next begins.

    A track whose vector holds a value that is not finite, or nothing but zeros, fails with
    an `AnalysisError` like a track that is too short: its vector is not handed over, and the
    other tracks go on.

    An error that is not about one track stops the run, whichever thread it comes up on: no
    further track is taken up, the decodes that are running are told to stop, and what waits
    to be computed is dropped. The tracks handed to `on_vector` before that stay handed over,
    with vectors as good as those of a run that went to its end. Every thread has ended when
    this returns or raises.

    Where the time of the run went is written to the debug log when the run ends, however it
    ends, unless there were no tracks.

    Args:
        tracks: The tracks, each as what identifies it, which may be anything, and where its
            file is. They are taken up in this order, and finish in any order.
        method: The method that gives the vectors.
        workers: How many threads decode at once, which has to be at least 1.
        on_vector: Called with what identifies a track and its vector, which holds its
            values, as soon as the track is complete. It is called on the calling thread,
            once for each track that did not fail.
        decode: What decodes the tracks. Left out, they are decoded by ffmpeg.
        queue_bound: How many items may be waiting to be computed before the decoding
            threads have to wait, which has to be at least 1. Left out, it is a few batches.
        timings: What the time of each stage is recorded in, and what writes the summary of
            the run to the debug log. It serves this run and no other. Left out, the run
            makes its own, which reads the real clock.
        files: The folder that holds the files of the method, as the caller checked it,
            which the compute step of the method is given with every batch. Left out, the
            compute step is given None and finds the folder itself.

    Returns:
        The tracks that failed for a reason of their own, in the order they were given in,
        each as what identifies it and the error. The error is a `FileNotFoundError`, an
        `IsADirectoryError`, a `PermissionError`, an `AudioDecodeError` or an `AnalysisError`.

    Raises:
        BaseException: Whatever else is raised by decoding a track, by a step of the method
            or by `on_vector`, and a `KeyboardInterrupt` that reaches the calling thread. If
            the calling thread and a decoding thread each raise, it is the error of the
            calling thread. An error raised while a track was decoded or prepared carries a
            note that names the file of that track, unless it is one that takes no note.
    """
    count = min(workers, len(tracks))
    if count < 1:
        return []
    if queue_bound is None:
        queue_bound = _QUEUED_BATCHES * method.batch_size
    if timings is None:
        timings = RunTimings()
    queue = ItemQueue[tuple[_Placed[T], mx.array]](queue_bound)
    decoders = _Decoders(
        tracks, method, _FfmpegDecoder() if decode is None else decode, queue, timings
    )
    batcher = Batcher[_Placed[T]](method, method.batch_size, files)
    timings.start(count)
    try:
        decoders.start(count)
        _compute(queue, batcher, on_vector, decoders.fail, timings)
    except BaseException as error:
        # This is where a run that went wrong on this thread is ended. Nothing takes a track
        # off the queue from here on, so a thread that waits for room on it would wait for
        # ever, and one that is decoding would hold the error up until it was done.
        decoders.stop()
        # The queue is aborted under this thread only by a decoding thread that an error
        # ended. That thread noted its error, which is raised below in place of this one.
        if not isinstance(error, QueueAbortedError):
            raise
    finally:
        decoders.join()
        # The summary is written here so that a run that is ending with an error has one too.
        timings.end()
    decoders.raise_unexpected()
    return decoders.failures()


def _compute[T](
    queue: ItemQueue[tuple[_Placed[T], mx.array]],
    batcher: Batcher[_Placed[T]],
    on_vector: Callable[[T, mx.array], None],
    on_failure: Callable[[int, T, Exception], None],
    timings: RunTimings,
) -> None:
    """Compute batch after batch from what comes off `queue`, until it is closed and empty.

    Each vector that can be used is handed to `on_vector` after the batch that completed its
    track, and the track counts as completed in `timings` once that call has returned. A
    track whose vector cannot be used is handed to `on_failure` instead, with its place and
    an `AnalysisError` that names its file and says what is wrong with the vector.
    """
    drained = False
    while not drained:
        while batcher.needs_items and not drained:
            with timings.timed(Stage.WAITING_TO_TAKE):
                taken = queue.take()
            if taken is None:
                drained = True
            else:
                batcher.add(*taken)
        # Once the queue is drained, fewer items are left than fill a batch, so this batch
        # takes them all and is the last.
        with timings.timed(Stage.COMPUTING):
            completed = batcher.run_batch()
        for finished in completed:
            placed = finished.track
            if finished.flaw is None:
                on_vector(placed.track, finished.vector)
                timings.count_completed()
            else:
                reason = AnalysisError(f"the vector of {placed.path} {finished.flaw.value}")
                on_failure(placed.place, placed.track, reason)

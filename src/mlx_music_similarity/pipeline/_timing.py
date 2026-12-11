"""Where the time of a run goes: a total for each stage, and a summary for the debug log."""

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from enum import Enum
from threading import Lock

# What tells the time, in seconds from a moment of its own choosing. Only the difference
# between two readings is ever used.
type Clock = Callable[[], float]

# The summary of every run goes to this logger, at debug level. It is named for this part of
# the package and not for this file, so that turning it on means naming nothing internal. It
# is also turned on by turning on the logger of the package as a whole.
_logger = logging.getLogger("mlx_music_similarity.pipeline")


class Stage(Enum):
    """A step of a run whose time is recorded. The value is what the summary calls the step.

    The first three are steps of the decoding threads. Several of those work at once, and the
    total of such a stage adds up the time of all of them, so it can be several times what
    the run took. The last two are steps of the calling thread, which is one thread.
    """

    # Getting the samples of a track out of its file.
    DECODING = "decoding"
    # Turning the samples of a track into its items, and having MLX work those out.
    PREPARING = "preparing"
    # Putting a track on the queue, which takes for as long as the queue is full. A large
    # total says that the computing holds the run up.
    WAITING_TO_PUT = "waiting for room on the queue"
    # Taking a track off the queue, which takes for as long as there is none. A large total
    # says that the decoding holds the run up.
    WAITING_TO_TAKE = "waiting for tracks"
    # Running a batch: the network, the combining for the tracks the batch completes, and the
    # evaluation of both. MLX does the work of both in that one evaluation, so there is no
    # telling how much of the time went to which.
    COMPUTING = "computing batches (network and combining)"


class RunTimings:
    """The time each stage of one run took, and how many tracks it completed and failed.

    Any thread may record here while others do. One lock guards every number, and is held
    only for the moment a number changes. That was chosen over a record for each thread,
    put together at the end: it is less to get wrong, the totals can be read at any moment,
    and the lock is taken a few times for a track and for a batch, never for an item, which
    is nothing beside decoding a track.

    One of these serves one run.
    """

    def __init__(self, clock: Clock = time.perf_counter) -> None:
        """Make timings with nothing recorded.

        Args:
            clock: What tells the time. Left out, it is the clock of the standard library
                that never goes back and has the finest steps.
        """
        self._clock = clock
        # The lock guards every field below.
        self._lock = Lock()
        self._seconds = dict.fromkeys(Stage, 0.0)
        self._completed = 0
        self._failed = 0
        # How many decoding threads the run has.
        self._threads = 0
        # What the clock read when the run started.
        self._started = 0.0
        # How long the whole run took, which is known once it has ended.
        self._wall = 0.0

    def start(self, threads: int) -> None:
        """Note that the run starts now, with `threads` decoding threads."""
        now = self._clock()
        with self._lock:
            self._threads = threads
            self._started = now

    @contextmanager
    def timed(self, stage: Stage) -> Iterator[None]:
        """Add the time that the block under this takes to the total of `stage`.

        The time is added however the block ends, so a step that raises counts as well. The
        clock is read twice and the lock taken once.
        """
        started = self._clock()
        try:
            yield
        finally:
            taken = self._clock() - started
            with self._lock:
                self._seconds[stage] += taken

    def count_completed(self) -> None:
        """Count one more track as completed."""
        with self._lock:
            self._completed += 1

    def count_failed(self) -> None:
        """Count one more track as failed for a reason of its own."""
        with self._lock:
            self._failed += 1

    def end(self) -> None:
        """Note that the run ends now, and write its summary to the debug log.

        The summary is put together only if the debug log is turned on. No Exception leaves
        this, whatever goes wrong with the summary or with the log: a run that is ending
        because of an error has to raise that error, and a run that went well is not made to
        fail by what only describes it.
        """
        with suppress(Exception):
            now = self._clock()
            with self._lock:
                self._wall = now - self._started
            if _logger.isEnabledFor(logging.DEBUG):
                _logger.debug("%s", self.summary())

    def seconds(self, stage: Stage) -> float:
        """Return the total time of `stage` so far, in seconds, added up over every thread."""
        with self._lock:
            return self._seconds[stage]

    @property
    def wall_seconds(self) -> float:
        """How long the run took from its start to its end, in seconds. 0 until it has ended."""
        with self._lock:
            return self._wall

    @property
    def completed(self) -> int:
        """How many tracks were counted as completed."""
        with self._lock:
            return self._completed

    @property
    def failed(self) -> int:
        """How many tracks were counted as failed."""
        with self._lock:
            return self._failed

    @property
    def tracks_per_second(self) -> float:
        """The completed tracks over the time the run took, or 0 if it took no time at all.

        Tracks that failed are left out. A run takes no time only by a clock that stands
        still, and 0 is then given so that the summary has a number to show.
        """
        with self._lock:
            return self._completed / self._wall if self._wall > 0 else 0.0

    def summary(self) -> str:
        """Describe the run in three lines, for a person to read.

        The first line gives the time the run took, the tracks completed and failed, and the
        tracks completed per second. The second gives the totals of the decoding threads,
        and says that they add up the time of that many threads. The third gives the totals
        of the calling thread. Times are in seconds.
        """

        def listed(*stages: Stage) -> str:
            return ", ".join(f"{stage.value} {self.seconds(stage):.3f} s" for stage in stages)

        with self._lock:
            threads = self._threads
        return (
            f"analysis of tracks ended after {self.wall_seconds:.3f} s: "
            f"{self.completed} completed, {self.failed} failed, "
            f"{self.tracks_per_second:.2f} completed per second\n"
            f"  decoding threads ({threads}, times added together): "
            f"{listed(Stage.DECODING, Stage.PREPARING, Stage.WAITING_TO_PUT)}\n"
            f"  calling thread: {listed(Stage.WAITING_TO_TAKE, Stage.COMPUTING)}"
        )

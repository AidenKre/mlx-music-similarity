"""The queue that carries tracks from the threads that decode them to the thread that computes."""

from collections import deque
from threading import Condition


class QueueAbortedError(Exception):
    """A track was not put on the queue, or none was taken, because the queue was aborted.

    It is raised for a call that was waiting when the abort came, and for a call made after
    that. It says nothing about any track.
    """


class ItemQueue[T]:
    """A queue of tracks that is bounded by the number of items its tracks hold between them.

    The queue does not look at a track: whoever puts one says how many items it holds. The
    bound decides when a track is let in and never splits one. A track is let in whenever
    there are fewer items on the queue than the bound, however many items it holds itself, so
    the queue can hold up to one track's items more than the bound.

    Tracks are taken in the order they were put. The queue may be used from several threads
    at once.
    """

    def __init__(self, bound: int) -> None:
        """Make an empty queue.

        Args:
            bound: The number of items from which the queue lets no further track in. It has
                to be at least 1, since nothing could be put on the queue otherwise.
        """
        self._bound = bound
        # The condition guards the four fields below. Every change to them wakes every thread
        # that is waiting, and each of those then looks again at whether it may go on.
        self._changed = Condition()
        self._tracks: deque[tuple[T, int]] = deque()
        # The items held by the tracks above. It is not kept up once the queue is aborted.
        self._count = 0
        self._closed = False
        self._aborted = False

    def put(self, track: T, count: int) -> None:
        """Put a track on the queue, waiting first for as long as the queue is full.

        Args:
            track: The track, which may be anything but None.
            count: The number of items the track holds.

        Raises:
            ValueError: If `count` is less than 1.
            QueueAbortedError: If the queue was aborted, before the call or while it waited.
            RuntimeError: If the queue was closed, before the call or while it waited.
        """
        if count < 1:
            raise ValueError(f"a track on the queue holds at least one item, not {count}")
        with self._changed:
            while self._count >= self._bound and not self._closed and not self._aborted:
                self._changed.wait()
            if self._aborted:
                raise QueueAbortedError("the queue was aborted")
            if self._closed:
                raise RuntimeError("a track was put on a queue that was closed")
            self._tracks.append((track, count))
            self._count += count
            self._changed.notify_all()

    def take(self) -> T | None:
        """Take the oldest track off the queue, waiting first for as long as there is none.

        All the items of the track stop counting towards the bound at once.

        Returns:
            The track, or None if the queue was closed and every track put on it has been
            taken. From then on every call returns None.

        Raises:
            QueueAbortedError: If the queue was aborted, before the call or while it waited.
        """
        with self._changed:
            while not self._tracks and not self._closed and not self._aborted:
                self._changed.wait()
            if self._aborted:
                raise QueueAbortedError("the queue was aborted")
            if not self._tracks:
                return None
            track, count = self._tracks.popleft()
            self._count -= count
            self._changed.notify_all()
            return track

    def close(self) -> None:
        """Say that no further track will be put on the queue.

        The tracks on the queue stay there to be taken. This may be called from any thread,
        and calling it again changes nothing.
        """
        with self._changed:
            self._closed = True
            self._changed.notify_all()

    def abort(self) -> None:
        """Throw away what is on the queue, and let nothing be put on it or taken off it again.

        This may be called from any thread, on a queue that was closed as well. Each call
        that was waiting to put or to take, and each one made later, raises
        `QueueAbortedError`. Calling this again changes nothing.
        """
        with self._changed:
            self._aborted = True
            # The tracks are let go of here, since the queue itself can outlive the run for as
            # long as the error that ended it is kept.
            self._tracks.clear()
            self._changed.notify_all()

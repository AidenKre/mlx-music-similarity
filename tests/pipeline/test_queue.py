"""The bounded queue that carries tracks from the decoding threads to the computing thread.

Seen from outside, a thread that is waiting looks the same as one that has not got that far
yet. So the condition the queue waits on is replaced by one that tells the test each time a
thread starts to wait on it, and a test that needs a thread to be waiting first waits to be
told so. The threads are kept in step with that and with waits for a call to end, never with
sleeps. Every wait has a time limit, the ones inside the queue as well, so that a broken test
fails and does not hang.
"""

import gc
import threading
import weakref
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from functools import partial

import pytest

from mlx_music_similarity.pipeline._queue import ItemQueue, QueueAbortedError

# The type of the helper that the conftest file hands out. The future it returns, asked for
# its result, raises what the call raised, so asking is also the check that it raised nothing.
type StartCall = Callable[[Callable[[], object]], Future[object]]

# How long a wait on another thread may take, in seconds. Nothing here takes more than a
# moment, so this only decides how soon a broken test fails.
TIMEOUT = 10.0


class WatchedCondition(threading.Condition):
    """A condition that tells the test each time a thread starts to wait on it.

    Attributes:
        waits: Goes up by one each time a thread starts to wait, so a test can wait until
            that many waits have started.
    """

    def __init__(self) -> None:
        super().__init__()
        self.waits = threading.Semaphore(0)

    def wait(self, timeout: float | None = None) -> bool:
        """Wait to be woken as the queue asked, but never for longer than the time limit."""
        # The thread holds the lock of the condition here, and lets go of it only once it
        # counts as waiting. So whoever is told of this wait and then changes the queue, which
        # takes the same lock, finds the thread waiting and wakes it.
        self.waits.release()
        if not super().wait(TIMEOUT):
            raise AssertionError("a thread waited on the queue and was never woken")
        return True


class Track:
    """A stand-in for a track, for the test that has to see whether one is still kept.

    The other tests use strings, which cannot be watched in that way.
    """


# The type of the helper below.
type MakeQueue = Callable[[int], ItemQueue[str]]


@pytest.fixture(autouse=True)
def condition(monkeypatch: pytest.MonkeyPatch) -> WatchedCondition:
    """Put a watched condition where the queue makes its own, and give it to the test.

    Every test gets this, asked for or not, so that no wait inside a queue is without a time
    limit. Every queue made in one test waits on the same condition.
    """
    watched = WatchedCondition()
    monkeypatch.setattr("mlx_music_similarity.pipeline._queue.Condition", lambda: watched)
    return watched


@pytest.fixture
def make_queue(start_call: StartCall) -> Iterator[MakeQueue]:
    """Give a function that makes a queue with the bound it is given.

    A track on such a queue is a string, which is all the queue needs it to be.

    Every queue made this way is aborted when the test ends, however it ends, which wakes
    whatever is still waiting on it. `start_call` is asked for only so that this happens
    before the threads are joined.
    """
    made: list[ItemQueue[str]] = []

    def make(bound: int) -> ItemQueue[str]:
        queue = ItemQueue[str](bound)
        made.append(queue)
        return queue

    yield make
    for queue in made:
        queue.abort()


def test_track_is_admitted_whole_when_the_count_is_under_the_bound_even_if_that_takes_it_over(
    make_queue: MakeQueue, condition: WatchedCondition
) -> None:
    queue = make_queue(4)
    queue.put("a", 3)

    queue.put("b", 5)

    assert not condition.waits.acquire(blocking=False)
    assert [queue.take(), queue.take()] == ["a", "b"]


def test_track_larger_than_the_bound_is_admitted_when_the_queue_is_under_the_bound(
    make_queue: MakeQueue, condition: WatchedCondition
) -> None:
    queue = make_queue(4)

    queue.put("a", 9)

    assert not condition.waits.acquire(blocking=False)
    assert queue.take() == "a"


def test_tracks_are_taken_in_the_order_they_were_put(make_queue: MakeQueue) -> None:
    queue = make_queue(10)
    for track in ["c", "a", "b"]:
        queue.put(track, 1)

    taken = [queue.take() for _ in range(3)]

    assert taken == ["c", "a", "b"]


@pytest.mark.parametrize(
    "counts",
    [[4], [3, 5], [2, 2]],
    ids=["one track at the bound", "over the bound", "two tracks adding up to the bound"],
)
def test_producer_waits_while_the_count_is_at_or_over_the_bound(
    make_queue: MakeQueue, start_call: StartCall, condition: WatchedCondition, counts: list[int]
) -> None:
    queue = make_queue(4)
    for count in counts:
        queue.put("a", count)

    start_call(lambda: queue.put("b", 1))

    assert condition.waits.acquire(timeout=TIMEOUT)


def test_waiting_producer_proceeds_once_the_consumer_takes_items(
    make_queue: MakeQueue, start_call: StartCall, condition: WatchedCondition
) -> None:
    queue = make_queue(4)
    queue.put("a", 4)
    put = start_call(lambda: queue.put("b", 1))
    assert condition.waits.acquire(timeout=TIMEOUT)

    taken = queue.take()

    put.result(timeout=TIMEOUT)
    assert taken == "a"
    assert queue.take() == "b"


def test_producer_goes_on_waiting_when_a_take_leaves_the_count_at_or_over_the_bound(
    make_queue: MakeQueue, start_call: StartCall, condition: WatchedCondition
) -> None:
    queue = make_queue(4)
    queue.put("a", 3)
    queue.put("b", 5)
    put = start_call(lambda: queue.put("c", 1))
    assert condition.waits.acquire(timeout=TIMEOUT)

    # This leaves the five items of the second track, which is still over the bound.
    queue.take()
    # Wake whatever is waiting, as any change to the queue may. A producer that is woken has
    # to look at the count again, and with the count as it is, to start waiting again.
    with condition:
        condition.notify_all()

    assert condition.waits.acquire(timeout=TIMEOUT)
    queue.take()
    put.result(timeout=TIMEOUT)
    assert queue.take() == "c"


def test_one_take_lets_in_every_waiting_producer_that_there_is_room_for(
    make_queue: MakeQueue, start_call: StartCall, condition: WatchedCondition
) -> None:
    queue = make_queue(4)
    queue.put("a", 4)
    puts = [start_call(partial(queue.put, track, 1)) for track in ["b", "c", "d"]]
    for _ in puts:
        assert condition.waits.acquire(timeout=TIMEOUT)

    queue.take()

    for put in puts:
        put.result(timeout=TIMEOUT)
    assert sorted([queue.take(), queue.take(), queue.take()], key=str) == ["b", "c", "d"]


def test_put_with_a_count_under_one_raises_value_error_and_puts_nothing(
    make_queue: MakeQueue,
) -> None:
    queue = make_queue(4)

    for count in [0, -1]:
        with pytest.raises(ValueError, match="at least one item"):
            queue.put("a", count)

    queue.close()
    assert queue.take() is None


def test_close_wakes_a_waiting_consumer_with_the_end_signal(
    make_queue: MakeQueue, start_call: StartCall, condition: WatchedCondition
) -> None:
    queue = make_queue(4)
    take = start_call(queue.take)
    assert condition.waits.acquire(timeout=TIMEOUT)

    queue.close()

    assert take.result(timeout=TIMEOUT) is None


def test_tracks_put_before_a_close_are_taken_before_the_end_signal(
    make_queue: MakeQueue,
) -> None:
    queue = make_queue(4)
    queue.put("a", 3)
    queue.put("b", 5)

    queue.close()

    assert [queue.take(), queue.take(), queue.take()] == ["a", "b", None]


def test_take_after_the_end_signal_gives_the_end_signal_again(make_queue: MakeQueue) -> None:
    queue = make_queue(4)
    queue.close()
    queue.take()

    assert queue.take() is None


def test_put_after_a_close_raises_runtime_error(make_queue: MakeQueue) -> None:
    queue = make_queue(4)
    queue.close()

    with pytest.raises(RuntimeError, match="closed"):
        queue.put("a", 1)

    assert queue.take() is None


def test_close_wakes_a_waiting_producer_with_runtime_error(
    make_queue: MakeQueue, start_call: StartCall, condition: WatchedCondition
) -> None:
    queue = make_queue(4)
    queue.put("a", 4)
    put = start_call(lambda: queue.put("b", 1))
    assert condition.waits.acquire(timeout=TIMEOUT)

    queue.close()

    assert isinstance(put.exception(timeout=TIMEOUT), RuntimeError)
    assert [queue.take(), queue.take()] == ["a", None]


def test_abort_wakes_every_waiting_producer_with_queue_aborted_error(
    make_queue: MakeQueue, start_call: StartCall, condition: WatchedCondition
) -> None:
    queue = make_queue(4)
    queue.put("a", 4)
    puts = [start_call(partial(queue.put, track, 1)) for track in ["b", "c", "d"]]
    for _ in puts:
        assert condition.waits.acquire(timeout=TIMEOUT)

    queue.abort()

    errors = [put.exception(timeout=TIMEOUT) for put in puts]
    assert all(isinstance(error, QueueAbortedError) for error in errors)


def test_abort_wakes_a_waiting_consumer_with_queue_aborted_error(
    make_queue: MakeQueue, start_call: StartCall, condition: WatchedCondition
) -> None:
    queue = make_queue(4)
    take = start_call(queue.take)
    assert condition.waits.acquire(timeout=TIMEOUT)

    queue.abort()

    assert isinstance(take.exception(timeout=TIMEOUT), QueueAbortedError)


def test_put_after_an_abort_raises_queue_aborted_error(make_queue: MakeQueue) -> None:
    queue = make_queue(4)
    queue.abort()

    with pytest.raises(QueueAbortedError):
        queue.put("a", 1)


def test_take_after_an_abort_raises_queue_aborted_error_and_gives_no_track_that_was_put(
    make_queue: MakeQueue,
) -> None:
    queue = make_queue(4)
    queue.put("a", 1)
    queue.abort()

    with pytest.raises(QueueAbortedError):
        queue.take()


def test_abort_lets_go_of_the_tracks_that_were_on_the_queue() -> None:
    queue = ItemQueue[Track](4)
    track = Track()
    kept = weakref.ref(track)
    queue.put(track, 1)
    del track

    queue.abort()

    gc.collect()
    assert kept() is None


def test_abort_after_a_close_throws_away_the_tracks_not_yet_taken(make_queue: MakeQueue) -> None:
    queue = make_queue(4)
    queue.put("a", 1)
    queue.close()

    queue.abort()

    with pytest.raises(QueueAbortedError):
        queue.take()


def test_close_after_an_abort_leaves_the_queue_aborted(make_queue: MakeQueue) -> None:
    queue = make_queue(4)
    queue.abort()

    queue.close()

    with pytest.raises(QueueAbortedError):
        queue.take()

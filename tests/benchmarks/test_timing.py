"""How a sample of one pass is taken.

No clock is read and nothing is run. The three readers a sample is taken with are stand-ins
that give the readings a test hands them, one before the pass and one after it, and that
keep the order they were read in. What embeds a batch or analyses a track is a stand-in as
well: it keeps what it was given.
"""

import resource
from collections.abc import Callable

import pytest

from benchmarks._timing import (
    busy_seconds,
    machine_cpu_seconds,
    measure,
    measure_tracks,
    own_cpu_seconds,
    summed_over_cores,
    take_sample,
)

# Comparisons of floats that should agree but for rounding.
TOLERANCE = 1e-9

# The two readings of a reader that a test says nothing of: one before the pass, one after.
STILL = (0.0, 0.0)


class Readers:
    """Stands in for the three readers, and keeps what happened in the order it happened.

    Each reader gives its first reading the first time it is read and its second the second
    time, and adds its name to `events`. A pass or a stand-in system adds to `events` too.
    """

    def __init__(
        self,
        *,
        wall: tuple[float, float] = STILL,
        own_cpu: tuple[float, float] = STILL,
        machine_cpu: tuple[float, float] = STILL,
    ) -> None:
        self.events: list[str] = []
        self._readings = {"wall": wall, "own_cpu": own_cpu, "machine_cpu": machine_cpu}

    def given(self) -> dict[str, Callable[[], float]]:
        """Give the readers by the names of the arguments they are passed as."""
        return {name: self._reader(name) for name in self._readings}

    def _reader(self, name: str) -> Callable[[], float]:
        readings = iter(self._readings[name])

        def read() -> float:
            self.events.append(name)
            return next(readings)

        return read


def nothing() -> None:
    """Stand in for a pass that nothing is asked of."""


# --- A sample of one pass ---


def test_a_sample_has_the_wall_seconds_between_the_two_readings_of_the_clock() -> None:
    readers = Readers(wall=(10.0, 10.5))

    sample = take_sample(nothing, **readers.given())

    assert sample.wall_seconds == pytest.approx(0.5, abs=TOLERANCE)


def test_a_sample_has_the_cpu_seconds_the_benchmark_used_during_the_pass() -> None:
    readers = Readers(own_cpu=(3.0, 3.25))

    sample = take_sample(nothing, **readers.given())

    assert sample.cpu_seconds == pytest.approx(0.25, abs=TOLERANCE)


def test_the_rest_of_the_machine_is_its_busy_time_less_the_benchmarks_own() -> None:
    readers = Readers(own_cpu=(3.0, 3.25), machine_cpu=(100.0, 101.0))

    sample = take_sample(nothing, **readers.given())

    assert sample.rest_cpu_seconds == pytest.approx(0.75, abs=TOLERANCE)


def test_the_rest_of_the_machine_is_never_less_than_nothing() -> None:
    # The machine counts in hundredths of a second, so it can show less than the benchmark
    # itself used.
    readers = Readers(own_cpu=(3.0, 3.25), machine_cpu=(100.0, 100.2))

    sample = take_sample(nothing, **readers.given())

    assert sample.rest_cpu_seconds == 0.0


def test_every_reader_is_read_once_before_the_pass_and_once_after_it() -> None:
    readers = Readers()

    take_sample(lambda: readers.events.append("pass"), **readers.given())

    at = readers.events.index("pass")
    assert sorted(readers.events[:at]) == ["machine_cpu", "own_cpu", "wall"]
    assert sorted(readers.events[at + 1 :]) == ["machine_cpu", "own_cpu", "wall"]


def test_the_wall_clock_is_the_reader_nearest_to_the_pass_on_both_sides() -> None:
    readers = Readers()

    take_sample(lambda: readers.events.append("pass"), **readers.given())

    at = readers.events.index("pass")
    assert readers.events[at - 1 : at + 2] == ["wall", "pass", "wall"]


# --- A pass of one system ---


def embedder(readers: Readers) -> Callable[[str], None]:
    """Give a stand-in for a system, which adds every batch it is given to the events."""

    def embed(batch: str) -> None:
        readers.events.append(batch)

    return embed


def test_a_system_is_given_the_first_batch_before_any_reader_is_read() -> None:
    readers = Readers()

    measure(embedder(readers), ["a", "b", "c"], **readers.given())

    assert readers.events[0] == "a"
    assert set(readers.events[1:4]) == {"wall", "own_cpu", "machine_cpu"}


def test_a_system_is_given_every_batch_in_order_between_the_readings() -> None:
    readers = Readers()

    measure(embedder(readers), ["a", "b", "c"], **readers.given())

    assert readers.events[4:7] == ["a", "b", "c"]
    assert set(readers.events[7:]) == {"wall", "own_cpu", "machine_cpu"}


def test_measuring_gives_the_sample_of_the_timed_batches() -> None:
    readers = Readers(wall=(1.0, 3.0), own_cpu=(0.0, 4.0), machine_cpu=(10.0, 15.0))

    sample = measure(embedder(readers), ["a", "b", "c"], **readers.given())

    assert sample.wall_seconds == pytest.approx(2.0, abs=TOLERANCE)
    assert sample.cpu_seconds == pytest.approx(4.0, abs=TOLERANCE)
    assert sample.rest_cpu_seconds == pytest.approx(1.0, abs=TOLERANCE)


# --- A pass over the tracks, one at a time ---


def test_every_track_is_handed_over_in_a_call_of_its_own_between_the_readings() -> None:
    readers = Readers()

    measure_tracks(embedder(readers), ["a", "b", "c"], **readers.given())

    assert set(readers.events[:3]) == {"wall", "own_cpu", "machine_cpu"}
    assert readers.events[3:6] == ["a", "b", "c"]
    assert set(readers.events[6:]) == {"wall", "own_cpu", "machine_cpu"}


def test_measuring_tracks_gives_the_sample_of_the_whole_pass() -> None:
    readers = Readers(wall=(1.0, 3.0), own_cpu=(0.0, 4.0), machine_cpu=(10.0, 15.0))

    sample = measure_tracks(embedder(readers), ["a", "b", "c"], **readers.given())

    assert sample.wall_seconds == pytest.approx(2.0, abs=TOLERANCE)
    assert sample.cpu_seconds == pytest.approx(4.0, abs=TOLERANCE)
    assert sample.rest_cpu_seconds == pytest.approx(1.0, abs=TOLERANCE)


# --- The readers ---


def usage_of(
    own: tuple[float, float], children: tuple[float, float]
) -> Callable[[int], resource.struct_rusage]:
    """Stand in for `resource.getrusage`: give the user and system seconds stated.

    The first pair is what the process itself has used, the second what its children have.
    """
    # A usage has sixteen fields, of which the first two are the user and system seconds.
    usages = {
        resource.RUSAGE_SELF: resource.struct_rusage((*own, *[0] * 14)),
        resource.RUSAGE_CHILDREN: resource.struct_rusage((*children, *[0] * 14)),
    }
    return usages.__getitem__


def test_the_cpu_seconds_of_the_benchmark_count_its_children() -> None:
    usage = usage_of(own=(1.0, 2.0), children=(4.0, 8.0))

    assert own_cpu_seconds(usage) == pytest.approx(15.0, abs=TOLERANCE)


def test_the_cpu_seconds_of_the_benchmark_are_read_to_the_microsecond() -> None:
    usage = usage_of(own=(0.000001, 0.000002), children=(0.000004, 0.000008))

    assert own_cpu_seconds(usage) == pytest.approx(0.000015, abs=TOLERANCE)


def test_the_ticks_of_the_machine_are_those_of_all_its_cores_added_up_state_by_state() -> None:
    # Two cores, each with its four counts in the order the kernel has them.
    counts = [1, 2, 3, 4, 10, 20, 30, 40]

    assert summed_over_cores(counts) == [11, 22, 33, 44]


def test_the_busy_time_of_the_machine_is_that_of_all_the_cores_the_kernel_counts() -> None:
    # Two cores as the kernel gives them, one after the other: user, system, idle, nice. The
    # first was busy for 3.5 seconds and the second for 8.5.
    counts = [100, 200, 5000, 50, 300, 400, 7000, 150]

    assert machine_cpu_seconds(lambda: counts) == pytest.approx(12.0, abs=TOLERANCE)


def test_busy_seconds_are_the_ticks_that_are_not_idle_at_a_hundred_a_second() -> None:
    # In the order the kernel has them: user, system, idle, nice.
    assert busy_seconds([100, 200, 5000, 50]) == pytest.approx(3.5, abs=TOLERANCE)

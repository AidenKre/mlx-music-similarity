"""The loop of the benchmark: rounds in shuffled order, a warm-up, and the rounds kept.

Nothing is timed here. The systems are stand-ins that share one counter: the sample a system
gives is the number of the call that gave it, counted from 0 over all the systems. With n
systems, the call numbered c therefore belongs to round c // n, counted from 0 with the
warm-up rounds first.
"""

import random
import weakref
from collections.abc import Callable, Sequence

import pytest

from benchmarks._rounds import check_then_measure, run_rounds

NAMES = ["mlx", "essentia", "onnx", "coreml"]

# Rounds that are measured and left out, when the caller does not say how many.
WARM_UP = 3

# Far more calls than any run here makes. A stand-in system fails past it, so that a loop
# that does not end fails its test and does not hang.
MOST_CALLS = 1000


class Bench:
    """Stands in for the systems, and keeps the name of the system behind every call."""

    def __init__(self, names: Sequence[str] = NAMES) -> None:
        self.names = list(names)
        self.calls: list[str] = []

    def systems(self) -> dict[str, Callable[[], int]]:
        """Give the systems by name, in the order the names were given."""
        return {name: self._system(name) for name in self.names}

    def rounds(self) -> list[tuple[str, ...]]:
        """Give the calls so far a round at a time: the names in the order they were run."""
        size = len(self.names)
        return [
            tuple(self.calls[start : start + size]) for start in range(0, len(self.calls), size)
        ]

    def _system(self, name: str) -> Callable[[], int]:
        def measure() -> int:
            assert len(self.calls) < MOST_CALLS, "the run does not end"
            self.calls.append(name)
            return len(self.calls) - 1

        return measure


def test_every_round_measures_every_system_exactly_once() -> None:
    bench = Bench()

    run_rounds(bench.systems(), 5, random.Random(0))

    assert len(bench.rounds()) == WARM_UP + 5
    assert all(sorted(order) == sorted(NAMES) for order in bench.rounds())


def test_the_order_differs_between_rounds() -> None:
    bench = Bench()

    run_rounds(bench.systems(), 5, random.Random(0))

    # Eight shuffles of four names: all alike once in 24**7 seeds, and not with this one.
    assert len(set(bench.rounds())) > 1


def test_the_first_three_rounds_are_not_in_the_results() -> None:
    bench = Bench()

    result = run_rounds(bench.systems(), 2, random.Random(0))

    # Five rounds were run, and the samples of the last two are the calls numbered 12 to 19.
    assert sorted(sample for name in NAMES for sample in result.samples[name]) == list(
        range(WARM_UP * len(NAMES), (WARM_UP + 2) * len(NAMES))
    )


def test_the_number_of_warm_up_rounds_can_be_set() -> None:
    bench = Bench()

    result = run_rounds(bench.systems(), 2, random.Random(0), warm_up=1)

    assert len(bench.rounds()) == 1 + 2
    assert min(sample for name in NAMES for sample in result.samples[name]) == len(NAMES)


def test_the_samples_of_a_system_are_its_own_in_the_order_of_the_rounds() -> None:
    bench = Bench()

    result = run_rounds(bench.systems(), 4, random.Random(0))

    for name in NAMES:
        assert [bench.calls[sample] for sample in result.samples[name]] == [name] * 4
        assert result.samples[name] == sorted(result.samples[name])


def test_the_samples_at_one_position_are_of_one_round() -> None:
    bench = Bench()

    result = run_rounds(bench.systems(), 4, random.Random(0))

    assert set(result.samples) == set(NAMES)
    for position in range(4):
        rounds = {result.samples[name][position] // len(NAMES) for name in NAMES}
        assert rounds == {WARM_UP + position}


def test_the_result_gives_the_order_each_kept_round_was_run_in() -> None:
    bench = Bench()

    result = run_rounds(bench.systems(), 4, random.Random(0))

    assert len(result.orders) == 4
    assert result.orders == bench.rounds()[WARM_UP:]


@pytest.mark.parametrize("count", [1, 2, 7])
def test_exactly_the_rounds_asked_for_are_run_and_kept(count: int) -> None:
    bench = Bench()

    result = run_rounds(bench.systems(), count, random.Random(0))

    assert len(bench.rounds()) == WARM_UP + count
    assert all(len(result.samples[name]) == count for name in NAMES)


def test_a_seed_fixes_the_order_of_every_round() -> None:
    first, second, other = Bench(), Bench(), Bench()

    run_rounds(first.systems(), 5, random.Random(7))
    run_rounds(second.systems(), 5, random.Random(7))
    run_rounds(other.systems(), 5, random.Random(8))

    assert first.rounds() == second.rounds()
    assert first.rounds() != other.rounds()


def test_a_system_that_raises_ends_the_run_with_that_error() -> None:
    bench = Bench(["a", "b"])
    systems = bench.systems()

    def broken() -> int:
        raise RuntimeError("the system broke")

    with pytest.raises(RuntimeError, match="the system broke"):
        run_rounds({**systems, "broken": broken}, 5, random.Random(0))

    # The run ended in its first round, a warm-up round: each of the others ran at most once.
    assert len(bench.calls) <= 2


# --- The checks of every level come before the first measurement ---


def level(name: str, events: list[str]) -> Callable[[], Callable[[], str]]:
    """Give a stand-in for a level, which adds what is done with it to the events."""

    def check() -> Callable[[], str]:
        events.append(f"check {name}")

        def measure() -> str:
            events.append(f"measure {name}")
            return f"record of {name}"

        return measure

    return check


def test_every_level_is_checked_before_the_first_one_is_measured() -> None:
    events: list[str] = []

    check_then_measure({"network": level("network", events), "track": level("track", events)})

    assert events == ["check network", "check track", "measure network", "measure track"]


def test_what_measuring_each_level_gave_is_given_by_its_name_in_the_order_of_the_levels() -> None:
    events: list[str] = []

    measured = check_then_measure({"b": level("b", events), "a": level("a", events)})

    assert list(measured.items()) == [("b", "record of b"), ("a", "record of a")]


def test_nothing_is_measured_when_the_check_of_a_later_level_fails() -> None:
    events: list[str] = []

    def refuse() -> Callable[[], str]:
        raise RuntimeError("the systems do not agree")

    with pytest.raises(RuntimeError, match="do not agree"):
        check_then_measure({"network": level("network", events), "track": refuse})

    assert events == ["check network"]


class Loaded:
    """Stands in for what a level loads to be measured, such as a model."""


def test_what_a_level_was_made_ready_with_is_let_go_before_the_next_level_is_measured() -> None:
    alive: list[bool] = []

    def first() -> Callable[[], str]:
        loaded = Loaded()
        seen.append(weakref.ref(loaded))
        return lambda: f"measured with {type(loaded).__name__}"

    def second() -> Callable[[], str]:
        def measure() -> str:
            alive.append(seen[0]() is not None)
            return "measured"

        return measure

    seen: list[weakref.ref[Loaded]] = []

    check_then_measure({"first": first, "second": second})

    assert alive == [False]

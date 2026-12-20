"""Filling batches with the items of many tracks, and giving each track its vector.

There are no threads here: the tests add tracks and run batches one at a time. The batch size
is 4 throughout, which is not the size the stand-in method declares.

An item is written as one number, v, and is the three values v, 2v and 3v. The stand-in
method doubles every value and gives a track the mean of its results. So the vector of a
track is twice the mean of the numbers of its items, then two and three times that: a track
with the items 1, 2 and 3 has the vector 4, 8, 12.

Where a test needs a vector that cannot be used, the three values of an item are written out
instead: a track whose one item is 1, NaN and 3 has the vector 2, NaN, 6.
"""

import gc
import math
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import pytest

from mlx_music_similarity._mlx import to_list
from mlx_music_similarity.methods._base import Method
from mlx_music_similarity.pipeline._batching import Batcher, Finished, Flaw

# The types of the helpers that the conftest file hands out.
type FakeMethod = Callable[..., Method]
type IsEvaluated = Callable[[mx.array], bool]

# No value here is above 128, and float32 values that size are less than 1e-5 apart. So this
# allows for the rounding of a mean and for nothing else.
TOLERANCE = 1e-4


@dataclass
class Batch:
    """One call of the compute step.

    Attributes:
        items: What the step was given.
        results: What it returned.
    """

    items: mx.array
    results: mx.array


def items(*numbers: float) -> mx.array:
    """Return the items of one track as an array that holds its values, one item a number."""
    return mx.array([[number, 2 * number, 3 * number] for number in numbers])


def numbers(batch: mx.array) -> list[float]:
    """Return the number each item of a batch was made from, which is its first value."""
    return to_list(batch[:, 0], float)


def about(*values: float) -> object:
    """Return what a list of numbers equals when each is within the tolerance of `values`."""
    return pytest.approx(list(values), abs=TOLERANCE)


def in_numbers(completed: list[Finished[str]]) -> list[tuple[str, list[float]]]:
    """Return the completed tracks in the order given, each with its vector as numbers."""
    return [(done.track, to_list(done.vector, float)) for done in completed]


def flaws(completed: list[Finished[str]]) -> list[tuple[str, Flaw | None]]:
    """Return the completed tracks in the order given, each with what is wrong with its vector."""
    return [(done.track, done.flaw) for done in completed]


@pytest.fixture
def method(fake_method: FakeMethod) -> Method:
    """The stand-in method, doubling every value. It declares a batch size of 8."""
    return fake_method(length=3, scale=2.0, batch_size=8)


@pytest.fixture
def batches(method: Method, monkeypatch: pytest.MonkeyPatch) -> list[Batch]:
    """Give the list that every call of the method's compute step is added to as it is made."""
    made: list[Batch] = []
    compute = type(method).compute

    def watched_compute(self: Method, batch: mx.array, files: Path | None = None) -> mx.array:
        results = compute(self, batch, files)
        made.append(Batch(batch, results))
        return results

    monkeypatch.setattr(type(method), "compute", watched_compute)
    return made


@pytest.fixture
def evaluations(
    batches: list[Batch], monkeypatch: pytest.MonkeyPatch, is_evaluated: IsEvaluated
) -> list[bool]:
    """Give the list that every evaluation asked of MLX adds an entry to, and carry each out.

    The entry says whether the results of the newest batch held their values before the
    evaluation, which they can only do if something else worked them out.
    """
    held_before: list[bool] = []
    evaluate = mx.eval

    def watched_eval(*arrays: object) -> None:
        held_before.append(bool(batches) and is_evaluated(batches[-1].results))
        evaluate(*arrays)

    monkeypatch.setattr(mx, "eval", watched_eval)
    return held_before


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch, is_evaluated: IsEvaluated) -> list[bool]:
    """Give the list that every reading of values out of an array adds an entry to.

    The entry says whether the array held its values before it was read. Reading one that
    does not makes MLX work it out there and then, which is an evaluation that no call of
    `mx.eval` shows. What is watched is `item`, `tolist` and the use of an array as a
    condition.
    """
    held_before: list[bool] = []

    def watch(name: str) -> None:
        read: Callable[[mx.array], object] = getattr(mx.array, name)

        def watched_read(array: mx.array) -> object:
            held_before.append(is_evaluated(array))
            return read(array)

        monkeypatch.setattr(mx.array, name, watched_read)

    for name in ("item", "tolist", "__bool__"):
        watch(name)
    return held_before


def test_batcher_needs_items_until_as_many_wait_as_fill_a_batch(method: Method) -> None:
    batcher = Batcher[str](method, 4)
    needed = [batcher.needs_items]

    for track, its_items in [("a", items(1, 2, 3)), ("b", items(4)), ("c", items(5))]:
        batcher.add(track, its_items)
        needed.append(batcher.needs_items)

    # Nothing waits, then 3 items, then 4, then 5.
    assert needed == [True, True, False, False]


def test_batcher_needs_items_again_once_a_batch_leaves_fewer_than_fill_another(
    method: Method,
) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", items(1, 2, 3, 4, 5, 6, 7, 8, 9, 10))
    needed = []

    for _ in range(2):
        batcher.run_batch()
        needed.append(batcher.needs_items)

    # Six items are left after the first batch, and two after the second.
    assert needed == [False, True]


def test_adding_a_track_computes_and_evaluates_nothing(
    method: Method, batches: list[Batch], evaluations: list[bool]
) -> None:
    batcher = Batcher[str](method, 4)

    batcher.add("a", items(1, 2, 3, 4, 5))

    assert batches == []
    assert evaluations == []


def test_items_from_several_tracks_fill_each_batch(method: Method, batches: list[Batch]) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", items(1, 2, 3))
    batcher.add("b", items(10, 20, 30))
    batcher.add("c", items(5, 7))

    batcher.run_batch()
    batcher.run_batch()

    assert [numbers(batch.items) for batch in batches] == [about(1, 2, 3, 10), about(20, 30, 5, 7)]


def test_full_batch_has_the_size_the_batcher_was_given_not_the_one_the_method_declares(
    method: Method, batches: list[Batch]
) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", items(1, 2, 3, 4, 5, 6, 7, 8, 9, 10))

    batcher.run_batch()

    assert method.batch_size == 8
    assert batches[0].items.shape == (4, 3)


def test_last_batch_may_be_short(method: Method, batches: list[Batch]) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", items(1, 2, 3))
    batcher.add("b", items(10, 20, 30))
    batcher.run_batch()

    completed = batcher.run_batch()

    assert numbers(batches[1].items) == about(20, 30)
    # The mean of 10, 20 and 30 is 20.
    assert in_numbers(completed) == [("b", about(40, 80, 120))]


def test_running_a_batch_with_nothing_waiting_computes_nothing_and_completes_nothing(
    method: Method, batches: list[Batch], evaluations: list[bool]
) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", items(1, 2, 3, 4))
    batcher.run_batch()
    batches.clear()
    evaluations.clear()

    completed = batcher.run_batch()

    assert completed == []
    assert batches == []
    assert evaluations == []


def test_each_result_returns_to_its_own_track(method: Method) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", items(1, 2, 3))
    batcher.add("b", items(10, 20, 30))
    batcher.add("c", items(5, 7))

    # The first batch holds all of "a" and the first item of "b", the second the rest.
    completed = batcher.run_batch() + batcher.run_batch()

    # The means are 2, 20 and 6.
    assert in_numbers(completed) == [
        ("a", about(4, 8, 12)),
        ("b", about(40, 80, 120)),
        ("c", about(12, 24, 36)),
    ]


def test_combine_step_is_given_the_results_of_a_track_in_the_order_of_its_items(
    method: Method, monkeypatch: pytest.MonkeyPatch
) -> None:
    def weighted_by_place(self: Method, results: mx.array) -> mx.array:
        # The first result counts once, the second twice and so on. So the vector tells the
        # order the results came in, which the mean of the stand-in method does not.
        places = mx.arange(1, results.shape[0] + 1).reshape(-1, 1)
        return (results * places).sum(axis=0)

    monkeypatch.setattr(type(method), "combine", weighted_by_place)
    batcher = Batcher[str](method, 4)
    batcher.add("a", items(5, 7))
    batcher.add("b", items(4, 3, 2, 1))

    # The first batch holds all of "a" and the first two items of "b", the second the rest.
    completed = batcher.run_batch() + batcher.run_batch()

    # Before the doubling, "a" gives 5 + 2 * 7, which is 19, and "b" gives
    # 4 + 2 * 3 + 3 * 2 + 4 * 1, which is 20.
    assert in_numbers(completed) == [("a", about(38, 76, 114)), ("b", about(40, 80, 120))]


def test_track_gets_its_vector_from_the_batch_that_computes_its_last_item(method: Method) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", items(1, 2, 3))
    batcher.add("b", items(10, 20, 30))
    batcher.add("c", items(5, 7))

    completed = [[track for track, _, _ in batcher.run_batch()] for _ in range(2)]

    # The first batch ends on the first item of "b". Its last item is in the second.
    assert completed == [["a"], ["b", "c"]]


def test_track_with_one_item_gets_its_vector(method: Method, batches: list[Batch]) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", items(5))

    completed = batcher.run_batch()

    assert [numbers(batch.items) for batch in batches] == [about(5)]
    assert in_numbers(completed) == [("a", about(10, 20, 30))]


def test_track_with_exactly_a_batch_of_items_gets_its_vector_from_one_batch(
    method: Method, batches: list[Batch]
) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", items(1, 2, 4, 5))

    completed = batcher.run_batch()

    assert [numbers(batch.items) for batch in batches] == [about(1, 2, 4, 5)]
    # The mean of 1, 2, 4 and 5 is 3.
    assert in_numbers(completed) == [("a", about(6, 12, 18))]
    assert batcher.run_batch() == []


def test_track_with_ten_items_gets_its_vector_from_its_third_batch(
    method: Method, batches: list[Batch]
) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", items(1, 2, 3, 4, 5, 6, 7, 8, 9, 10))

    completed = [in_numbers(batcher.run_batch()) for _ in range(3)]

    assert [numbers(batch.items) for batch in batches] == [
        about(1, 2, 3, 4),
        about(5, 6, 7, 8),
        about(9, 10),
    ]
    # The mean of 1 to 10 is 5.5.
    assert completed == [[], [], [("a", about(11, 22, 33))]]


def test_batch_may_hold_the_end_of_one_track_whole_tracks_and_the_start_of_another(
    method: Method, batches: list[Batch]
) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", items(1, 2, 3, 4, 5))
    batcher.add("b", items(10))
    batcher.add("c", items(20))
    batcher.add("d", items(6, 8))

    completed = [in_numbers(batcher.run_batch()) for _ in range(3)]

    assert [numbers(batch.items) for batch in batches] == [
        about(1, 2, 3, 4),
        about(5, 10, 20, 6),
        about(8),
    ]
    # The means are 3, 10, 20 and 7.
    assert completed == [
        [],
        [("a", about(6, 12, 18)), ("b", about(20, 40, 60)), ("c", about(40, 80, 120))],
        [("d", about(14, 28, 42))],
    ]


def test_compute_step_is_called_once_per_batch(method: Method, batches: list[Batch]) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", items(1, 2, 3))
    batcher.add("b", items(10, 20, 30))
    batcher.add("c", items(5, 6, 7, 8))
    calls = []

    for _ in range(3):
        batcher.run_batch()
        calls.append(len(batches))

    assert calls == [1, 2, 3]
    assert [len(numbers(batch.items)) for batch in batches] == [4, 4, 2]


def test_track_may_be_identified_by_anything(method: Method) -> None:
    # A list cannot be hashed, so this also shows that tracks are not looked up by what
    # identifies them.
    unhashable = ["c"]
    batcher = Batcher[object](method, 4)
    for track in ["a", 7, unhashable]:
        batcher.add(track, items(1))

    completed = batcher.run_batch()

    assert [track for track, _, _ in completed] == ["a", 7, ["c"]]
    assert completed[2][0] is unhashable


def test_vectors_hold_their_values_when_a_batch_returns_them(
    method: Method, is_evaluated: IsEvaluated
) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", items(1, 2, 3, 4, 5))
    batcher.add("b", items(10))
    batcher.add("c", items(20))
    batcher.add("d", items(6, 8))

    # "a" is completed with results from two batches, and "d" by a short batch.
    completed = batcher.run_batch() + batcher.run_batch() + batcher.run_batch()

    assert [track for track, _, _ in completed] == ["a", "b", "c", "d"]
    assert all(is_evaluated(vector) for _, vector, _ in completed)


def test_results_of_a_batch_hold_their_values_after_it_even_if_it_completed_no_track(
    method: Method, batches: list[Batch], is_evaluated: IsEvaluated
) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", items(1, 2, 3, 4, 5))
    batcher.add("b", items(10))
    batcher.add("c", items(20))
    batcher.add("d", items(6, 8))
    held = []

    # The first batch completes no track, the second three, and the third one.
    for _ in range(3):
        batcher.run_batch()
        held.append(is_evaluated(batches[-1].results))

    assert held == [True, True, True]


def test_each_batch_forces_exactly_one_evaluation(
    method: Method, batches: list[Batch], evaluations: list[bool]
) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", items(1, 2, 3, 4, 5))
    batcher.add("b", items(10))
    batcher.add("c", items(20))
    batcher.add("d", items(6, 8))
    forced = []

    # The first batch completes no track, the second three, and the third one.
    for _ in range(3):
        batcher.run_batch()
        forced.append(len(evaluations))

    assert forced == [1, 2, 3]
    # Nothing had worked the results of a batch out before its one evaluation.
    assert evaluations == [False, False, False]


def test_values_are_read_only_from_arrays_that_the_evaluation_of_the_batch_worked_out(
    method: Method, evaluations: list[bool], reads: list[bool]
) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", items(1, 2, 3, 4, 5))
    batcher.add("b", mx.array([[1.0, math.nan, 3.0]]))
    batcher.add("c", items(0))
    batcher.add("d", items(6, 8))

    # The first batch completes no track, the second three, and the third one.
    for _ in range(3):
        batcher.run_batch()

    assert len(evaluations) == 3
    # Telling what is wrong with a vector takes reading something, and nothing that was read
    # had been left for the reading to work out.
    assert reads
    assert all(reads)


@pytest.mark.parametrize(
    "values",
    [[1.0, 2.0, 3.0], [0.0, 0.0, 5.0], [-1.0, -2.0, -3.0], [-1.0, 0.0, 1.0]],
    ids=["ordinary", "one value that is not zero", "negative", "values that add up to zero"],
)
def test_vector_of_finite_values_that_are_not_all_zero_has_no_flaw(
    method: Method, values: list[float]
) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", mx.array([values]))

    completed = batcher.run_batch()

    assert flaws(completed) == [("a", None)]


@pytest.mark.parametrize(
    "value", [math.nan, math.inf, -math.inf], ids=["NaN", "infinity", "minus infinity"]
)
def test_vector_that_holds_a_value_that_is_not_finite_is_flawed_as_not_finite(
    method: Method, value: float
) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", mx.array([[1.0, value, 3.0]]))

    completed = batcher.run_batch()

    assert flaws(completed) == [("a", Flaw.NOT_FINITE)]


@pytest.mark.parametrize(
    "values", [[0.0, 0.0, 0.0], [-0.0, 0.0, -0.0]], ids=["zeros", "zeros with a minus sign"]
)
def test_vector_whose_values_are_all_zero_is_flawed_as_all_zero(
    method: Method, values: list[float]
) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", mx.array([values]))

    completed = batcher.run_batch()

    assert flaws(completed) == [("a", Flaw.ALL_ZERO)]


def test_vector_that_has_zeros_and_a_value_that_is_not_finite_is_flawed_as_not_finite(
    method: Method,
) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", mx.array([[0.0, math.nan, 0.0]]))

    completed = batcher.run_batch()

    assert flaws(completed) == [("a", Flaw.NOT_FINITE)]


def test_vector_with_no_values_is_flawed_as_all_zero(method: Method) -> None:
    batcher = Batcher[str](method, 4)
    # Two items of no values each, which the stand-in method gives a vector of no values.
    batcher.add("a", mx.zeros((2, 0)))

    completed = batcher.run_batch()

    assert [(track, vector.shape, flaw) for track, vector, flaw in completed] == [
        ("a", (0,), Flaw.ALL_ZERO)
    ]


def test_flaw_of_a_vector_goes_to_its_own_track_and_to_no_other_in_the_batch(
    method: Method,
) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", items(5))
    batcher.add("b", mx.array([[1.0, math.inf, 3.0]]))
    batcher.add("c", items(0))
    batcher.add("d", items(9))

    completed = batcher.run_batch()

    assert flaws(completed) == [
        ("a", None),
        ("b", Flaw.NOT_FINITE),
        ("c", Flaw.ALL_ZERO),
        ("d", None),
    ]
    usable = [done for done in completed if done[2] is None]
    assert in_numbers(usable) == [("a", about(10, 20, 30)), ("d", about(18, 36, 54))]


def test_flaw_is_found_in_a_vector_made_from_the_results_of_several_batches(
    method: Method,
) -> None:
    batcher = Batcher[str](method, 4)
    # The NaN is in the first of the five items, so in the first batch, which completes no
    # track. The vector is made by the second.
    batcher.add("a", mx.array([[1.0, math.nan, 3.0], *([[1.0, 2.0, 3.0]] * 4)]))

    completed = [flaws(batcher.run_batch()) for _ in range(2)]

    assert completed == [[], [("a", Flaw.NOT_FINITE)]]


def test_vector_that_is_flawed_is_returned_all_the_same_holding_its_values(
    method: Method, is_evaluated: IsEvaluated
) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", items(0))

    completed = batcher.run_batch()

    assert in_numbers(completed) == [("a", about(0, 0, 0))]
    assert is_evaluated(completed[0][1])


def test_batcher_lets_go_of_the_items_of_a_track_once_the_last_of_them_is_computed(
    method: Method,
) -> None:
    batcher = Batcher[str](method, 4)
    its_items = items(1, 2, 3)
    kept = weakref.ref(its_items)
    batcher.add("a", its_items)
    batcher.add("b", items(10, 20, 30))
    del its_items

    # The batch holds all of "a" and the first item of "b".
    batcher.run_batch()

    gc.collect()
    assert kept() is None


def test_batcher_lets_go_of_a_track_once_its_vector_is_made(method: Method) -> None:
    # The track is named by a frozen set, since Python can tell a test when one of those is
    # no longer kept, which it cannot do for a string.
    track = frozenset({"a"})
    kept = weakref.ref(track)
    batcher = Batcher[frozenset[str]](method, 4)
    batcher.add(track, items(1, 2, 3))
    batcher.add(frozenset({"b"}), items(10, 20, 30))

    # The batch holds all of the first track and the first item of the second.
    completed = batcher.run_batch()

    assert [done for done, _, _ in completed] == [track]
    del track, completed
    gc.collect()
    assert kept() is None


def test_finished_track_is_given_with_its_vector_and_its_flaw_by_name(method: Method) -> None:
    batcher = Batcher[str](method, 4)
    batcher.add("a", items(1, 2))

    (finished,) = batcher.run_batch()

    assert finished.track == "a"
    # The mean of 1 and 2 is 1.5.
    assert to_list(finished.vector, float) == about(3, 6, 9)
    assert finished.flaw is None

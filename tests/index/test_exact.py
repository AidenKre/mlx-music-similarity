"""The exact search: every live row's cosine with the query row, best first."""

import mlx.core as mx
import pytest

from mlx_music_similarity._mlx import to_list
from mlx_music_similarity.index import _exact
from mlx_music_similarity.index._exact import search
from mlx_music_similarity.index._store import VectorStore

# A score is worked out in float32, whose rounding is more than ten times finer than this.
TOLERANCE = 1e-6

# The query, whose length is 5, and vectors named for where they point beside it. Each has a
# whole-number length, so its cosine with the query is a ratio of small whole numbers:
# the sum of the products of their values, over the product of their lengths.
QUERY = [3.0, 4.0, 0.0]
SAME = [6.0, 8.0, 0.0]  # 50 / (5 * 10) = 1
NEAR = [4.0, 3.0, 0.0]  # 24 / (5 * 5) = 0.96
SKEW = [0.0, 4.0, 3.0]  # 16 / (5 * 5) = 0.64
FAR = [3.0, 0.0, 4.0]  # 9 / (5 * 5) = 0.36
ACROSS = [0.0, 0.0, 2.0]  # 0 / (5 * 2) = 0
OPPOSITE = [-3.0, -4.0, 0.0]  # -25 / (5 * 5) = -1


def store_of(vectors: list[list[float]], tail_threshold: int = 2) -> VectorStore:
    """Return a store holding `vectors` under rows 0, 1, 2 and so on.

    At the default threshold every two rows are a block, and an odd last row is the tail.
    """
    store = VectorStore(3, tail_threshold=tail_threshold)
    for vector in vectors:
        store.add(mx.array(vector))
    return store


def rows_of(found: list[tuple[int, float]]) -> list[int]:
    """Return the rows of a search result, in the order they were returned."""
    return [row for row, _ in found]


def is_evaluated(array: mx.array) -> bool:
    """Return whether `array` holds its values already, without making MLX work them out."""
    try:
        # MLX only tells the size of the memory behind an array that has been evaluated.
        mx.get_array_buffer_size(array)
    except ValueError:
        return False
    return True


def test_scores_are_the_cosines_of_the_rows_with_the_query_row() -> None:
    # [1, 2, 2] has length 3 and [0, 5, 12] has length 13.
    store = store_of([QUERY, [1.0, 2.0, 2.0], [0.0, 5.0, 12.0], NEAR, ACROSS, OPPOSITE, SAME])

    found = search(store, 0, None)

    assert dict(found) == pytest.approx(
        {1: 11 / 15, 2: 20 / 65, 3: 24 / 25, 4: 0.0, 5: -1.0, 6: 1.0}, abs=TOLERANCE
    )


def test_results_are_best_first() -> None:
    store = store_of([QUERY, FAR, SAME, ACROSS, NEAR, SKEW])

    found = search(store, 0, None)

    assert rows_of(found) == [2, 4, 5, 1, 3]


@pytest.mark.parametrize(("k", "rows"), [(1, [2]), (None, [2, 3, 4])])
def test_dead_row_is_never_returned(k: int | None, rows: list[int]) -> None:
    store = store_of([QUERY, SAME, NEAR, SKEW, FAR])

    # The row dropped is the one most like the query.
    store.drop(1)
    found = search(store, 0, k)

    assert rows_of(found) == rows


@pytest.mark.parametrize(("k", "rows"), [(1, [0]), (None, [0, 2])])
def test_query_row_is_never_returned(k: int | None, rows: list[int]) -> None:
    store = store_of([SAME, QUERY, NEAR])

    found = search(store, 1, k)

    assert rows_of(found) == rows


def test_k_of_two_returns_the_two_best_rows() -> None:
    store = store_of([QUERY, FAR, SAME, ACROSS, NEAR, SKEW])

    found = search(store, 0, 2)

    assert rows_of(found) == [2, 4]


def test_k_of_two_with_three_rows_tied_for_second_place_returns_all_the_tied_rows() -> None:
    # The three tied rows are in three different blocks.
    store = store_of([QUERY, NEAR, FAR, NEAR, SAME, NEAR, ACROSS])

    found = search(store, 0, 2)

    assert rows_of(found) == [4, 1, 3, 5]


def test_rows_tied_below_the_kth_place_are_left_out() -> None:
    store = store_of([QUERY, SKEW, SAME, SKEW, NEAR])

    found = search(store, 0, 2)

    assert rows_of(found) == [2, 4]


def test_rows_with_equal_scores_are_returned_in_row_order() -> None:
    store = store_of([QUERY, NEAR, NEAR, NEAR, SAME])

    found = search(store, 0, 4)

    assert rows_of(found) == [4, 1, 2, 3]


def test_k_of_none_returns_every_live_row_but_the_query_row() -> None:
    store = store_of([QUERY, SAME, OPPOSITE, ACROSS, NEAR])

    store.drop(4)
    found = search(store, 0, None)

    assert sorted(rows_of(found)) == [1, 2, 3]


# What is raised out of the evaluation: an error of MLX's, or the user's Ctrl-C.
@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_search_answers_as_before_after_a_compaction_whose_evaluation_failed(
    error: type[BaseException], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Rows 0 to 3 are in two blocks and row 4 is in the tail. Row 2 is dead.
    store = store_of([QUERY, NEAR, ACROSS, FAR, SAME])
    store.drop(2)

    def refuse(*arrays: object) -> None:
        raise error("stand-in for a failure while values are worked out")

    with monkeypatch.context() as patch:
        patch.setattr(mx, "eval", refuse)
        with pytest.raises(error):
            # A compaction that would move every row it keeps.
            store.compact([4, 3, 1, 0])

    found = search(store, 0, None)

    assert rows_of(found) == [4, 1, 3]
    assert [score for _, score in found] == pytest.approx([1.0, 0.96, 0.36], abs=TOLERANCE)


# The rows kept, the row the query has afterwards, and what a search from it then finds.
@pytest.mark.parametrize(
    ("kept", "query", "rows", "scores"),
    [
        ([0, 1, 2, 3, 4], 0, [4, 1, 3, 2], [1.0, 0.96, 0.36, 0.0]),
        ([4, 0, 3], 1, [0, 2], [1.0, 0.36]),
    ],
    ids=["every row kept", "some rows kept"],
)
def test_compaction_of_a_tail_kept_in_chunks_leaves_a_length_for_each_row_and_no_more(
    kept: list[int], query: int, rows: list[int], scores: list[float]
) -> None:
    # All five rows are in the tail: two chunks of two, each with its lengths, and one loose.
    store = VectorStore(3, tail_threshold=8, tail_chunk=2)
    for vector in [QUERY, NEAR, ACROSS, FAR, SAME]:
        store.add(mx.array(vector))

    store.compact(kept)
    found = search(store, query, None)

    # A length left behind from a chunk would be one too many, and no search could score.
    assert store.norms().shape == (len(store),)
    assert rows_of(found) == rows
    assert [score for _, score in found] == pytest.approx(scores, abs=TOLERANCE)


# The store searched has five rows, and two of them can be returned.
@pytest.mark.parametrize("k", [3, 4, 5, 10])
def test_k_above_the_number_of_rows_that_can_be_returned_returns_them_all(k: int) -> None:
    store = store_of([QUERY, SAME, NEAR, SKEW, FAR])

    store.drop(2)
    store.drop(3)
    found = search(store, 0, k)

    assert rows_of(found) == [1, 4]


def test_search_spans_several_blocks_and_the_tail() -> None:
    store = store_of([QUERY, ACROSS, FAR, SAME, NEAR])

    found = search(store, 0, None)

    # Row 1 shares the first block with the query, rows 2 and 3 are the second block, and
    # row 4 is in the tail.
    assert [len(block) for block in store.blocks] == [2, 2]
    assert store.tail_size == 1
    assert rows_of(found) == [3, 4, 2, 1]


# With these rows a `k` of 1 is answered from the best few rows alone, a `k` of 2 meets a tie
# across the cut, and the other two rank every row.
@pytest.mark.parametrize("k", [1, 2, None, 10])
def test_search_forces_exactly_one_evaluation(
    k: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = VectorStore(3, tail_threshold=2)
    for vector in [QUERY, NEAR, FAR, NEAR, SAME, NEAR, ACROSS]:
        # A vector that is still a computation, so that nothing the store holds has a value
        # until something forces one.
        store.add(mx.array(vector) * 1.0)
    store.drop(2)
    stored = store.parts()
    # For each evaluation the search asks for: whether anything stored had a value by then.
    forced_before_each_evaluation: list[bool] = []
    # For each array the search reads into Python: whether it had its values by then.
    evaluated_when_read: list[bool] = []
    evaluate = mx.eval

    def counting_eval(*arrays: mx.array) -> None:
        forced_before_each_evaluation.append(any(is_evaluated(array) for array in stored))
        evaluate(*arrays)

    def checked_to_list[T: (int, float)](array: mx.array, element: type[T]) -> list[T]:
        evaluated_when_read.append(is_evaluated(array))
        return to_list(array, element)

    monkeypatch.setattr(mx, "eval", counting_eval)
    monkeypatch.setattr(_exact, "to_list", checked_to_list)

    found = search(store, 0, k)

    # One evaluation was asked for, and nothing stored was made to take a value before it.
    assert forced_before_each_evaluation == [False]
    # Reading an array that has no values yet would be a second evaluation.
    assert evaluated_when_read
    assert all(evaluated_when_read)
    assert found


def test_search_spans_a_block_a_chunk_of_the_tail_and_loose_vectors() -> None:
    store = VectorStore(3, tail_threshold=4, tail_chunk=2)
    for vector in [QUERY, ACROSS, FAR, SAME, NEAR, SKEW, OPPOSITE]:
        store.add(mx.array(vector))

    found = search(store, 0, None)

    # Rows 0 to 3 are the block, rows 4 and 5 a chunk of the tail, and row 6 is loose.
    assert [part.shape for part in store.parts()] == [(4, 3), (2, 3), (1, 3)]
    assert rows_of(found) == [3, 4, 5, 2, 1, 6]
    assert [score for _, score in found] == pytest.approx(
        [1.0, 0.96, 0.64, 0.36, 0.0, -1.0], abs=TOLERANCE
    )

"""The vector store: rows handed out in order, a short tail, and blocks that stay as built."""

from collections.abc import Callable

import mlx.core as mx
import pytest

from mlx_music_similarity._mlx import to_list
from mlx_music_similarity.index._exact import search
from mlx_music_similarity.index._store import VectorStore

# The types of the helpers that the conftest files hand out.
type IsEvaluated = Callable[[mx.array], bool]

# Every value stored here is exactly representable in float32, so this only allows for
# rounding in the comparison itself.
TOLERANCE = 1e-6


def values(number: int) -> list[float]:
    """Return the three values of test vector `number`, which differ from every other's."""
    return [float(number), number + 0.5, -float(number)]


def vector(number: int) -> mx.array:
    """Return test vector `number` as a float32 array of three values."""
    return mx.array(values(number))


def test_adding_a_vector_returns_its_row() -> None:
    store = VectorStore(3)

    rows = [store.add(vector(number)) for number in range(3)]

    assert rows == [0, 1, 2]


def test_stored_vector_reads_back_equal_within_tolerance() -> None:
    store = VectorStore(3)
    store.add(vector(1))
    row = store.add(vector(2))

    stored = store.vector(row)

    assert stored.dtype == mx.float32
    assert to_list(stored, float) == pytest.approx(values(2), abs=TOLERANCE)


def test_vectors_read_back_from_blocks_and_from_the_tail() -> None:
    store = VectorStore(3, tail_threshold=2)
    rows = [store.add(vector(number)) for number in range(5)]

    stored = [to_list(store.vector(row), float) for row in rows]

    # Rows 0 to 3 are in two blocks by now, and row 4 is in the tail.
    assert [len(block) for block in store.blocks] == [2, 2]
    for number, read in enumerate(stored):
        assert read == pytest.approx(values(number), abs=TOLERANCE)


@pytest.mark.parametrize("row", [-1, 2])
def test_reading_a_row_the_store_does_not_hold_is_rejected(row: int) -> None:
    store = VectorStore(3)
    store.add(vector(0))
    store.add(vector(1))

    with pytest.raises(IndexError):
        store.vector(row)


def test_add_that_fills_the_tail_moves_it_into_a_block() -> None:
    store = VectorStore(3, tail_threshold=4)

    for number in range(4):
        store.add(vector(number))

    assert [block.shape for block in store.blocks] == [(4, 3)]
    assert store.tail_size == 0


def test_fifth_add_at_a_threshold_of_four_leaves_a_block_of_four_rows_and_a_tail_of_one() -> None:
    store = VectorStore(3, tail_threshold=4)

    for number in range(5):
        store.add(vector(number))

    assert [block.shape for block in store.blocks] == [(4, 3)]
    assert store.tail_size == 1


def test_tail_threshold_defaults_to_8192() -> None:
    store = VectorStore(1)
    one_value = mx.zeros((1,))

    for _ in range(8191):
        store.add(one_value)
    blocks_before_the_tail_is_full = len(store.blocks)
    store.add(one_value)

    assert blocks_before_the_tail_is_full == 0
    assert [block.shape for block in store.blocks] == [(8192, 1)]


def test_add_does_not_rebuild_existing_blocks() -> None:
    store = VectorStore(3, tail_threshold=2)
    store.add(vector(0))
    store.add(vector(1))
    first_block = store.blocks[0]

    # Three more adds: one into the tail, one that completes a second block, one after it.
    blocks_after_each_add = []
    for number in range(2, 5):
        store.add(vector(number))
        blocks_after_each_add.append(list(store.blocks))

    assert len(blocks_after_each_add[-1]) == 2
    # The first block is the very array it was, not a copy or a restacked equal.
    assert all(blocks[0] is first_block for blocks in blocks_after_each_add)


def test_store_reports_its_number_of_rows() -> None:
    store = VectorStore(3, tail_threshold=2)

    for number in range(3):
        store.add(vector(number))

    # Two of the rows are in a block and one is in the tail.
    assert len(store) == 3


def test_empty_store_has_no_rows() -> None:
    assert len(VectorStore(3)) == 0


def test_store_reports_its_dimension() -> None:
    assert VectorStore(3).dimension == 3


@pytest.mark.parametrize("length", [2, 4])
def test_vector_of_another_length_is_rejected(length: int) -> None:
    store = VectorStore(3)

    with pytest.raises(ValueError, match="3"):
        store.add(mx.zeros((length,)))


def test_array_of_several_vectors_is_rejected() -> None:
    store = VectorStore(3)

    with pytest.raises(ValueError, match="3"):
        store.add(mx.zeros((2, 3)))


# Vectors whose lengths are whole numbers: 5, 2, 3, 10 and 13.
MEASURED = [[3.0, 4.0, 0.0], [0.0, 0.0, 2.0], [1.0, 2.0, 2.0], [6.0, 8.0, 0.0], [0.0, 5.0, 12.0]]
LENGTHS = [5.0, 2.0, 3.0, 10.0, 13.0]


def store_of(count: int, tail_threshold: int = 2) -> VectorStore:
    """Return a store holding test vectors 0 to `count - 1` under the rows of the same numbers."""
    store = VectorStore(3, tail_threshold=tail_threshold)
    for number in range(count):
        store.add(vector(number))
    return store


def measured_store() -> VectorStore:
    """Return a store holding the `MEASURED` vectors: two blocks of two, and one in the tail."""
    store = VectorStore(3, tail_threshold=2)
    for measured in MEASURED:
        store.add(mx.array(measured))
    return store


def test_added_row_is_live() -> None:
    store = store_of(3)

    assert [store.is_live(row) for row in range(3)] == [True, True, True]


def test_dropped_row_is_not_live() -> None:
    store = store_of(3)

    store.drop(1)

    assert [store.is_live(row) for row in range(3)] == [True, False, True]


def test_dropped_row_is_not_counted_as_live() -> None:
    store = store_of(3)

    store.drop(1)

    assert store.live_count == 2


def test_row_dropped_twice_is_counted_as_dead_once() -> None:
    store = store_of(3)

    store.drop(1)
    store.drop(1)

    assert store.live_count == 2


def test_drop_moves_nothing() -> None:
    store = store_of(3)
    parts = store.parts()

    store.drop(0)
    store.drop(2)

    # The rows are all still there, in the very arrays that held them.
    assert len(store) == 3
    assert [part.shape for part in parts] == [(2, 3), (1, 3)]
    assert all(now is before for now, before in zip(store.parts(), parts, strict=True))


@pytest.mark.parametrize("row", [-1, 2])
def test_dropping_a_row_the_store_does_not_hold_is_rejected(row: int) -> None:
    store = store_of(2)

    with pytest.raises(IndexError):
        store.drop(row)


@pytest.mark.parametrize("row", [-1, 2])
def test_asking_whether_a_row_the_store_does_not_hold_is_live_is_rejected(row: int) -> None:
    store = store_of(2)

    with pytest.raises(IndexError):
        store.is_live(row)


def test_compaction_leaves_one_block_holding_the_given_rows_in_the_given_order() -> None:
    # Rows 0 to 3 are in two blocks and row 4 is in the tail.
    store = store_of(5)
    store.drop(1)

    store.compact([4, 0, 3, 2])

    assert [block.shape for block in store.blocks] == [(4, 3)]
    assert store.tail_size == 0
    block = store.blocks[0]
    for line, number in enumerate([4, 0, 3, 2]):
        assert to_list(block[line], float) == pytest.approx(values(number), abs=TOLERANCE)


def test_compaction_returns_the_new_row_of_each_old_row() -> None:
    store = store_of(5)
    store.drop(1)

    renumbered = store.compact([4, 0, 3, 2])

    assert renumbered == {4: 0, 0: 1, 3: 2, 2: 3}


def test_compacted_store_has_only_the_kept_rows_and_all_are_live() -> None:
    store = store_of(5)
    store.drop(1)

    store.compact([4, 0, 3, 2])

    assert len(store) == 4
    assert store.live_count == 4
    assert [store.is_live(row) for row in range(4)] == [True, True, True, True]


def test_live_row_left_out_of_compaction_is_discarded() -> None:
    store = store_of(3)

    renumbered = store.compact([2, 0])

    assert renumbered == {2: 0, 0: 1}
    assert len(store) == 2
    assert to_list(store.vector(0), float) == pytest.approx(values(2), abs=TOLERANCE)
    assert to_list(store.vector(1), float) == pytest.approx(values(0), abs=TOLERANCE)


def test_rows_added_after_compaction_follow_the_kept_rows() -> None:
    store = store_of(5)
    store.drop(1)
    store.compact([4, 0, 3, 2])

    # At a threshold of two, the first two of these fill a block and the third stays in the tail.
    rows = [store.add(vector(number)) for number in (7, 8, 9)]

    assert rows == [4, 5, 6]
    assert [block.shape for block in store.blocks] == [(4, 3), (2, 3)]
    for row, number in enumerate([4, 0, 3, 2, 7, 8, 9]):
        assert to_list(store.vector(row), float) == pytest.approx(values(number), abs=TOLERANCE)


def test_compaction_that_keeps_no_row_leaves_the_store_empty() -> None:
    store = store_of(3)
    for row in range(3):
        store.drop(row)

    renumbered = store.compact([])

    assert renumbered == {}
    assert len(store) == 0
    assert len(store.blocks) == 0
    assert store.tail_size == 0


def test_compaction_works_out_its_block_at_once(is_evaluated: IsEvaluated) -> None:
    # Nothing stored has its values yet, so that only the compaction can have forced them.
    store = VectorStore(3, tail_threshold=2)
    for number in range(5):
        store.add(vector(number) * 1.0)
    store.drop(0)
    store.compact([1, 2, 3, 4])
    assert is_evaluated(store.blocks[0])


def test_compaction_does_not_work_out_the_lengths_of_its_block(
    is_evaluated: IsEvaluated,
) -> None:
    # Working them out there would take memory while the old blocks are still held.
    store = store_of(5)
    store.drop(0)
    store.compact([1, 2, 3, 4])
    assert [is_evaluated(lengths) for lengths in store._block_norms] == [False]


def test_store_works_out_the_lengths_of_its_blocks_when_asked_to(
    is_evaluated: IsEvaluated,
) -> None:
    store = store_of(5)
    store.drop(0)
    store.compact([1, 2, 3, 4])
    store.work_out_block_norms()
    assert [is_evaluated(lengths) for lengths in store._block_norms] == [True]


def test_lengths_of_every_block_are_worked_out_when_the_store_is_asked_to(
    is_evaluated: IsEvaluated,
) -> None:
    # Two blocks of two that nothing has asked a value of, and one vector in the tail.
    store = VectorStore(3, tail_threshold=2)
    for number in range(5):
        store.add(vector(number) * 1.0)
    store.work_out_block_norms()
    assert [is_evaluated(lengths) for lengths in store._block_norms] == [True, True]


def test_store_without_a_block_can_be_asked_to_work_out_the_lengths_of_its_blocks() -> None:
    store = store_of(1)
    store.work_out_block_norms()
    assert len(store.blocks) == 0


def test_compaction_that_keeps_every_row_of_a_single_block_leaves_the_block_as_it_is() -> None:
    store = store_of(2)
    block = store.blocks[0]
    renumbered = store.compact([0, 1])
    assert (renumbered, len(store.blocks)) == ({0: 0, 1: 1}, 1)
    assert store.blocks[0] is block


def test_compaction_that_keeps_every_row_joins_the_blocks_and_the_tail_in_order() -> None:
    store = store_of(5)
    renumbered = store.compact([0, 1, 2, 3, 4])
    assert renumbered == {row: row for row in range(5)}
    assert len(store.blocks) == 1
    assert to_list(store.blocks[0].flatten(), float) == pytest.approx(
        [value for number in range(5) for value in values(number)], abs=TOLERANCE
    )


def test_compaction_that_keeps_every_row_of_one_block_and_a_tail_joins_them_in_order() -> None:
    # Rows 0 and 1 are in the one block and row 2 is in the tail.
    store = store_of(3)
    assert ([block.shape for block in store.blocks], store.tail_size) == ([(2, 3)], 1)

    renumbered = store.compact([0, 1, 2])

    assert renumbered == {0: 0, 1: 1, 2: 2}
    assert ([block.shape for block in store.blocks], store.tail_size) == ([(3, 3)], 0)
    assert flat(store.blocks[0]) == pytest.approx(
        [value for number in range(3) for value in values(number)], abs=TOLERANCE
    )


# Five rows held three ways: all in the tail, all in one block, and in two blocks with a
# tail of one.
@pytest.mark.parametrize(
    "tail_threshold", [8, 5, 2], ids=["a tail", "one block", "blocks and a tail"]
)
def test_compaction_that_keeps_the_first_rows_where_they_are_discards_the_last_ones(
    tail_threshold: int,
) -> None:
    store = store_of(5, tail_threshold=tail_threshold)

    renumbered = store.compact([0, 1])

    assert renumbered == {0: 0, 1: 1}
    assert len(store) == 2
    # The one block has a line for each row kept, and none for a row discarded.
    assert ([block.shape for block in store.blocks], store.tail_size) == ([(2, 3)], 0)
    assert flat(store.blocks[0]) == pytest.approx([*values(0), *values(1)], abs=TOLERANCE)
    assert store.norms().shape == (2,)


def test_compaction_asked_to_keep_a_dead_row_is_rejected() -> None:
    store = store_of(3)
    store.drop(1)

    with pytest.raises(ValueError, match="1"):
        store.compact([0, 1, 2])


def test_compaction_asked_to_keep_a_row_twice_is_rejected() -> None:
    store = store_of(3)

    with pytest.raises(ValueError, match="2"):
        store.compact([0, 2, 2])


@pytest.mark.parametrize("row", [-1, 3])
def test_compaction_asked_to_keep_a_row_the_store_does_not_hold_is_rejected(row: int) -> None:
    store = store_of(3)

    with pytest.raises(IndexError):
        store.compact([0, row])


def fail_evaluation(monkeypatch: pytest.MonkeyPatch, error: type[BaseException]) -> None:
    """Make MLX raise `error` when it is asked to work values out, until the patch is undone."""

    def refuse(*arrays: object) -> None:
        raise error("stand-in for a failure while values are worked out")

    monkeypatch.setattr(mx, "eval", refuse)


# What is raised out of the evaluation: an error of MLX's, or the user's Ctrl-C.
every_failure = pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])

# The rows dropped first and the rows then kept: one compaction that moves rows, and one
# that keeps every row where it is and only joins the blocks and the tail.
every_rebuild = pytest.mark.parametrize(
    ("dropped", "kept"),
    [([1], [4, 0, 3, 2]), ([], [0, 1, 2, 3, 4])],
    ids=["rows moved", "rows joined"],
)


@every_failure
@every_rebuild
def test_compaction_whose_evaluation_fails_leaves_the_store_as_it_was(
    dropped: list[int],
    kept: list[int],
    error: type[BaseException],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Rows 0 to 3 are in two blocks and row 4 is in the tail.
    store = store_of(5)
    for row in dropped:
        store.drop(row)
    parts = store.parts()

    with monkeypatch.context() as patch:
        fail_evaluation(patch, error)
        with pytest.raises(error):
            store.compact(kept)

    assert len(store) == 5
    assert store.live_count == 5 - len(dropped)
    assert ([len(block) for block in store.blocks], store.tail_size) == ([2, 2], 1)
    # Every row is still in the very array that held it.
    assert all(now is before for now, before in zip(store.parts(), parts, strict=True))
    for row in range(5):
        assert to_list(store.vector(row), float) == pytest.approx(values(row), abs=TOLERANCE)
    assert store.live().tolist() == [row not in dropped for row in range(5)]


@every_failure
def test_compaction_whose_evaluation_fails_leaves_the_lengths_as_they_were(
    error: type[BaseException], monkeypatch: pytest.MonkeyPatch
) -> None:
    store = measured_store()
    store.drop(1)

    with monkeypatch.context() as patch:
        fail_evaluation(patch, error)
        with pytest.raises(error):
            store.compact([4, 0, 3, 2])

    assert to_list(store.norms(), float) == pytest.approx(LENGTHS, abs=TOLERANCE)


@every_failure
def test_store_can_be_compacted_after_a_compaction_whose_evaluation_failed(
    error: type[BaseException], monkeypatch: pytest.MonkeyPatch
) -> None:
    store = measured_store()
    store.drop(1)
    with monkeypatch.context() as patch:
        fail_evaluation(patch, error)
        with pytest.raises(error):
            store.compact([4, 0, 3, 2])

    renumbered = store.compact([4, 0, 3, 2])

    assert renumbered == {4: 0, 0: 1, 3: 2, 2: 3}
    assert ([block.shape for block in store.blocks], store.tail_size) == ([(4, 3)], 0)
    assert (len(store), store.live_count) == (4, 4)
    for line, number in enumerate([4, 0, 3, 2]):
        assert to_list(store.blocks[0][line], float) == pytest.approx(
            MEASURED[number], abs=TOLERANCE
        )
    assert to_list(store.norms(), float) == pytest.approx([13.0, 5.0, 10.0, 3.0], abs=TOLERANCE)


def test_store_asks_to_be_compacted_when_more_than_half_its_rows_are_dead() -> None:
    store = store_of(5)

    for row in (0, 2, 4):
        store.drop(row)

    assert store.needs_compaction


def test_store_does_not_ask_to_be_compacted_when_exactly_half_its_rows_are_dead() -> None:
    store = store_of(4)

    for row in (0, 2):
        store.drop(row)

    assert not store.needs_compaction


def test_empty_store_does_not_ask_to_be_compacted() -> None:
    assert not VectorStore(3).needs_compaction


def test_store_stops_asking_to_be_compacted_once_it_has_been() -> None:
    store = store_of(5)
    for row in (0, 2, 4):
        store.drop(row)

    store.compact([1, 3])

    assert not store.needs_compaction


def test_store_keeps_the_length_of_the_vector_in_each_row() -> None:
    store = measured_store()

    lengths = store.norms()

    assert lengths.dtype == mx.float32
    assert to_list(lengths, float) == pytest.approx(LENGTHS, abs=TOLERANCE)


def test_dropped_row_keeps_its_length() -> None:
    store = measured_store()

    store.drop(1)
    store.drop(4)

    assert to_list(store.norms(), float) == pytest.approx(LENGTHS, abs=TOLERANCE)


def test_lengths_follow_their_rows_through_compaction() -> None:
    store = measured_store()
    store.drop(1)

    store.compact([4, 0, 3, 2])

    assert to_list(store.norms(), float) == pytest.approx([13.0, 5.0, 10.0, 3.0], abs=TOLERANCE)


def test_empty_store_has_no_lengths() -> None:
    lengths = VectorStore(3).norms()

    assert lengths.dtype == mx.float32
    assert lengths.shape == (0,)


def test_store_tells_whether_each_row_is_live_as_one_array_in_row_order() -> None:
    # Rows 0 to 3 are in two blocks and row 4 is in the tail.
    store = store_of(5)
    store.drop(1)
    store.drop(4)

    flags = store.live()

    assert flags.dtype == mx.bool_
    assert flags.tolist() == [True, False, True, True, False]


def test_live_flags_read_before_a_drop_are_not_changed_by_it() -> None:
    store = store_of(3)
    flags = store.live()

    store.drop(1)

    assert flags.tolist() == [True, True, True]


def test_empty_store_has_no_live_flags() -> None:
    flags = VectorStore(3).live()

    assert flags.dtype == mx.bool_
    assert flags.shape == (0,)


def chunked_store(count: int, tail_threshold: int = 8) -> VectorStore:
    """Return a store of test vectors 0 to `count - 1` whose tail is kept in chunks of two."""
    store = VectorStore(3, tail_threshold=tail_threshold, tail_chunk=2)
    for number in range(count):
        store.add(vector(number))
    return store


def flat(array: mx.array) -> list[float]:
    """Return every value of `array`, line after line."""
    return to_list(array.flatten(), float)


def test_tail_size_counts_the_rows_that_are_not_in_a_block_yet() -> None:
    store = chunked_store(7, tail_threshold=4)
    assert (len(store.blocks), store.tail_size) == (1, 3)


def test_parts_are_the_blocks_then_the_chunks_then_the_loose_vectors_in_row_order() -> None:
    store = chunked_store(7, tail_threshold=4)
    parts = store.parts()
    assert [part.shape for part in parts] == [(4, 3), (2, 3), (1, 3)]
    assert flat(mx.concatenate(parts)) == pytest.approx(
        [value for number in range(7) for value in values(number)], abs=TOLERANCE
    )


def test_empty_store_has_no_parts() -> None:
    assert VectorStore(3).parts() == []


def test_full_chunk_of_the_tail_is_not_rebuilt_by_later_adds() -> None:
    store = chunked_store(2)
    chunk = store.parts()[0]
    snapshots = []
    for number in range(2, 5):
        store.add(vector(number))
        snapshots.append(store.parts()[0])
    assert chunk.shape == (2, 3)
    assert all(first is chunk for first in snapshots)


def test_loose_vectors_are_stacked_once_while_nothing_is_added() -> None:
    store = chunked_store(3)
    assert store.parts()[-1] is store.parts()[-1]


def test_loose_vectors_are_stacked_again_after_an_add() -> None:
    store = chunked_store(3)
    before = store.parts()[-1]
    store.add(vector(3))
    store.add(vector(4))
    assert flat(store.parts()[-1]) == pytest.approx(values(4), abs=TOLERANCE)
    assert before.shape == (1, 3)


def test_vectors_read_back_from_a_chunk_and_from_the_loose_vectors() -> None:
    store = chunked_store(5)
    for row in range(5):
        assert to_list(store.vector(row), float) == pytest.approx(values(row), abs=TOLERANCE)


def test_lengths_cover_the_chunks_and_the_loose_vectors() -> None:
    store = VectorStore(3, tail_threshold=8, tail_chunk=2)
    for measured in MEASURED:
        store.add(mx.array(measured))
    assert to_list(store.norms(), float) == pytest.approx(LENGTHS, abs=TOLERANCE)


@pytest.mark.parametrize(
    "tail_threshold", [4, 5], ids=["whole chunks", "chunks and a loose vector"]
)
def test_tail_kept_in_chunks_becomes_one_block_with_its_rows_in_order(tail_threshold: int) -> None:
    store = chunked_store(tail_threshold, tail_threshold=tail_threshold)
    assert ([block.shape for block in store.blocks], store.tail_size) == ([(tail_threshold, 3)], 0)
    assert flat(store.blocks[0]) == pytest.approx(
        [value for number in range(tail_threshold) for value in values(number)], abs=TOLERANCE
    )


def test_lengths_follow_a_tail_kept_in_chunks_into_its_block() -> None:
    store = VectorStore(3, tail_threshold=5, tail_chunk=2)
    for measured in MEASURED:
        store.add(mx.array(measured))
    assert len(store.blocks) == 1
    assert to_list(store.norms(), float) == pytest.approx(LENGTHS, abs=TOLERANCE)


def test_compaction_keeps_rows_from_the_chunks_and_the_loose_vectors() -> None:
    store = chunked_store(5)
    store.drop(1)
    store.compact([4, 0, 3, 2])
    assert (len(store.blocks), store.tail_size) == (1, 0)
    assert flat(store.blocks[0]) == pytest.approx(
        [value for number in [4, 0, 3, 2] for value in values(number)], abs=TOLERANCE
    )


def test_tail_chunk_defaults_to_256() -> None:
    store = VectorStore(1)
    for number in range(257):
        store.add(mx.array([float(number)]))
    assert [part.shape for part in store.parts()] == [(256, 1), (1, 1)]


# An add waits for the device when its vector completes a chunk or turns the tail into a
# block. Each case is a store one vector short of that: its tail threshold, its chunk size and
# how many vectors it holds.
about_to_wait = pytest.mark.parametrize(
    ("tail_threshold", "tail_chunk", "held"),
    [(8192, 256, 255), (5, 2, 4), (4, 2, 3), (2, 256, 5)],
    ids=[
        "the 256th vector completes a chunk",
        "chunks and a loose vector become a block",
        "the last chunk completes the tail",
        "loose vectors become a third block",
    ],
)


def store_about_to_wait(tail_threshold: int, tail_chunk: int, held: int) -> VectorStore:
    """Return a store of test vectors 0 to `held - 1`, of which row 1 has been dropped."""
    store = VectorStore(3, tail_threshold=tail_threshold, tail_chunk=tail_chunk)
    for number in range(held):
        store.add(vector(number))
    store.drop(1)
    return store


def add_interrupted(store: VectorStore, new: mx.array, monkeypatch: pytest.MonkeyPatch) -> None:
    """Add `new` to `store`, with an interrupt raised out of the work the add has MLX do.

    The work is carried out first, and the interrupt is raised when it is done. MLX works as
    usual again once this returns.
    """
    carry_out = mx.eval

    def interrupted(*arrays: mx.array) -> None:
        carry_out(*arrays)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(mx, "eval", interrupted)
        with pytest.raises(KeyboardInterrupt):
            store.add(new)


def check_same(store: VectorStore, other: VectorStore) -> None:
    """Check that two stores hold the same rows, laid out and answering in the same way."""
    assert (len(store), store.live_count, store.tail_size) == (
        len(other),
        other.live_count,
        other.tail_size,
    )
    assert [block.shape for block in store.blocks] == [block.shape for block in other.blocks]
    assert [part.shape for part in store.parts()] == [part.shape for part in other.parts()]
    assert flat(mx.concatenate(store.parts())) == pytest.approx(
        flat(mx.concatenate(other.parts())), abs=TOLERANCE
    )
    for row in range(len(other)):
        assert to_list(store.vector(row), float) == pytest.approx(
            to_list(other.vector(row), float), abs=TOLERANCE
        )
    assert to_list(store.norms(), float) == pytest.approx(
        to_list(other.norms(), float), abs=TOLERANCE
    )
    assert store.live().tolist() == other.live().tolist()
    found, expected = search(store, 0, None), search(other, 0, None)
    assert [row for row, _ in found] == [row for row, _ in expected]
    assert [score for _, score in found] == pytest.approx(
        [score for _, score in expected], abs=TOLERANCE
    )


@about_to_wait
def test_add_interrupted_while_the_device_works_leaves_the_store_as_it_was(
    tail_threshold: int, tail_chunk: int, held: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = store_about_to_wait(tail_threshold, tail_chunk, held)

    add_interrupted(store, vector(held), monkeypatch)

    check_same(store, store_about_to_wait(tail_threshold, tail_chunk, held))


@about_to_wait
def test_vector_whose_add_was_interrupted_can_be_added_again(
    tail_threshold: int, tail_chunk: int, held: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = store_about_to_wait(tail_threshold, tail_chunk, held)
    add_interrupted(store, vector(held), monkeypatch)

    row = store.add(vector(held))

    never_interrupted = store_about_to_wait(tail_threshold, tail_chunk, held)
    never_interrupted.add(vector(held))
    assert row == held
    check_same(store, never_interrupted)


def lines(count: int) -> mx.array:
    """Return test vectors 0 to `count - 1` as one array, a vector per line."""
    return mx.array([values(number) for number in range(count)])


def test_store_started_from_an_array_has_each_line_under_the_row_of_its_number() -> None:
    store = VectorStore.from_block(lines(4))
    assert len(store) == 4
    for row in range(4):
        assert to_list(store.vector(row), float) == pytest.approx(values(row), abs=TOLERANCE)


def test_store_started_from_an_array_holds_that_array_as_its_one_block() -> None:
    array = lines(4)
    store = VectorStore.from_block(array)
    assert (len(store.blocks), store.tail_size) == (1, 0)
    assert store.blocks[0] is array


def test_store_started_from_an_array_takes_its_dimension_from_the_lines() -> None:
    assert VectorStore.from_block(mx.zeros((2, 5))).dimension == 5


def test_every_row_of_a_store_started_from_an_array_is_live() -> None:
    store = VectorStore.from_block(lines(4))
    assert store.live_count == 4
    assert store.live().tolist() == [True, True, True, True]


def test_store_started_from_an_array_keeps_the_length_of_each_line() -> None:
    store = VectorStore.from_block(mx.array(MEASURED))
    assert to_list(store.norms(), float) == pytest.approx(LENGTHS, abs=TOLERANCE)


def test_vector_added_to_a_store_started_from_an_array_gets_the_row_after_its_lines() -> None:
    store = VectorStore.from_block(lines(4))
    row = store.add(vector(9))
    assert row == 4
    assert to_list(store.vector(4), float) == pytest.approx(values(9), abs=TOLERANCE)
    assert to_list(store.vector(3), float) == pytest.approx(values(3), abs=TOLERANCE)


def test_row_of_a_store_started_from_an_array_can_be_dropped() -> None:
    store = VectorStore.from_block(lines(4))
    store.drop(2)
    assert store.live().tolist() == [True, True, False, True]


def test_starting_a_store_from_an_array_does_not_work_out_its_values(
    is_evaluated: IsEvaluated,
) -> None:
    # The array is a computation that nothing has asked the values of.
    array = lines(4) * 1.0
    VectorStore.from_block(array)
    assert not is_evaluated(array)


def test_store_started_from_an_array_without_lines_is_empty_and_has_its_dimension() -> None:
    store = VectorStore.from_block(mx.zeros((0, 3)))
    assert (len(store), len(store.blocks), store.tail_size) == (0, 0, 0)
    assert store.dimension == 3


def test_store_started_from_an_array_without_lines_takes_vectors_from_row_zero() -> None:
    store = VectorStore.from_block(mx.zeros((0, 3)))
    assert store.add(vector(1)) == 0
    assert to_list(store.vector(0), float) == pytest.approx(values(1), abs=TOLERANCE)


@pytest.mark.parametrize("shape", [(3,), (2, 3, 1)], ids=["one vector", "three dimensions"])
def test_array_that_is_not_one_vector_per_line_cannot_start_a_store(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="one vector per line"):
        VectorStore.from_block(mx.zeros(shape))


def lazy_vector(number: int) -> mx.array:
    """Return test vector `number` as a computation that MLX has not carried out yet."""
    return vector(number) * 1.0


def test_chunk_of_the_tail_is_worked_out_as_soon_as_it_is_full(is_evaluated: IsEvaluated) -> None:
    store = VectorStore(3, tail_threshold=8, tail_chunk=2)
    store.add(lazy_vector(0))
    store.add(lazy_vector(1))
    assert is_evaluated(store.parts()[0])


def test_block_is_worked_out_as_soon_as_the_tail_is_full(is_evaluated: IsEvaluated) -> None:
    store = VectorStore(3, tail_threshold=2)
    store.add(lazy_vector(0))
    store.add(lazy_vector(1))
    assert is_evaluated(store.blocks[0])


def test_block_built_from_chunks_is_worked_out_as_soon_as_the_tail_is_full(
    is_evaluated: IsEvaluated,
) -> None:
    store = VectorStore(3, tail_threshold=4, tail_chunk=2)
    for number in range(4):
        store.add(lazy_vector(number))
    assert is_evaluated(store.blocks[0])


def test_add_that_fills_neither_a_chunk_nor_the_tail_works_nothing_out(
    is_evaluated: IsEvaluated,
) -> None:
    store = VectorStore(3, tail_threshold=8, tail_chunk=4)
    given = [lazy_vector(number) for number in range(3)]
    for one in given:
        store.add(one)
    assert not any(is_evaluated(one) for one in given)

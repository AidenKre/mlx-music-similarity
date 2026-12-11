"""Where vectors are kept: a row for each one, held in blocks that are built once."""

from bisect import bisect_right
from collections.abc import Sequence
from typing import Self

import mlx.core as mx

from mlx_music_similarity._mlx import uint8_from_bytes


class VectorStore:
    """Vectors of one dimension, each under the row it was given when it was added.

    Rows count up from zero. New vectors gather in a tail; each time the tail is full it
    becomes a block, one array with a vector per line. A block is never changed or rebuilt
    by an add, so the cost of adding a vector does not grow with the number already stored.

    The tail is kept in chunks: each time enough loose vectors have gathered they are
    stacked into a chunk, which is not rebuilt either. So a search, which reads every row,
    has fewer loose vectors to stack than a chunk holds, however long the tail is.

    A row that is no longer wanted is dropped: it is marked dead and its vector stays where
    it is. Dead rows are only cleared out by `compact`, which is also the only thing that
    gives a vector another row.

    An add waits for the device only when it fills a chunk or the tail: the chunk or the
    block is then worked out at once, with its lengths, so that the single vectors it was
    made from are let go. `compact` and `work_out_block_norms` wait too. A loose vector is
    kept as it was given.
    """

    def __init__(self, dimension: int, tail_threshold: int = 8192, tail_chunk: int = 256) -> None:
        """Start with no vectors.

        Args:
            dimension: How many values every vector has.
            tail_threshold: How many vectors the tail holds before it becomes a block.
            tail_chunk: How many loose vectors of the tail are stacked into one chunk.
        """
        self._dimension = dimension
        self._tail_threshold = tail_threshold
        self._tail_chunk = tail_chunk
        self._blocks: list[mx.array] = []
        # The row of each block's first vector, for finding the block that holds a row.
        self._block_starts: list[int] = []
        # The lengths of each block's vectors, as one array for each block.
        self._block_norms: list[mx.array] = []
        # The tail: its full chunks with their lengths, then the vectors not yet in a chunk.
        self._chunks: list[mx.array] = []
        self._chunk_norms: list[mx.array] = []
        self._loose: list[mx.array] = []
        # The loose vectors stacked, with their lengths, kept until the next add.
        self._stacked_loose: tuple[mx.array, mx.array] | None = None
        self._rows = 0
        # One byte for each row: 1 while it is live, 0 once it is dead. Bytes, so that a row
        # is dropped by writing one of them and all the flags can be read out in one copy.
        self._live = bytearray()
        self._dead = 0

    @classmethod
    def from_block(cls, block: mx.array) -> Self:
        """Start a store from vectors that are one array already, as when a file is loaded.

        Line 0 of the array gets row 0, and so on. The array is kept as the store's one
        block: it is not copied or evaluated, and nothing is done once per vector. An
        array without lines gives a store without rows or blocks.

        Args:
            block: A float32 array with one vector per line. How many values a line has
                is the dimension of the store.

        Raises:
            ValueError: If `block` is not two-dimensional.
        """
        if block.ndim != 2:
            raise ValueError(
                f"a block has one vector per line, but this array has the shape {block.shape}"
            )
        count, dimension = block.shape
        store = cls(dimension)
        if count:
            store._rows = count
            store._live = bytearray(b"\x01") * count
            store._append_block(block, _norms(block))
        return store

    def __len__(self) -> int:
        """Count the rows, in the blocks and the tail together."""
        return self._rows

    @property
    def dimension(self) -> int:
        """How many values every vector here has."""
        return self._dimension

    @property
    def blocks(self) -> Sequence[mx.array]:
        """The blocks, oldest first: each a float32 array with one vector per line."""
        return self._blocks

    @property
    def tail_size(self) -> int:
        """How many rows are in the tail, not yet in a block."""
        return len(self._chunks) * self._tail_chunk + len(self._loose)

    @property
    def live_count(self) -> int:
        """How many rows have not been dropped."""
        return self._rows - self._dead

    @property
    def needs_compaction(self) -> bool:
        """Whether more than half the rows are dead, so that `compact` is due."""
        return 2 * self._dead > self._rows

    def add(self, vector: mx.array) -> int:
        """Store a vector under the next row, and return that row.

        When an error is raised, or the work that MLX does for a full chunk or a full tail
        is interrupted, the store is left as it was, and the vector can be added again.

        Args:
            vector: A float32 array of `dimension` values. It is kept as given, not copied.

        Raises:
            ValueError: If `vector` is not one-dimensional with `dimension` values.
        """
        if vector.shape != (self._dimension,):
            raise ValueError(
                f"a vector here has {self._dimension} values, "
                f"but this array has the shape {vector.shape}"
            )
        fills_chunk = len(self._loose) + 1 == self._tail_chunk
        fills_tail = self.tail_size + 1 == self._tail_threshold
        if fills_chunk or fills_tail:
            # Working out the chunk or the block that this vector completes is where an add
            # waits for the device, so where an error or an interrupt shows. It comes before
            # anything of the store is changed: a row counted first would be left behind
            # by it, live and outside every chunk.
            full = mx.stack([*self._loose, vector])
            norms = _norms(full)
            if fills_tail:
                full = _joined([*self._chunks, full])
                norms = _joined([*self._chunk_norms, norms])
            _work_out(full, norms)
        row = self._rows
        self._live.append(1)
        self._rows += 1
        self._stacked_loose = None
        if fills_tail:
            self._clear_tail()
            self._append_block(full, norms)
        elif fills_chunk:
            self._chunks.append(full)
            self._chunk_norms.append(norms)
            self._loose.clear()
        else:
            self._loose.append(vector)
        return row

    def vector(self, row: int) -> mx.array:
        """Return the vector stored under `row`.

        Raises:
            IndexError: If no vector has been stored under `row`.
        """
        self._require_row(row)
        in_tail = row - (self._rows - self.tail_size)
        if in_tail >= 0:
            chunk, line = divmod(in_tail, self._tail_chunk)
            if chunk < len(self._chunks):
                return self._chunks[chunk][line]
            return self._loose[line]
        block = bisect_right(self._block_starts, row) - 1
        return self._blocks[block][row - self._block_starts[block]]

    def parts(self) -> list[mx.array]:
        """Return every vector, as arrays with one vector per line that follow on in row order.

        These are the blocks, then the chunks of the tail, then the loose vectors stacked.
        The loose vectors are stacked once and that array is kept until a vector is added.
        """
        return [*self._blocks, *self._tail_parts()[0]]

    def norms(self) -> mx.array:
        """Return the length of the vector in every row, as one float32 array in row order.

        Dead rows are included, since they still hold their vectors.
        """
        parts = [*self._block_norms, *self._tail_parts()[1]]
        return mx.concatenate(parts) if parts else mx.zeros((0,))

    def live(self) -> mx.array:
        """Return whether each row is live, as one bool array in row order.

        The array shows the rows as they are now: a later drop does not reach it.
        """
        return uint8_from_bytes(self._live) != 0

    def is_live(self, row: int) -> bool:
        """Return whether `row` has not been dropped.

        Raises:
            IndexError: If the store has no such row.
        """
        self._require_row(row)
        return bool(self._live[row])

    def drop(self, row: int) -> None:
        """Mark `row` dead. Its vector stays in place, and every row keeps its number.

        Dropping a row that is already dead changes nothing.

        Raises:
            IndexError: If the store has no such row.
        """
        self._require_row(row)
        if self._live[row]:
            self._live[row] = 0
            self._dead += 1

    def compact(self, rows: Sequence[int]) -> dict[int, int]:
        """Rebuild the store as one block holding only the given rows, in the given order.

        The rows are renumbered from zero in that order. Every other row is discarded,
        whether it was dead or live, and the tail is left empty.

        The new block is worked out before this returns, so the memory of the old blocks
        is given back here and not when the store is next searched. When every row is kept
        under the number it has, the blocks are only joined, and a store that is one block
        already is left as it is.

        When an error is raised, whether it is one listed below or one that comes out of
        working the new block out, the store is left as it was.

        Args:
            rows: The live rows to keep, each named once.

        Returns:
            The new row of each row kept, by its old row.

        Raises:
            IndexError: If the store has no such row as one of `rows`.
            ValueError: If one of `rows` is dead, or is named more than once.
        """
        renumbered: dict[int, int] = {}
        in_place = True
        for new, old in enumerate(rows):
            self._require_row(old)
            if not self._live[old]:
                raise ValueError(f"row {old} is dead, so it cannot be kept")
            if old in renumbered:
                raise ValueError(f"row {old} is named more than once")
            renumbered[old] = new
            in_place = in_place and old == new
        # Whether every row is kept under the number it has, so that no row has to move.
        in_place = in_place and len(renumbered) == self._rows
        if in_place and len(self._blocks) == 1 and not self.tail_size:
            return renumbered
        # Everything the rebuilt store holds is made first, and no field is changed until it
        # all exists. So an error or an interruption that comes out of the evaluation finds
        # the store as it was, with every row still under the number its owner knows.
        blocks: list[mx.array] = []
        starts: list[int] = []
        norms: list[mx.array] = []
        if renumbered:
            # A store that is one block already needs no joining, which would copy it.
            stored = _joined(self.parts())
            # Picking rows out copies them once more than joining does, so it is left out
            # when the joined rows are already the ones wanted, in the order wanted.
            block = stored if in_place else mx.take(stored, mx.array(list(rows)), axis=0)
            # Left lazy, the new block would keep every old block in memory until something
            # asked for its values. The row lengths stay lazy here: working them out in the
            # same step would need their scratch memory while the old blocks are still held.
            # They are worked out by `work_out_block_norms`, which is for the caller to ask
            # for once this has returned and the old blocks have been let go.
            mx.eval(block)
            blocks, starts, norms = [block], [0], [_norms(block)]
        kept = len(renumbered)
        live = bytearray(b"\x01") * kept
        # From here on there are only assignments, so the change is not left half made.
        self._blocks = blocks
        self._block_starts = starts
        self._block_norms = norms
        self._chunks = []
        self._chunk_norms = []
        self._loose = []
        self._stacked_loose = None
        self._rows = kept
        self._live = live
        self._dead = 0
        return renumbered

    def work_out_block_norms(self) -> None:
        """Work out the lengths of the vectors in the blocks, so that none is left to be computed.

        MLX can only carry a computation out on the thread that set it up. A compaction
        leaves the lengths of its block as a computation, and a search needs their values.
        So this is to be called after a compaction, on the thread that compacted: what the
        compaction left can then be searched from any thread. Nothing else is changed, and
        an interruption here leaves the lengths as they were, still to be worked out.
        """
        mx.eval(self._block_norms)

    def _append_block(self, block: mx.array, norms: mx.array) -> None:
        """Add `block` as the newest block, holding the last of the rows counted so far.

        `norms` holds the length of each of its vectors.
        """
        self._block_starts.append(self._rows - len(block))
        self._blocks.append(block)
        self._block_norms.append(norms)

    def _tail_parts(self) -> tuple[list[mx.array], list[mx.array]]:
        """Return the arrays that hold the tail, in row order, and the lengths that go with each."""
        arrays = list(self._chunks)
        norms = list(self._chunk_norms)
        if self._loose:
            if self._stacked_loose is None:
                stacked = mx.stack(self._loose)
                self._stacked_loose = (stacked, _norms(stacked))
            arrays.append(self._stacked_loose[0])
            norms.append(self._stacked_loose[1])
        return arrays, norms

    def _clear_tail(self) -> None:
        """Leave the tail empty."""
        self._chunks.clear()
        self._chunk_norms.clear()
        self._loose.clear()
        self._stacked_loose = None

    def _require_row(self, row: int) -> None:
        """Raise `IndexError` unless a vector has been stored under `row`."""
        if not 0 <= row < self._rows:
            raise IndexError(f"there is no row {row} among {self._rows} rows")


def _work_out(vectors: mx.array, norms: mx.array) -> None:
    """Have MLX carry out the stacking of a chunk or a block, and its lengths, now.

    While a stacking is only a computation to come, every array that goes into it is kept
    alive behind it. Each vector given to a store is an array of its own, and MLX can hold
    only so many arrays at once (499,000 on an Apple M4 Pro), far fewer than a store has to
    take. Carried out, the stacking is one array and the ones it was made from are let go.
    """
    mx.eval(vectors, norms)


def _joined(parts: list[mx.array]) -> mx.array:
    """Return the arrays in `parts` as one, end to end. A single array is returned as it is."""
    return parts[0] if len(parts) == 1 else mx.concatenate(parts)


def _norms(vectors: mx.array) -> mx.array:
    """Return the length of each line of `vectors`, an array with one vector per line."""
    return mx.linalg.norm(vectors, axis=1)

"""Computing the items of many tracks in batches, and getting each result back to its track."""

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import NamedTuple

import mlx.core as mx

from mlx_music_similarity._mlx import to_list
from mlx_music_similarity.methods._base import Method


class Flaw(Enum):
    """What makes a vector one that cannot be used. The value says it in words.

    A vector has at most one of these: a value that is not finite is not zero either.
    """

    # At least one value is a NaN or an infinity.
    NOT_FINITE = "holds a value that is not finite"
    # No value is anything but zero, which is also so for a vector that has no values.
    ALL_ZERO = "holds nothing but zeros"


class Finished[T](NamedTuple):
    """A track whose items have all been computed, with its vector.

    Attributes:
        track: Whatever the caller knows the track by, as it was added.
        vector: The vector of the track, which holds its values.
        flaw: What is wrong with the vector, or None if it can be used.
    """

    track: T
    vector: mx.array
    flaw: Flaw | None


@dataclass
class _Unfinished[T]:
    """A track that still has items to compute.

    Attributes:
        track: Whatever the caller knows the track by.
        items: All the items of the track, as they were given. The array is kept whole
            until the last of them is computed: a part cut from an array shares its memory,
            so letting go of the computed items would mean copying the others.
        computed: How many of the items, from the first one on, have been in a batch.
        results: The results for those items, in order: one array from each batch that
            held some of them. Every one of these arrays holds its values.
    """

    track: T
    items: mx.array
    computed: int = 0
    results: list[mx.array] = field(default_factory=list)

    @property
    def waiting(self) -> int:
        """How many items of the track have not been in a batch yet."""
        return self.items.shape[0] - self.computed


class Batcher[T]:
    """Computes the items of tracks in batches, and gives each track its vector.

    A batch is filled without regard to where one track ends and the next begins: it can hold
    the last items of one track, all the items of others, and the first items of one more.
    Items are computed in the order their tracks were added, and each result goes back to the
    track its item came from. A track gets its vector from the batch that computes its last
    item. A vector that cannot be used is given like any other, with what is wrong with it:
    what becomes of its track is for the caller to decide.

    The batcher does not look at what a track is known by, which may be anything, and it has
    no threads: it does its work on the thread that calls it.

    Whoever uses one adds tracks for as long as `needs_items` says so and then runs a batch.
    When there are no more tracks to add, running a batch without having as many items as it
    takes gives the last batch, which is as large as what is left.
    """

    def __init__(self, method: Method, batch_size: int, files: Path | None = None) -> None:
        """Make a batcher with no tracks.

        Args:
            method: The method whose compute step is given every batch, and whose combine
                step makes every vector.
            batch_size: How many items a full batch holds, which has to be at least 1. The
                size the method declares is not looked at.
            files: The folder that holds the files of the method, which the compute step is
                given with every batch. Left out, the compute step is given None and finds
                the folder itself.
        """
        self._method = method
        self._batch_size = batch_size
        self._files = files
        # The tracks that still have items to compute, in the order they were added. Only the
        # first of them can have had some of its items computed already.
        self._tracks: deque[_Unfinished[T]] = deque()
        # How many items those tracks have between them that have not been in a batch.
        self._waiting = 0

    @property
    def needs_items(self) -> bool:
        """Whether fewer items are waiting to be computed than fill a batch."""
        return self._waiting < self._batch_size

    def add(self, track: T, items: mx.array) -> None:
        """Take in a track, to have its items computed after those of the tracks before it.

        Nothing is computed here.

        Args:
            track: Whatever the caller knows the track by. It is handed back with the vector.
            items: The items of the track, one after another along the first axis. There has
                to be at least one, and the array should hold its values already.
        """
        self._tracks.append(_Unfinished(track, items))
        self._waiting += items.shape[0]

    def run_batch(self) -> list[Finished[T]]:
        """Compute one batch of the waiting items, and make the vectors of the tracks it ends.

        The batch is full if enough items are waiting and holds all of them if not. The
        method's compute step is called once, and its combine step once for each track that
        the batch finishes. Then MLX is asked, once, to work out those vectors, whether each
        of them can be used, and the results that a track cut off by the end of the batch
        has to keep. So nothing from this batch is still to be worked out when the next one
        starts, and the items of this batch are not held on to through their results.

        Returns:
            The tracks that the batch finished, in the order they were added, each with its
            vector, which holds its values, and with what is wrong with that vector, or None
            if it can be used. The list is empty if the batch finished no track. If no items
            were waiting, nothing is computed and the list is empty.
        """
        size = min(self._batch_size, self._waiting)
        if size == 0:
            return []
        # The tracks the batch takes items from, oldest first, each with how many it takes.
        shares: list[tuple[_Unfinished[T], int]] = []
        room = size
        for unfinished in self._tracks:
            if room == 0:
                break
            count = min(room, unfinished.waiting)
            shares.append((unfinished, count))
            room -= count
        batch = _joined(
            [
                unfinished.items[unfinished.computed : unfinished.computed + count]
                for unfinished, count in shares
            ]
        )
        results = self._method.compute(batch, self._files)
        self._waiting -= size

        completed: list[tuple[T, mx.array]] = []
        # For each of those vectors, in the same order, what `_check` makes of it.
        checks: list[mx.array] = []
        # The results of a track that the end of the batch cuts off, which can only be the
        # last track in it.
        kept: list[mx.array] = []
        stop = 0
        for unfinished, count in shares:
            start, stop = stop, stop + count
            unfinished.results.append(results[start:stop])
            unfinished.computed += count
            if unfinished.waiting == 0:
                # Every track before this one in the batch ended in it too, so this is the
                # oldest track left.
                self._tracks.popleft()
                vector = self._method.combine(_joined(unfinished.results))
                completed.append((unfinished.track, vector))
                checks.append(_check(vector))
            else:
                kept.append(unfinished.results[-1])
        # The checks are worked out here with everything else, so that reading them below
        # asks nothing more of MLX.
        mx.eval([vector for _, vector in completed], kept, checks)
        return [
            Finished(track, vector, _flaw(check))
            for (track, vector), check in zip(completed, checks, strict=True)
        ]


def _check(vector: mx.array) -> mx.array:
    """Return two true-or-false values about `vector`, as one array that is not worked out yet.

    The first says whether every value of the vector is finite, and the second whether any
    of them is other than zero.
    """
    return mx.stack([mx.isfinite(vector).all(), (vector != 0).any()])


def _flaw(check: mx.array) -> Flaw | None:
    """Return what is wrong with the vector that `check` was made from, or None if nothing is.

    Args:
        check: What `_check` returned for the vector, holding its values already, so that
            nothing is worked out here.
    """
    finite, nonzero = to_list(check, bool)
    if not finite:
        return Flaw.NOT_FINITE
    return None if nonzero else Flaw.ALL_ZERO


def _joined(parts: list[mx.array]) -> mx.array:
    """Return the arrays in `parts` as one, end to end. A single array is returned as it is."""
    return parts[0] if len(parts) == 1 else mx.concatenate(parts)

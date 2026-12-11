"""Exact search: how alike one stored vector and every other are, by the angle between them."""

import math
from collections.abc import Iterable

import mlx.core as mx

from mlx_music_similarity._mlx import to_list
from mlx_music_similarity.index._store import VectorStore

# The score given to a row that must not be returned. It is below every cosine.
_EXCLUDED = -math.inf


def search(store: VectorStore, row: int, k: int | None) -> list[tuple[int, float]]:
    """Return the live rows whose vectors are most like the one in `row`, best first.

    A row's score is the cosine of the angle between its vector and the query's: 1 when they
    point the same way, 0 at a right angle, -1 when they are opposite. Every row is scored;
    nothing is approximated. Dead rows and `row` itself are never returned.

    The scores are one MLX computation over all the blocks and the tail, and it is evaluated
    once, whatever `k` is.

    Args:
        store: The vectors to search.
        row: The row holding the query vector.
        k: How many rows are wanted, at least 1, or `None` for every row that can be returned.

    Returns:
        Each row found, paired with its score, from the highest score to the lowest; rows
        with equal scores are in row order. With a `k`, these are the `k` best rows and every
        other row that scores the same as the last of them, so there can be more than `k`:
        which of the tied rows to keep is left to the caller. If fewer than `k` rows can be
        returned, they are all returned.

    Raises:
        IndexError: If the store has no such row as `row`.
    """
    scores = _scores(store, row)
    if k is None or k >= len(store):
        mx.eval(scores)
        return _best_first(enumerate(to_list(scores, float)))
    # The k best rows and the best of the rest, in no particular order. The one extra row
    # shows whether a tie runs across the cut.
    head = mx.argpartition(-scores, kth=k)[: k + 1]
    head_scores = scores[head]
    mx.eval(head, head_scores, scores)
    found = _best_first(zip(to_list(head, int), to_list(head_scores, float), strict=True))
    if len(found) <= k or found[k][1] < found[k - 1][1]:
        return found[:k]
    # A tie across the cut can take in any number of rows, so every score is looked at.
    # They have their values already, so reading them is no second evaluation.
    kth_score = found[k - 1][1]
    return _best_first(
        (row, score) for row, score in enumerate(to_list(scores, float)) if score >= kth_score
    )


def _scores(store: VectorStore, row: int) -> mx.array:
    """Return the score of every row against the vector in `row`, as one lazy float32 array.

    A row that must not be returned, because it is dead or is `row` itself, scores
    `_EXCLUDED`.
    """
    query = store.vector(row)
    products = [part @ query for part in store.parts()]
    lengths = store.norms()
    cosines = mx.concatenate(products) / (lengths * lengths[row])
    returnable = store.live() & (mx.arange(len(store)) != row)
    return mx.where(returnable, cosines, _EXCLUDED)


def _best_first(scored: Iterable[tuple[int, float]]) -> list[tuple[int, float]]:
    """Return the pairs of a row and its score from the highest score to the lowest.

    Pairs with equal scores are put in row order, and a row scoring `_EXCLUDED` is left out.
    """
    found = [(row, score) for row, score in scored if score > _EXCLUDED]
    found.sort(key=lambda pair: (-pair[1], pair[0]))
    return found

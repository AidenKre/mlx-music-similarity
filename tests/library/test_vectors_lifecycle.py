"""What becomes of a track's vector when the track is removed or pointed at another file.

Nothing public can analyse a track yet, so the tests give tracks their vectors through the
library's internal method for that. Every test runs inside a temporary folder, so the paths
here are written relative to it.

Whether the vector store was compacted cannot be seen from outside the library. The tests
that need to know read the library's private store and count its rows, dead ones included.
"""

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest

from mlx_music_similarity import DuplicatePathError, Library, Match, NotAnalyzedError
from mlx_music_similarity.index._store import VectorStore
from mlx_music_similarity.library._tracks import TrackState

# A score is worked out in float32, whose rounding is more than ten times finer than this.
TOLERANCE = 1e-6

# The query vector, whose length is 5, and vectors named for where they point beside it. Each
# has a whole-number length, so its score with the query is a ratio of small whole numbers:
# the sum of the products of their values, over the product of their lengths.
QUERY = [3.0, 4.0, 0.0]
SAME = [6.0, 8.0, 0.0]  # 50 / (5 * 10) = 1
NEAR = [4.0, 3.0, 0.0]  # 24 / (5 * 5) = 0.96
SKEW = [0.0, 4.0, 3.0]  # 16 / (5 * 5) = 0.64
FAR = [3.0, 0.0, 4.0]  # 9 / (5 * 5) = 0.36
ACROSS = [0.0, 0.0, 2.0]  # 0 / (5 * 2) = 0
OPPOSITE = [-3.0, -4.0, 0.0]  # -25 / (5 * 5) = -1


@pytest.fixture(autouse=True)
def music(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Work in a folder that holds two files and a folder. There is no `missing.flac` in it."""
    for name in ["moved.flac", "other.flac"]:
        (tmp_path / name).touch()
    (tmp_path / "albums").mkdir()
    monkeypatch.chdir(tmp_path)


def library_of(keys: Iterable[str | int]) -> Library:
    """Return a library with a pending track for each key, in the order given.

    Each track gets a file of its own, made here: `0.flac` for the first, and so on.
    """
    library = Library()
    for number, key in enumerate(keys):
        path = Path(f"{number}.flac")
        path.touch()
        library.add_track(path, key=key)
    return library


def attach(library: Library, vectors: Mapping[str | int, list[float]]) -> None:
    """Stand in for analysis: give each track named its vector, in the order of `vectors`."""
    for key, vector in vectors.items():
        library._attach_vector(key, mx.array(vector))


def keys_of(matches: list[Match]) -> list[str | int]:
    """Return the keys of the matches, in the order they were returned."""
    return [match.key for match in matches]


def check_matches(matches: list[Match], keys: list[str | int], scores: list[float]) -> None:
    """Check that the matches are for these keys, in this order, with these scores."""
    assert keys_of(matches) == keys
    assert [match.score for match in matches] == pytest.approx(scores, abs=TOLERANCE)


def stored_rows(library: Library) -> int:
    """Count the rows of the library's vector store, the dead ones too.

    The count only goes down when the store is compacted.
    """
    store = library._store
    assert store is not None
    return len(store)


def check_bookkeeping(library: Library) -> None:
    """Check that the tracks and the vector store agree on which track has which row.

    A track has a row exactly when it is analysed. Its row is live and leads back to it,
    and no other row is live or leads to a track.
    """
    store = library._store
    assert store is not None
    table = library._tracks
    held: list[int] = []
    for track in table:
        if track.row is None:
            assert track.state is TrackState.PENDING
        else:
            assert track.state is TrackState.ANALYSED
            assert table.by_row(track.row) is track
            held.append(track.row)
    # The table lists the rows it can find a track by, so a row left behind would show here.
    assert table.rows() == held
    assert sorted(held) == [row for row in range(len(store)) if store.is_live(row)]


@pytest.fixture
def lib() -> Library:
    """A library of six tracks: "far", "query", "same", "waiting", 7 and "near", in that order.

    All but "waiting" have a vector, named after the key; that of 7 is SKEW. The vectors were
    attached in another order than the tracks were added in. The file of "far" is `0.flac`.
    Asked about "query", the library answers "same", "near", 7 and "far", with the scores
    1, 0.96, 0.64 and 0.36.
    """
    library = library_of(["far", "query", "same", "waiting", 7, "near"])
    attach(library, {"near": NEAR, "query": QUERY, 7: SKEW, "far": FAR, "same": SAME})
    return library


# Removing a track.


@pytest.mark.parametrize("asked", ["query", "same", 7, "far"])
def test_removed_track_is_in_no_results(lib: Library, asked: str | int) -> None:
    lib.remove("near")
    assert "near" not in keys_of(lib.similar(asked))


def test_removing_a_track_leaves_the_other_matches_and_their_scores(lib: Library) -> None:
    lib.remove("near")
    check_matches(lib.similar("query"), ["same", 7, "far"], [1.0, 0.64, 0.36])


def test_removed_analysed_track_is_not_pending(lib: Library) -> None:
    lib.remove("near")
    assert list(lib.pending()) == ["waiting"]


def test_removing_a_pending_track_leaves_the_results_as_they_were(lib: Library) -> None:
    lib.remove("waiting")
    check_matches(lib.similar("query"), ["same", "near", 7, "far"], [1.0, 0.96, 0.64, 0.36])


def test_track_added_under_the_key_of_a_removed_track_starts_without_its_vector(
    lib: Library,
) -> None:
    lib.remove("near")
    lib.add_track("moved.flac", key="near")
    assert list(lib.pending()) == ["waiting", "near"]
    assert keys_of(lib.similar("query")) == ["same", 7, "far"]
    with pytest.raises(NotAnalyzedError):
        lib.similar("near")


def test_track_added_under_the_key_of_a_removed_track_can_be_given_a_vector(lib: Library) -> None:
    lib.remove("near")
    lib.add_track("moved.flac", key="near")
    attach(lib, {"near": OPPOSITE})
    check_matches(lib.similar("query"), ["same", 7, "far", "near"], [1.0, 0.64, 0.36, -1.0])


def test_removing_an_unknown_key_leaves_the_results_as_they_were(lib: Library) -> None:
    with pytest.raises(KeyError):
        lib.remove("absent")
    check_matches(lib.similar("query"), ["same", "near", 7, "far"], [1.0, 0.96, 0.64, 0.36])


def test_tracks_and_store_agree_after_a_removal(lib: Library) -> None:
    lib.remove("near")
    check_bookkeeping(lib)


# Pointing one track at a file.


def test_set_path_makes_an_analysed_track_pending(lib: Library) -> None:
    lib.set_path("near", "moved.flac")
    assert list(lib.pending()) == ["waiting", "near"]


@pytest.mark.parametrize("asked", ["query", "same", 7, "far"])
def test_track_made_pending_by_set_path_is_in_no_results(lib: Library, asked: str | int) -> None:
    lib.set_path("near", "moved.flac")
    assert "near" not in keys_of(lib.similar(asked))


def test_set_path_leaves_the_other_matches_and_their_scores(lib: Library) -> None:
    lib.set_path("near", "moved.flac")
    check_matches(lib.similar("query"), ["same", 7, "far"], [1.0, 0.64, 0.36])


def test_set_path_to_the_path_a_track_already_has_makes_it_pending(lib: Library) -> None:
    lib.set_path("near", lib.get_path("near"))
    assert list(lib.pending()) == ["waiting", "near"]


def test_set_path_to_the_path_a_track_already_has_drops_its_vector(lib: Library) -> None:
    lib.set_path("near", lib.get_path("near"))
    check_matches(lib.similar("query"), ["same", 7, "far"], [1.0, 0.64, 0.36])


def test_track_made_pending_by_set_path_cannot_be_asked_about(lib: Library) -> None:
    lib.set_path("near", "moved.flac")
    with pytest.raises(NotAnalyzedError):
        lib.similar("near")


def test_track_made_pending_by_set_path_can_be_given_a_new_vector(lib: Library) -> None:
    lib.set_path("near", "moved.flac")
    attach(lib, {"near": OPPOSITE})
    assert list(lib.pending()) == ["waiting"]
    check_matches(lib.similar("query"), ["same", 7, "far", "near"], [1.0, 0.64, 0.36, -1.0])


def test_set_path_keeping_the_analysis_keeps_the_track_analysed(lib: Library) -> None:
    lib.set_path("near", "moved.flac", keep_analysis=True)
    assert list(lib.pending()) == ["waiting"]


def test_set_path_keeping_the_analysis_keeps_the_vector(lib: Library) -> None:
    lib.set_path("near", "moved.flac", keep_analysis=True)
    check_matches(lib.similar("query"), ["same", "near", 7, "far"], [1.0, 0.96, 0.64, 0.36])


def test_track_moved_keeping_its_analysis_can_be_asked_about(lib: Library) -> None:
    lib.set_path("near", "moved.flac", keep_analysis=True)
    # NEAR against QUERY and against SAME is 0.96, and the two tracks come in library order.
    # Against SKEW it is 12 / 25, and against FAR the same.
    check_matches(lib.similar("near"), ["query", "same", "far", 7], [0.96, 0.96, 0.48, 0.48])


# The file of "far" is `0.flac`. The last case has a usable path and a flag of a wrong type.
@pytest.mark.parametrize(
    ("path", "keep_analysis", "error"),
    [
        ("0.flac", False, DuplicatePathError),
        ("missing.flac", False, FileNotFoundError),
        ("albums", False, IsADirectoryError),
        ("moved.flac", 0, TypeError),
    ],
    ids=["file of another track", "no file", "folder", "flag of a wrong type"],
)
def test_rejected_set_path_leaves_the_vector_and_the_state_of_its_track(
    lib: Library, path: str, keep_analysis: Any, error: type[Exception]
) -> None:
    with pytest.raises(error):
        lib.set_path("near", path, keep_analysis=keep_analysis)
    assert list(lib.pending()) == ["waiting"]
    check_matches(lib.similar("query"), ["same", "near", 7, "far"], [1.0, 0.96, 0.64, 0.36])


def test_set_path_to_an_unreadable_file_leaves_the_vector_and_the_state_of_its_track(
    lib: Library, make_every_file_unreadable: Callable[[], None]
) -> None:
    make_every_file_unreadable()
    with pytest.raises(PermissionError):
        lib.set_path("near", "moved.flac")
    assert list(lib.pending()) == ["waiting"]
    check_matches(lib.similar("query"), ["same", "near", 7, "far"], [1.0, 0.96, 0.64, 0.36])


def test_set_path_for_an_unknown_key_leaves_the_results_as_they_were(lib: Library) -> None:
    with pytest.raises(KeyError):
        lib.set_path("absent", "moved.flac")
    assert list(lib.pending()) == ["waiting"]
    check_matches(lib.similar("query"), ["same", "near", 7, "far"], [1.0, 0.96, 0.64, 0.36])


def test_tracks_and_store_agree_after_a_path_change(lib: Library) -> None:
    lib.set_path("near", "moved.flac")
    check_bookkeeping(lib)


# Pointing many tracks at files in one call.


def test_set_paths_makes_every_track_it_updates_pending(lib: Library) -> None:
    lib.set_paths({"near": "moved.flac", 7: "other.flac"})
    assert list(lib.pending()) == ["waiting", 7, "near"]


def test_set_paths_drops_the_vector_of_every_track_it_updates(lib: Library) -> None:
    lib.set_paths({"near": "moved.flac", 7: "other.flac"})
    check_matches(lib.similar("query"), ["same", "far"], [1.0, 0.36])


def test_set_paths_drops_the_vectors_of_tracks_that_swap_their_paths(lib: Library) -> None:
    lib.set_paths({"near": lib.get_path(7), 7: lib.get_path("near")})
    check_matches(lib.similar("query"), ["same", "far"], [1.0, 0.36])


def test_set_paths_drops_the_vector_of_a_track_given_the_path_it_already_has(lib: Library) -> None:
    lib.set_paths({"near": lib.get_path("near")})
    assert list(lib.pending()) == ["waiting", "near"]
    check_matches(lib.similar("query"), ["same", 7, "far"], [1.0, 0.64, 0.36])


def test_track_made_pending_by_set_paths_can_be_given_a_new_vector(lib: Library) -> None:
    lib.set_paths({"near": "moved.flac", 7: "other.flac"})
    attach(lib, {7: OPPOSITE})
    check_matches(lib.similar("query"), ["same", "far", 7], [1.0, 0.36, -1.0])


def test_set_paths_keeping_the_analysis_keeps_every_track_analysed(lib: Library) -> None:
    lib.set_paths({"near": "moved.flac", 7: "other.flac"}, keep_analysis=True)
    assert list(lib.pending()) == ["waiting"]


def test_set_paths_keeping_the_analysis_keeps_every_vector(lib: Library) -> None:
    lib.set_paths({"near": "moved.flac", 7: "other.flac"}, keep_analysis=True)
    check_matches(lib.similar("query"), ["same", "near", 7, "far"], [1.0, 0.96, 0.64, 0.36])


def test_swap_keeping_the_analysis_leaves_each_vector_with_its_track(lib: Library) -> None:
    lib.set_paths({"near": lib.get_path(7), 7: lib.get_path("near")}, keep_analysis=True)
    check_matches(lib.similar("query"), ["same", "near", 7, "far"], [1.0, 0.96, 0.64, 0.36])


# The update of 7 fails each time, and that of "near" is made. The file of "far" is `0.flac`.
@pytest.mark.parametrize(
    ("path", "error"),
    [
        ("missing.flac", FileNotFoundError),
        ("albums", IsADirectoryError),
        ("0.flac", DuplicatePathError),
    ],
    ids=["no file", "folder", "file of another track"],
)
def test_failed_update_in_set_paths_leaves_the_vector_and_the_state_of_its_track(
    lib: Library, path: str, error: type[Exception]
) -> None:
    report = lib.set_paths({7: path, "near": "moved.flac"})
    assert isinstance(report.failed[7], error)
    assert list(lib.pending()) == ["waiting", "near"]
    check_matches(lib.similar("query"), ["same", 7, "far"], [1.0, 0.64, 0.36])


def test_unknown_key_in_set_paths_leaves_the_vectors_of_the_other_tracks(lib: Library) -> None:
    report = lib.set_paths({"absent": "other.flac", "near": "moved.flac"})
    assert isinstance(report.failed["absent"], KeyError)
    assert list(lib.pending()) == ["waiting", "near"]
    check_matches(lib.similar("query"), ["same", 7, "far"], [1.0, 0.64, 0.36])


def test_malformed_set_paths_call_leaves_the_results_as_they_were(lib: Library) -> None:
    keep_analysis: Any = 0
    with pytest.raises(TypeError):
        lib.set_paths({"near": "moved.flac"}, keep_analysis=keep_analysis)
    assert list(lib.pending()) == ["waiting"]
    check_matches(lib.similar("query"), ["same", "near", 7, "far"], [1.0, 0.96, 0.64, 0.36])


def test_tracks_and_store_agree_after_path_changes_of_which_one_failed(lib: Library) -> None:
    lib.set_paths({7: "missing.flac", "near": "moved.flac", "far": "other.flac"})
    check_bookkeeping(lib)


# Compaction. The store is compacted once more than half its rows are dead.

EXTRAS: list[str | int] = ["x1", "x2", "x3", "x4", "x5"]


@pytest.fixture(params=[None, 2], ids=["one tail", "blocks of two"])
def crowd(request: pytest.FixtureRequest) -> Library:
    """A library of ten tracks, nine of them with a vector, so that dropping five compacts.

    The tracks are "near", "x1", "query", "x2", "x3", 7, "waiting", "same", "x4" and "x5",
    in that order. All but "waiting" have a vector. The four that the tests keep have theirs
    in rows that run against the order of the tracks, so a compaction moves every one.

    The library is built twice. Once its store is the one it makes itself, where so few
    vectors all stay in the tail. Once it is handed a store whose tail holds two vectors, so
    that the nine are four blocks and a tail of one.
    """
    library = library_of(["near", "x1", "query", "x2", "x3", 7, "waiting", "same", "x4", "x5"])
    if request.param is not None:
        library._store = VectorStore(len(QUERY), tail_threshold=request.param)
    attach(
        library,
        {
            "x1": ACROSS,
            "same": SAME,
            "x2": OPPOSITE,
            7: SKEW,
            "x3": FAR,
            "query": QUERY,
            "x4": NEAR,
            "near": NEAR,
            "x5": SAME,
        },
    )
    return library


def remove_each(library: Library, keys: list[str | int]) -> None:
    """Remove the tracks one at a time."""
    for key in keys:
        library.remove(key)


def repoint_each(library: Library, keys: list[str | int]) -> None:
    """Make the tracks pending one at a time, by giving each the path it already has."""
    for key in keys:
        library.set_path(key, library.get_path(key))


def repoint_together(library: Library, keys: list[str | int]) -> None:
    """Make the tracks pending in one call, by giving each the path it already has."""
    library.set_paths({key: library.get_path(key) for key in keys})


# The three ways a vector is dropped.
every_drop = pytest.mark.parametrize(
    "drop",
    [remove_each, repoint_each, repoint_together],
    ids=["remove", "set_path", "set_paths"],
)

Drop = Callable[[Library, list[str | int]], None]


@every_drop
def test_store_keeps_its_dead_rows_while_no_more_than_half_are_dead(
    crowd: Library, drop: Drop
) -> None:
    drop(crowd, EXTRAS[:4])
    assert stored_rows(crowd) == 9


@every_drop
def test_results_are_right_while_the_store_holds_dead_rows(crowd: Library, drop: Drop) -> None:
    drop(crowd, EXTRAS[:4])
    # "same" and "x5" have the same score, and come in library order.
    check_matches(crowd.similar("query"), ["same", "x5", "near", 7], [1.0, 1.0, 0.96, 0.64])


@every_drop
def test_store_is_compacted_once_more_than_half_its_rows_are_dead(
    crowd: Library, drop: Drop
) -> None:
    drop(crowd, EXTRAS)
    assert stored_rows(crowd) == 4


@every_drop
def test_compaction_puts_the_rows_in_the_order_of_their_tracks(crowd: Library, drop: Drop) -> None:
    drop(crowd, EXTRAS)
    # The table lists the rows in the order of the tracks they belong to.
    assert crowd._tracks.rows() == [0, 1, 2, 3]


@every_drop
def test_results_are_right_after_a_compaction(crowd: Library, drop: Drop) -> None:
    drop(crowd, EXTRAS)
    check_matches(crowd.similar("query"), ["same", "near", 7], [1.0, 0.96, 0.64])


@every_drop
def test_every_track_that_kept_its_vector_can_be_asked_about_after_a_compaction(
    crowd: Library, drop: Drop
) -> None:
    drop(crowd, EXTRAS)
    # NEAR against QUERY and against SAME is 0.96, and against SKEW it is 12 / 25.
    check_matches(crowd.similar("near"), ["query", "same", 7], [0.96, 0.96, 0.48])
    check_matches(crowd.similar("same"), ["query", "near", 7], [1.0, 0.96, 0.64])
    # SKEW against QUERY and against SAME is 0.64.
    check_matches(crowd.similar(7), ["query", "same", "near"], [0.64, 0.64, 0.48])


# The store is the library's own, where five vectors all stay in the tail, or one in which
# the five are a single block.
@pytest.mark.parametrize("tail_threshold", [None, 5], ids=["one tail", "one block"])
@every_drop
def test_dropping_the_last_vectors_compacts_the_store_to_the_first_ones(
    drop: Drop, tail_threshold: int | None
) -> None:
    library = library_of(["query", "near", "x1", "x2", "x3"])
    if tail_threshold is not None:
        library._store = VectorStore(len(QUERY), tail_threshold=tail_threshold)
    # The vectors are attached in the order of the tracks, so the two that stay are in the
    # rows they will have afterwards, and the compaction has no row to move.
    attach(library, {"query": QUERY, "near": NEAR, "x1": SAME, "x2": SKEW, "x3": FAR})
    drop(library, ["x3", "x2", "x1"])
    assert stored_rows(library) == 2
    check_matches(library.similar("query"), ["near"], [0.96])
    check_matches(library.similar("near"), ["query"], [0.96])
    check_bookkeeping(library)


def test_removals_that_compact_the_store_leave_the_pending_tracks_as_they_were(
    crowd: Library,
) -> None:
    remove_each(crowd, EXTRAS)
    assert list(crowd.pending()) == ["waiting"]


def fail_evaluation(monkeypatch: pytest.MonkeyPatch, error: type[BaseException]) -> None:
    """Make MLX raise `error` when it is asked to work values out, until the patch is undone."""

    def refuse(*arrays: object) -> None:
        raise error("stand-in for a failure while values are worked out")

    monkeypatch.setattr(mx, "eval", refuse)


def drop_while_evaluation_fails(
    library: Library, drop: Drop, keys: list[str | int], error: type[BaseException]
) -> None:
    """Drop the vectors of `keys` while MLX raises `error` out of every evaluation.

    The drop has to raise that error. Afterwards MLX works as usual again.
    """
    with pytest.MonkeyPatch.context() as patch:
        fail_evaluation(patch, error)
        with pytest.raises(error):
            drop(library, keys)


# What is raised out of the evaluation: an error of MLX's, or the user's Ctrl-C.
every_failure = pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])


# In the three tests below, four vectors are dropped first, which is not yet more than half
# of nine. Dropping the fifth compacts the store, and that compaction is the one that fails.
# The track was dropped before the store was rebuilt, so it stays dropped.


@every_failure
@every_drop
def test_tracks_keep_their_own_vectors_when_a_compaction_fails(
    crowd: Library, drop: Drop, error: type[BaseException]
) -> None:
    drop(crowd, EXTRAS[:4])
    drop_while_evaluation_fails(crowd, drop, EXTRAS[4:], error)
    check_matches(crowd.similar("query"), ["same", "near", 7], [1.0, 0.96, 0.64])
    check_matches(crowd.similar("near"), ["query", "same", 7], [0.96, 0.96, 0.48])
    check_matches(crowd.similar("same"), ["query", "near", 7], [1.0, 0.96, 0.64])
    check_matches(crowd.similar(7), ["query", "same", "near"], [0.64, 0.64, 0.48])


@every_failure
@every_drop
def test_tracks_and_store_agree_when_a_compaction_fails(
    crowd: Library, drop: Drop, error: type[BaseException]
) -> None:
    drop(crowd, EXTRAS[:4])
    drop_while_evaluation_fails(crowd, drop, EXTRAS[4:], error)
    check_bookkeeping(crowd)
    # Nothing was cleared out: the nine rows are all still there.
    assert stored_rows(crowd) == 9


@every_failure
@every_drop
def test_store_is_compacted_by_the_next_drop_after_a_compaction_failed(
    crowd: Library, drop: Drop, error: type[BaseException]
) -> None:
    drop(crowd, EXTRAS[:4])
    drop_while_evaluation_fails(crowd, drop, EXTRAS[4:], error)
    drop(crowd, ["near"])
    assert stored_rows(crowd) == 3
    check_matches(crowd.similar("query"), ["same", 7], [1.0, 0.64])
    check_bookkeeping(crowd)


class RowTrap:
    """Stands where a track keeps its row, and interrupts one assignment of a row number.

    Every other reading and assignment goes through to the place it stands in for. Taking a
    track's row away, which assigns `None`, is not counted.
    """

    def __init__(self, slot: Any, at: int) -> None:
        """Stand in for `slot`, and interrupt the `at`-th assignment of a row number."""
        self._slot = slot
        self._left = at

    def __get__(self, track: object, owner: type | None = None) -> Any:
        """Read the row as the place stood in for gives it."""
        return self._slot.__get__(track, owner)

    def __set__(self, track: object, row: int | None) -> None:
        """Assign the row, unless this is the assignment to interrupt."""
        if row is not None:
            self._left -= 1
            if self._left == 0:
                raise KeyboardInterrupt("stand-in for a Ctrl-C while tracks are given rows")
        self._slot.__set__(track, row)


def drop_interrupted_while_rows_are_given(
    library: Library, drop: Drop, keys: list[str | int], at: int
) -> None:
    """Drop the vectors of `keys` while a Ctrl-C arrives at the `at`-th row given to a track.

    The drop has to let that interruption through. Afterwards rows are given as usual again.
    """
    track_type = type(next(iter(library._tracks)))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(track_type, "row", RowTrap(vars(track_type)["row"], at))
        with pytest.raises(KeyboardInterrupt):
            drop(library, keys)


# The compaction in the two tests below keeps four tracks and moves the vector of each. The
# Ctrl-C arrives after the store has been rebuilt, while the tracks are told their new rows:
# before any of them has its new row, or when two of them have theirs.
every_moment = pytest.mark.parametrize("at", [1, 3], ids=["at the first row", "at the third row"])


@every_moment
@every_drop
def test_tracks_keep_their_own_vectors_when_a_compaction_is_interrupted_at_their_new_rows(
    crowd: Library, drop: Drop, at: int
) -> None:
    drop(crowd, EXTRAS[:4])
    drop_interrupted_while_rows_are_given(crowd, drop, EXTRAS[4:], at)
    check_matches(crowd.similar("query"), ["same", "near", 7], [1.0, 0.96, 0.64])
    check_matches(crowd.similar("near"), ["query", "same", 7], [0.96, 0.96, 0.48])
    check_matches(crowd.similar("same"), ["query", "near", 7], [1.0, 0.96, 0.64])
    check_matches(crowd.similar(7), ["query", "same", "near"], [0.64, 0.64, 0.48])


@every_moment
@every_drop
def test_tracks_and_store_agree_when_a_compaction_is_interrupted_at_their_new_rows(
    crowd: Library, drop: Drop, at: int
) -> None:
    drop(crowd, EXTRAS[:4])
    drop_interrupted_while_rows_are_given(crowd, drop, EXTRAS[4:], at)
    check_bookkeeping(crowd)
    # The store was rebuilt before the interruption came, and the tracks went along with it.
    assert stored_rows(crowd) == 4
    assert crowd._tracks.rows() == [0, 1, 2, 3]


@every_drop
def test_compaction_interrupted_while_the_new_rows_are_planned_leaves_the_store_as_it_was(
    crowd: Library, drop: Drop
) -> None:
    def interrupt(table: object, new_rows: object) -> None:
        raise KeyboardInterrupt("stand-in for a Ctrl-C while the new rows are planned")

    drop(crowd, EXTRAS[:4])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(type(crowd._tracks), "plan_rows", interrupt)
        with pytest.raises(KeyboardInterrupt):
            drop(crowd, EXTRAS[4:])
    check_bookkeeping(crowd)
    # The rows are planned before the store is rebuilt, so the nine are all still there.
    assert stored_rows(crowd) == 9
    check_matches(crowd.similar("query"), ["same", "near", 7], [1.0, 0.96, 0.64])


def is_evaluated(array: mx.array) -> bool:
    """Return whether `array` holds its values already, without making MLX work them out."""
    try:
        # MLX only tells the size of the memory behind an array that has been evaluated.
        mx.get_array_buffer_size(array)
    except ValueError:
        return False
    return True


@every_drop
def test_compaction_leaves_no_length_in_the_store_still_to_be_worked_out(
    crowd: Library, drop: Drop
) -> None:
    drop(crowd, EXTRAS)
    store = crowd._store
    assert store is not None
    # MLX can only work a value out on the thread that set the computation up. So a length
    # left as a computation would fail every search made from another thread.
    assert [is_evaluated(lengths) for lengths in store._block_norms] == [True]


@pytest.mark.parametrize("drop", [repoint_each, repoint_together], ids=["set_path", "set_paths"])
def test_path_changes_that_compact_the_store_leave_their_tracks_pending(
    crowd: Library, drop: Drop
) -> None:
    drop(crowd, EXTRAS)
    assert list(crowd.pending()) == ["x1", "x2", "x3", "waiting", "x4", "x5"]


@every_drop
def test_vector_attached_after_a_compaction_is_found_with_its_score(
    crowd: Library, drop: Drop
) -> None:
    drop(crowd, EXTRAS)
    attach(crowd, {"waiting": FAR})
    check_matches(crowd.similar("query"), ["same", "near", 7, "waiting"], [1.0, 0.96, 0.64, 0.36])


@every_drop
def test_track_given_a_vector_after_a_compaction_can_be_asked_about(
    crowd: Library, drop: Drop
) -> None:
    drop(crowd, EXTRAS)
    attach(crowd, {"waiting": FAR})
    # FAR against QUERY and against SAME is 0.36. Against NEAR and against SKEW it is 12 / 25,
    # and those two tracks come in library order.
    check_matches(crowd.similar("waiting"), ["near", 7, "query", "same"], [0.48, 0.48, 0.36, 0.36])


def test_track_made_pending_before_a_compaction_can_be_given_a_new_vector(crowd: Library) -> None:
    repoint_each(crowd, EXTRAS)
    attach(crowd, {"x2": FAR, "x4": ACROSS})
    check_matches(
        crowd.similar("query"), ["same", "near", 7, "x2", "x4"], [1.0, 0.96, 0.64, 0.36, 0.0]
    )


@every_drop
def test_track_removed_after_a_compaction_is_in_no_results(crowd: Library, drop: Drop) -> None:
    drop(crowd, EXTRAS)
    crowd.remove("near")
    check_matches(crowd.similar("query"), ["same", 7], [1.0, 0.64])


@every_drop
def test_set_path_after_a_compaction_drops_the_vector_of_its_track(
    crowd: Library, drop: Drop
) -> None:
    drop(crowd, EXTRAS)
    crowd.set_path(7, "moved.flac")
    check_matches(crowd.similar("query"), ["same", "near"], [1.0, 0.96])


def test_store_is_compacted_again_when_half_its_rows_are_dead_once_more(crowd: Library) -> None:
    remove_each(crowd, EXTRAS)
    attach(crowd, {"waiting": FAR})
    # Five rows now. Two dead ones are not more than half of them, and three are.
    remove_each(crowd, ["near", "same"])
    assert stored_rows(crowd) == 5
    crowd.remove("waiting")
    assert stored_rows(crowd) == 2
    check_matches(crowd.similar("query"), [7], [0.64])


def test_dropping_every_vector_leaves_a_store_that_takes_new_ones(crowd: Library) -> None:
    repoint_together(crowd, ["near", "query", 7, "same", *EXTRAS])
    assert stored_rows(crowd) == 0
    attach(crowd, {"query": QUERY, "near": NEAR})
    check_matches(crowd.similar("query"), ["near"], [0.96])


@every_drop
def test_tracks_and_store_agree_while_the_store_holds_dead_rows(crowd: Library, drop: Drop) -> None:
    drop(crowd, EXTRAS[:4])
    check_bookkeeping(crowd)


@every_drop
def test_tracks_and_store_agree_after_a_compaction(crowd: Library, drop: Drop) -> None:
    drop(crowd, EXTRAS)
    check_bookkeeping(crowd)


@every_drop
def test_tracks_and_store_agree_when_a_vector_is_attached_after_a_compaction(
    crowd: Library, drop: Drop
) -> None:
    drop(crowd, EXTRAS)
    attach(crowd, {"waiting": FAR})
    check_bookkeeping(crowd)

"""Asking a library which tracks are most like one of its tracks.

Nothing public can analyse a track yet, so the tests give tracks their vectors through the
library's internal method for that. Every test runs inside a temporary folder, so the paths
here are written relative to it.
"""

import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest

from mlx_music_similarity import Library, Match, NotAnalyzedError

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
    """Work in an empty folder."""
    monkeypatch.chdir(tmp_path)


def library_of(keys: Iterable[str | int]) -> Library:
    """Return a library with a pending track for each key, in the order given.

    Each track gets a file of its own, made here.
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


def is_evaluated(array: mx.array) -> bool:
    """Return whether `array` holds its values already, without making MLX work them out."""
    try:
        # MLX only tells the size of the memory behind an array that has been evaluated.
        mx.get_array_buffer_size(array)
    except ValueError:
        return False
    return True


@pytest.fixture
def lib() -> Library:
    """A library of six tracks: "far", "query", "same", "waiting", 7 and "near", in that order.

    All but "waiting" have a vector, named after the key; that of 7 is SKEW. The vectors were
    attached in another order than the tracks were added in.
    """
    library = library_of(["far", "query", "same", "waiting", 7, "near"])
    attach(library, {"near": NEAR, "query": QUERY, 7: SKEW, "far": FAR, "same": SAME})
    return library


def test_matches_are_the_other_analysed_tracks_best_first(lib: Library) -> None:
    assert keys_of(lib.similar("query")) == ["same", "near", 7, "far"]


def test_scores_are_the_cosines_of_the_vectors_with_the_query_vector(lib: Library) -> None:
    scores = [match.score for match in lib.similar("query")]
    assert scores == pytest.approx([1.0, 0.96, 0.64, 0.36], abs=TOLERANCE)


def test_query_track_may_have_an_int_key() -> None:
    library = library_of([7, "other"])
    attach(library, {7: QUERY, "other": NEAR})
    assert keys_of(library.similar(7)) == ["other"]


@pytest.mark.parametrize("k", [None, 1, 4, 10])
def test_query_track_is_never_in_the_results(lib: Library, k: int | None) -> None:
    assert "query" not in keys_of(lib.similar("query", k))


@pytest.mark.parametrize("k", [None, 10])
def test_pending_tracks_are_never_in_the_results(lib: Library, k: int | None) -> None:
    assert "waiting" not in keys_of(lib.similar("query", k))


def test_k_limits_the_results_to_the_k_best(lib: Library) -> None:
    assert keys_of(lib.similar("query", k=2)) == ["same", "near"]


def test_k_may_be_given_by_position(lib: Library) -> None:
    assert keys_of(lib.similar("query", 1)) == ["same"]


# Four other tracks are analysed. With the query track, five have a vector.
@pytest.mark.parametrize("k", [4, 5, 6, 100])
def test_fewer_available_tracks_than_k_returns_them_all(lib: Library, k: int) -> None:
    assert keys_of(lib.similar("query", k)) == ["same", "near", 7, "far"]


@pytest.mark.parametrize("k", [None, 1, 3])
def test_no_other_analysed_track_returns_an_empty_list(k: int | None) -> None:
    library = library_of(["only", "waiting"])
    attach(library, {"only": QUERY})
    assert library.similar("only", k) == []


def test_tracks_with_equal_scores_come_out_in_library_order() -> None:
    library = library_of(["b", "query", "a", "c"])
    # The vectors go in against the order of the tracks, so the rows do not give it away.
    attach(library, {"c": NEAR, "a": NEAR, "query": QUERY, "b": NEAR})
    assert keys_of(library.similar("query")) == ["b", "a", "c"]


@pytest.mark.parametrize(
    ("k", "keys"), [(2, ["best", "first"]), (3, ["best", "first", "second"])], ids=["k=2", "k=3"]
)
def test_tie_across_the_cut_keeps_the_tracks_that_come_first_in_library_order(
    k: int, keys: list[str]
) -> None:
    library = library_of(["first", "query", "second", "best", "third"])
    # The vectors go in against the order of the tracks, so the rows do not give it away.
    attach(library, {"third": NEAR, "best": SAME, "second": NEAR, "query": QUERY, "first": NEAR})
    assert keys_of(library.similar("query", k)) == keys


def test_similar_works_when_the_audio_files_are_gone(lib: Library, tmp_path: Path) -> None:
    for file in tmp_path.resolve().glob("*.flac"):
        file.unlink()
    assert keys_of(lib.similar("query")) == ["same", "near", 7, "far"]


@pytest.mark.parametrize(
    "key", [1.5, None, b"query", ("query",)], ids=["float", "None", "bytes", "tuple"]
)
def test_key_of_a_wrong_type_raises_type_error(lib: Library, key: Any) -> None:
    with pytest.raises(TypeError):
        lib.similar(key)


def test_bool_is_not_accepted_as_a_key_even_when_it_equals_the_key_of_a_track() -> None:
    library = library_of([1, "other"])
    attach(library, {1: QUERY, "other": NEAR})
    key: Any = True
    with pytest.raises(TypeError):
        library.similar(key)


# The float 100.0 is more than the number of tracks, so nothing would be cut to that many.
@pytest.mark.parametrize(
    "k", [1.5, 2.0, 100.0, "2", [2]], ids=["float", "whole float", "large float", "str", "list"]
)
def test_k_of_a_wrong_type_raises_type_error(lib: Library, k: Any) -> None:
    with pytest.raises(TypeError):
        lib.similar("query", k)


def test_bool_is_not_accepted_as_k(lib: Library) -> None:
    k: Any = True
    with pytest.raises(TypeError):
        lib.similar("query", k)


@pytest.mark.parametrize("k", [0, -1])
def test_k_below_one_raises_value_error(lib: Library, k: int) -> None:
    with pytest.raises(ValueError, match="k"):
        lib.similar("query", k)


@pytest.mark.parametrize("key", ["absent", 8], ids=["str", "int"])
def test_unknown_key_raises_key_error(lib: Library, key: str | int) -> None:
    with pytest.raises(KeyError):
        lib.similar(key)


def test_unknown_key_raises_key_error_while_no_track_is_analysed() -> None:
    library = library_of(["waiting"])
    with pytest.raises(KeyError):
        library.similar("absent")


def test_pending_query_track_raises_not_analyzed_error(lib: Library) -> None:
    with pytest.raises(NotAnalyzedError):
        lib.similar("waiting")


def test_pending_query_track_raises_not_analyzed_error_while_no_track_is_analysed() -> None:
    library = library_of(["waiting"])
    with pytest.raises(NotAnalyzedError):
        library.similar("waiting")


# The problems are looked for in a fixed order: the types, then the size of k, then whether
# the key is known, then whether its track is analysed. None of the errors is a kind of
# another, so each case tells which problem was found first.
@pytest.mark.parametrize(
    ("key", "k", "error"),
    [
        (1.5, 0, TypeError),
        ("absent", 1.5, TypeError),
        ("waiting", 1.5, TypeError),
        ("absent", 0, ValueError),
        ("waiting", 0, ValueError),
    ],
    ids=[
        "key type before k below one",
        "k type before unknown key",
        "k type before pending track",
        "k below one before unknown key",
        "k below one before pending track",
    ],
)
def test_problem_that_is_looked_for_first_is_the_one_raised(
    lib: Library, key: Any, k: Any, error: type[Exception]
) -> None:
    with pytest.raises(error):
        lib.similar(key, k)


def test_every_result_is_a_match(lib: Library) -> None:
    assert all(isinstance(match, Match) for match in lib.similar("query"))


def test_match_has_the_key_and_the_score_of_its_track(lib: Library) -> None:
    best = lib.similar("query", k=1)[0]
    assert best.key == "same"
    assert best.score == pytest.approx(1.0, abs=TOLERANCE)


def test_match_is_not_a_tuple(lib: Library) -> None:
    best = lib.similar("query", k=1)[0]
    assert not isinstance(best, tuple)


@pytest.mark.parametrize("name", ["key", "score"])
def test_match_attribute_cannot_be_reassigned(lib: Library, name: str) -> None:
    best = lib.similar("query", k=1)[0]
    with pytest.raises(AttributeError):
        setattr(best, name, None)


@pytest.mark.parametrize("name", ["key", "score"])
def test_match_attribute_cannot_be_deleted(lib: Library, name: str) -> None:
    best = lib.similar("query", k=1)[0]
    with pytest.raises(AttributeError):
        delattr(best, name)


def test_match_cannot_be_given_a_new_attribute(lib: Library) -> None:
    best = lib.similar("query", k=1)[0]
    name = "extra"
    with pytest.raises(AttributeError):
        setattr(best, name, None)


def test_scores_are_finite_python_floats() -> None:
    library = library_of(["query", "same", "across", "opposite"])
    attach(library, {"query": QUERY, "same": SAME, "across": ACROSS, "opposite": OPPOSITE})
    scores = [match.score for match in library.similar("query")]
    assert len(scores) == 3
    assert all(type(score) is float for score in scores)
    assert all(math.isfinite(score) for score in scores)


def test_attaching_a_vector_marks_its_track_analysed() -> None:
    library = library_of(["a", "b"])
    attach(library, {"a": QUERY})
    assert list(library.pending()) == ["b"]


def test_attaching_a_vector_does_not_make_mlx_work_it_out() -> None:
    library = library_of(["a"])
    vector = mx.array(QUERY) * 2
    library._attach_vector("a", vector)
    assert not is_evaluated(vector)


def test_attaching_a_vector_to_an_unknown_key_raises_key_error() -> None:
    library = library_of(["a"])
    with pytest.raises(KeyError):
        attach(library, {"b": QUERY})


def test_attaching_a_second_vector_to_a_track_raises_value_error() -> None:
    library = library_of(["query", "other"])
    attach(library, {"query": QUERY, "other": NEAR})
    with pytest.raises(ValueError, match="vector"):
        attach(library, {"other": SAME})


def test_refused_second_vector_leaves_the_results_as_they_were() -> None:
    library = library_of(["query", "other"])
    attach(library, {"query": QUERY, "other": NEAR})
    with pytest.raises(ValueError, match="vector"):
        attach(library, {"other": SAME})
    found = library.similar("query")
    assert keys_of(found) == ["other"]
    assert found[0].score == pytest.approx(0.96, abs=TOLERANCE)
    assert keys_of(library.similar("other")) == ["query"]


def test_vector_of_another_length_than_the_first_raises_value_error() -> None:
    library = library_of(["a", "b"])
    attach(library, {"a": QUERY})
    with pytest.raises(ValueError, match="shape"):
        attach(library, {"b": [3.0, 4.0]})


def test_refused_vector_leaves_its_track_pending() -> None:
    library = library_of(["a", "b"])
    attach(library, {"a": QUERY})
    with pytest.raises(ValueError, match="shape"):
        attach(library, {"b": [3.0, 4.0]})
    assert list(library.pending()) == ["b"]
    assert library.similar("a") == []


def test_first_vector_that_is_not_one_dimensional_raises_value_error() -> None:
    library = library_of(["a"])
    with pytest.raises(ValueError, match="shape"):
        library._attach_vector("a", mx.array([QUERY, NEAR]))


def test_refused_first_vector_does_not_fix_the_length_of_the_vectors() -> None:
    library = library_of(["a", "b"])
    with pytest.raises(ValueError, match="shape"):
        library._attach_vector("a", mx.array([QUERY, NEAR]))
    attach(library, {"a": QUERY, "b": NEAR})
    assert keys_of(library.similar("a")) == ["b"]

"""Analysing every track of a library again, with the method it has or with another.

No test here decodes anything, starts a program or needs a model. What decodes a track is a
stand-in that gives each file the samples a test chose for it, ffmpeg counts as installed
unless a test says it is missing, and the methods are stand-ins too. Every test runs inside a
temporary folder, so the paths here are written relative to it.

The stand-in method cuts the samples of a track into slices of three, doubles every value and
gives the track the mean of its slices. Every track here has one slice, so its vector is twice
its samples, and a batch holds one item. So with one worker the tracks are computed one batch
each, in library order, and a track has its vector before the batch of the next is computed.
"""

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest

from mlx_music_similarity import (
    AnalysisError,
    AudioDecodeError,
    Library,
    Match,
    MissingDependencyError,
    NotAnalyzedError,
)
from mlx_music_similarity.methods._base import DEFAULT_METHOD_NAME, Method

# The types of the helpers that the conftest files hand out.
type FakeMethod = Callable[..., Method]
type BeforeStep = Callable[[str, Callable[[mx.array], object]], None]
type RegisterMethod = Callable[[str, Callable[[], Method]], None]
type PutFfmpegAt = Callable[[str | None], None]
type DecodeAs = Callable[[Mapping[str, list[float] | Exception]], list[Path]]
type LibraryOf = Callable[[Iterable[str | int]], Library]
type Attach = Callable[[Library, Mapping[str | int, list[float]]], None]
type StoredRows = Callable[[Library], int]
type CheckMatches = Callable[[list[Match], list[str | int], list[float]], None]
type CheckBookkeeping = Callable[[Library], None]

# What the files of the tracks "a", "b" and "c" hold when the library is first analysed, and
# what they hold afterwards. `library_of` names the files `0.flac`, `1.flac` and `2.flac`.
#
# The old vectors are a = 3, 4, 0 and b = 4, 3, 0 and c = 3, 0, 4, and the new ones are
# a' = 0, 3, 4 and b' = 0, 4, 3 and c' = 4, 0, 3. Each has the length 5, so the score of two of
# them is the sum of the products of their values, over 25. Asked about "a", a library
# answers with these scores, which tell apart every mix of old and new vectors a run of one
# worker goes through:
#
#     a  b  c      b 0.96, c 0.36      before the run
#     a' b  c      c 0.64, b 0.36      once "a" has its new vector
#     a' b' c      b 0.96, c 0.64      once "b" has too
#     a' b' c'     b 0.96, c 0.48      after the run
#
# With a' and c' and no vector for "b", the answer is c 0.48 alone. Asked about "b" while
# only "a" has its new vector, the answer is c 0.48, a 0.36.
OLD: dict[str, list[float] | Exception] = {
    "0.flac": [1.5, 2.0, 0.0],
    "1.flac": [2.0, 1.5, 0.0],
    "2.flac": [1.5, 0.0, 2.0],
}
NEW: dict[str, list[float] | Exception] = {
    "0.flac": [0.0, 1.5, 2.0],
    "1.flac": [0.0, 2.0, 1.5],
    "2.flac": [2.0, 0.0, 1.5],
}

# The same files with a new one for "b" that cannot be decoded.
NEW_WITHOUT_B: dict[str, list[float] | Exception] = {
    **NEW,
    "1.flac": AudioDecodeError("1.flac could not be decoded"),
}

# How a method can differ from the method the library was analysed with, as the arguments
# that make such a method. None of them changes the scores above: a scale below zero turns
# every vector round, which leaves the score of two of them as it was.
DIFFERENCES = pytest.mark.parametrize(
    "difference",
    [{"name": "other"}, {"scale": -2.0}, {"version": 2}],
    ids=["another name", "another setting", "another version"],
)

# What cuts an analysis short on the thread that asked for it: an error, and what Ctrl-C
# raises there.
STOPPERS = pytest.mark.parametrize("kind", [RuntimeError, KeyboardInterrupt])

# The types of the helpers below.
type BeforeEachBatch = Callable[[Callable[[int], None]], None]
type FailOneAndStop = Callable[[BaseException], None]


@pytest.fixture
def method(fake_method: FakeMethod) -> Method:
    """The method the library of these tests was analysed with, as the top of this file has it."""
    return fake_method(batch_size=1)


@pytest.fixture
def other(fake_method: FakeMethod) -> Method:
    """A method that the library was not analysed with: it has another name, and nothing else."""
    return fake_method(name="other", batch_size=1)


@pytest.fixture
def lib(library_of: LibraryOf, decode_as: DecodeAs, method: Method) -> Library:
    """A library whose tracks "a", "b" and "c" were analysed from OLD, with `method`.

    Their files hold NEW by now, so a track that is analysed again gets its new vector. A test
    that wants a file to fail, or wants to see what was decoded, sets up a stand-in of its own.
    """
    library = library_of(["a", "b", "c"])
    decode_as(OLD)
    library.analyze(method=method)
    decode_as(NEW)
    return library


@pytest.fixture
def before_each_batch(before_step: BeforeStep) -> BeforeEachBatch:
    """Give a function that has something called each time a batch is about to be computed.

    It takes what to call. The call is made on the thread that asked for the analysis, with
    the number of the batch: 1 for the first batch computed after this was set up, and
    counting on from one analysis to the next. What the call raises ends the analysis in
    place of the batch. Every stand-in method is watched, until the test ends.
    """

    def before_each_batch(call: Callable[[int], None]) -> None:
        batches: list[int] = []

        def count(items: mx.array) -> None:
            batches.append(items.shape[0])
            call(len(batches))

        before_step("compute", count)

    return before_each_batch


def raise_at(number: int, error: BaseException) -> Callable[[int], None]:
    """Return what `before_each_batch` is to call so that `error` is raised in place of one batch.

    It is the batch with this number, which comes once, so a later analysis is left alone.
    """

    def stop(batch: int) -> None:
        if batch == number:
            raise error

    return stop


# The same method again.


def test_forced_call_gives_every_analysed_track_its_new_vector(
    lib: Library, check_matches: CheckMatches
) -> None:
    lib.analyze(force=True)
    check_matches(lib.similar("a"), ["b", "c"], [0.96, 0.48])


def test_forced_call_decodes_every_track_in_library_order(
    lib: Library, decode_as: DecodeAs
) -> None:
    decoded = decode_as(NEW)
    lib.analyze(force=True)
    # One worker decodes the tracks in the order it is given them.
    assert [path.name for path in decoded] == ["0.flac", "1.flac", "2.flac"]


def test_forced_call_reports_every_track_in_library_order(lib: Library) -> None:
    report = lib.analyze(force=True)
    assert report.analyzed == ["a", "b", "c"]
    assert report.failed == {}


def test_forced_call_analyses_the_pending_tracks_as_well(lib: Library, decode_as: DecodeAs) -> None:
    Path("3.flac").touch()
    lib.add_track("3.flac", key="d")
    decode_as({**NEW, "3.flac": [1.5, 2.0, 0.0]})
    report = lib.analyze(force=True)
    assert report.analyzed == ["a", "b", "c", "d"]
    assert lib.pending() == {}


def test_forced_call_that_names_the_library_method_gives_every_track_its_new_vector(
    lib: Library, fake_method: FakeMethod, check_matches: CheckMatches
) -> None:
    lib.analyze(force=True, method=fake_method())
    check_matches(lib.similar("a"), ["b", "c"], [0.96, 0.48])


def test_forced_call_without_a_method_uses_the_library_method_and_not_the_package_default(
    lib: Library,
    method: Method,
    fake_method: FakeMethod,
    register_method: RegisterMethod,
    check_matches: CheckMatches,
) -> None:
    # In slices of one sample a vector is one value, and every score would be 1.
    register_method(DEFAULT_METHOD_NAME, lambda: fake_method(name=DEFAULT_METHOD_NAME, length=1))
    lib.analyze(force=True)
    check_matches(lib.similar("a"), ["b", "c"], [0.96, 0.48])
    assert lib.method == method


def test_forced_call_without_a_method_uses_the_package_default_when_the_library_has_no_method(
    library_of: LibraryOf,
    decode_as: DecodeAs,
    fake_method: FakeMethod,
    register_method: RegisterMethod,
) -> None:
    library = library_of(["a", "b", "c"])
    decode_as(NEW)
    register_method(DEFAULT_METHOD_NAME, lambda: fake_method(name=DEFAULT_METHOD_NAME))
    library.analyze(force=True)
    assert library.method == fake_method(name=DEFAULT_METHOD_NAME)


def test_forced_call_with_the_library_method_leaves_the_library_valid(
    lib: Library, check_bookkeeping: CheckBookkeeping
) -> None:
    lib.analyze(force=True)
    check_bookkeeping(lib)


def test_forced_call_on_a_library_without_tracks_gives_an_empty_report_and_looks_for_no_ffmpeg(
    put_ffmpeg_at: PutFfmpegAt,
) -> None:
    put_ffmpeg_at(None)
    report = Library().analyze(force=True)
    assert report.analyzed == []
    assert report.failed == {}


def test_call_with_force_false_analyses_no_track_that_is_analysed(
    lib: Library, decode_as: DecodeAs
) -> None:
    decoded = decode_as(NEW)
    report = lib.analyze(force=False)
    assert report.analyzed == []
    assert decoded == []


# A track keeps its old vector until it has the new one.


def test_track_keeps_its_old_vector_until_its_new_one_is_ready(
    lib: Library, before_each_batch: BeforeEachBatch, check_matches: CheckMatches
) -> None:
    seen: list[list[Match]] = []
    before_each_batch(lambda batch: seen.append(lib.similar("a")))
    lib.analyze(force=True, workers=1)
    assert len(seen) == 3
    check_matches(seen[0], ["b", "c"], [0.96, 0.36])
    check_matches(seen[1], ["c", "b"], [0.64, 0.36])
    check_matches(seen[2], ["b", "c"], [0.96, 0.64])


def test_new_vector_of_the_wrong_length_leaves_the_track_with_its_old_one(
    lib: Library, check_bookkeeping: CheckBookkeeping, check_matches: CheckMatches
) -> None:
    row = lib._tracks.by_key("a").row
    with pytest.raises(ValueError):
        lib._renew_vector("a", mx.array([1.0, 2.0]))
    assert row is not None
    assert lib._tracks.by_key("a").row == row
    check_bookkeeping(lib)
    check_matches(lib.similar("a"), ["b", "c"], [0.96, 0.36])


def test_no_track_is_pending_at_any_point_of_a_forced_run_with_the_library_method(
    lib: Library, before_each_batch: BeforeEachBatch
) -> None:
    seen: list[dict[str | int, Path]] = []
    before_each_batch(lambda batch: seen.append(lib.pending()))
    lib.analyze(force=True, workers=1)
    assert seen == [{}, {}, {}]


def test_library_is_valid_at_every_point_of_a_forced_run_with_the_library_method(
    lib: Library, before_each_batch: BeforeEachBatch, check_bookkeeping: CheckBookkeeping
) -> None:
    checked: list[int] = []

    def check(batch: int) -> None:
        check_bookkeeping(lib)
        checked.append(batch)

    before_each_batch(check)
    lib.analyze(force=True, workers=1)
    assert checked == [1, 2, 3]


def test_forced_run_over_a_store_without_dead_rows_does_not_compact_it(
    lib: Library, stored_rows: StoredRows
) -> None:
    lib.analyze(force=True)
    # Each of the three old rows is dead, beside three new ones. Half is not more than half.
    assert stored_rows(lib) == 6


def test_forced_run_over_a_store_that_is_half_dead_compacts_it_once(
    lib: Library, stored_rows: StoredRows
) -> None:
    lib.analyze(force=True)
    lib.analyze(force=True)
    # The first vector replaced made four rows of seven dead, and the store was rebuilt
    # around its three live rows. The other two each left a dead row: five rows, two dead.
    assert stored_rows(lib) == 5


# A track that fails.


def test_track_that_fails_in_a_forced_run_is_in_failed(lib: Library, decode_as: DecodeAs) -> None:
    decode_as(NEW_WITHOUT_B)
    report = lib.analyze(force=True)
    assert list(report.failed) == ["b"]
    assert report.failed["b"] is NEW_WITHOUT_B["1.flac"]
    assert report.analyzed == ["a", "c"]


def test_track_that_fails_in_a_forced_run_becomes_pending(
    lib: Library, decode_as: DecodeAs, tmp_path: Path
) -> None:
    decode_as(NEW_WITHOUT_B)
    lib.analyze(force=True)
    assert lib.pending() == {"b": tmp_path.resolve() / "1.flac"}


def test_track_that_fails_in_a_forced_run_cannot_be_asked_about(
    lib: Library, decode_as: DecodeAs
) -> None:
    decode_as(NEW_WITHOUT_B)
    lib.analyze(force=True)
    with pytest.raises(NotAnalyzedError):
        lib.similar("b")


def test_track_that_fails_in_a_forced_run_is_found_by_no_search(
    lib: Library, decode_as: DecodeAs, check_matches: CheckMatches
) -> None:
    decode_as(NEW_WITHOUT_B)
    lib.analyze(force=True)
    check_matches(lib.similar("a"), ["c"], [0.48])


def test_track_whose_new_vector_cannot_be_used_loses_its_old_one(
    lib: Library, decode_as: DecodeAs
) -> None:
    # Samples that are all zero give a vector that is all zero.
    decode_as({**NEW, "1.flac": [0.0, 0.0, 0.0]})
    report = lib.analyze(force=True)
    assert isinstance(report.failed["b"], AnalysisError)
    assert list(lib.pending()) == ["b"]


def test_library_is_valid_after_a_forced_run_in_which_a_track_failed(
    lib: Library, decode_as: DecodeAs, check_bookkeeping: CheckBookkeeping
) -> None:
    decode_as(NEW_WITHOUT_B)
    lib.analyze(force=True)
    check_bookkeeping(lib)


def test_library_has_no_method_when_every_track_of_a_forced_run_fails(
    lib: Library, decode_as: DecodeAs
) -> None:
    decode_as({name: AudioDecodeError(f"{name} could not be decoded") for name in NEW})
    lib.analyze(force=True)
    assert list(lib.pending()) == ["a", "b", "c"]
    assert lib.method is None


# Another method.


@DIFFERENCES
def test_forced_call_with_another_method_makes_it_the_library_method(
    lib: Library, fake_method: FakeMethod, difference: dict[str, Any]
) -> None:
    changed = fake_method(**difference)
    lib.analyze(force=True, method=changed)
    assert lib.method == changed


def test_forced_call_with_the_name_of_another_method_makes_it_the_library_method(
    lib: Library, other: Method, register_method: RegisterMethod
) -> None:
    register_method("other", lambda: other)
    lib.analyze(force=True, method="other")
    assert lib.method == other


def test_forced_call_with_another_method_analyses_every_track(lib: Library, other: Method) -> None:
    report = lib.analyze(force=True, method=other)
    assert report.analyzed == ["a", "b", "c"]
    assert report.failed == {}
    assert lib.pending() == {}


def test_forced_call_with_another_method_gives_every_track_its_new_vector(
    lib: Library, other: Method, check_matches: CheckMatches
) -> None:
    lib.analyze(force=True, method=other)
    check_matches(lib.similar("a"), ["b", "c"], [0.96, 0.48])


def test_every_old_vector_is_discarded_before_the_first_batch_of_another_method(
    lib: Library, other: Method, before_each_batch: BeforeEachBatch
) -> None:
    seen: list[list[str | int]] = []
    before_each_batch(lambda batch: seen.append(list(lib.pending())))
    # One worker, so that the batches come one track at a time and in order.
    lib.analyze(force=True, method=other, workers=1)
    assert seen == [["a", "b", "c"], ["b", "c"], ["c"]]


def test_every_old_vector_is_discarded_before_any_track_is_decoded_for_another_method(
    lib: Library, other: Method, decode_as: DecodeAs
) -> None:
    # No file is named, so decoding the first track ends the call with a KeyError.
    decode_as({})
    with pytest.raises(KeyError):
        lib.analyze(force=True, method=other)
    assert list(lib.pending()) == ["a", "b", "c"]


def test_forced_call_with_another_method_leaves_no_old_vector_in_the_store(
    lib: Library, other: Method, stored_rows: StoredRows
) -> None:
    lib.analyze(force=True, method=other)
    assert stored_rows(lib) == 3


def test_forced_call_with_another_method_leaves_the_library_valid(
    lib: Library, other: Method, check_bookkeeping: CheckBookkeeping
) -> None:
    lib.analyze(force=True, method=other)
    check_bookkeeping(lib)


def test_forced_call_takes_a_method_whose_vectors_have_another_length(
    lib: Library, fake_method: FakeMethod
) -> None:
    # In slices of one sample, the vector of a track is one value: the mean of its samples,
    # doubled. Every vector of one positive value has the score 1 with every other.
    lib.analyze(force=True, method=fake_method(length=1, batch_size=1))
    assert [match.score for match in lib.similar("a")] == pytest.approx([1.0, 1.0], abs=1e-6)


def test_library_has_no_method_when_every_track_fails_with_another_method(
    lib: Library, other: Method, decode_as: DecodeAs
) -> None:
    decode_as({name: AudioDecodeError(f"{name} could not be decoded") for name in NEW})
    report = lib.analyze(force=True, method=other)
    assert list(report.failed) == ["a", "b", "c"]
    assert list(lib.pending()) == ["a", "b", "c"]
    assert lib.method is None


def test_forced_call_discards_every_vector_of_a_library_whose_method_is_not_known(
    library_of: LibraryOf,
    attach: Attach,
    decode_as: DecodeAs,
    method: Method,
    check_matches: CheckMatches,
) -> None:
    library = library_of(["a", "b", "c"])
    # Vectors that came without a method, and with two values where the method gives three.
    attach(library, {"a": [3.0, 4.0], "b": [4.0, 3.0], "c": [0.0, 5.0]})
    decode_as(NEW)
    library.analyze(force=True, method=method)
    check_matches(library.similar("a"), ["b", "c"], [0.96, 0.48])
    assert library.method == method


# A call that is turned away.


@pytest.mark.parametrize(
    "force", [1, 0, "yes", None, [True]], ids=["one", "zero", "str", "None", "list"]
)
def test_force_of_a_wrong_type_raises_type_error(lib: Library, force: Any) -> None:
    with pytest.raises(TypeError, match="force"):
        lib.analyze(force=force)


@pytest.mark.parametrize(
    "arguments",
    [{"workers": 0}, {"method": "no-such-method"}],
    ids=["workers below 1", "unknown method"],
)
def test_force_of_a_wrong_type_is_reported_before_a_wrong_value(
    lib: Library, arguments: dict[str, Any]
) -> None:
    force: Any = 1
    with pytest.raises(TypeError, match="force"):
        lib.analyze(force=force, **arguments)


@pytest.mark.parametrize(
    ("workers", "error"), [(0, ValueError), (1.5, TypeError)], ids=["below 1", "wrong type"]
)
def test_forced_call_with_malformed_workers_leaves_every_old_vector_in_place(
    lib: Library,
    method: Method,
    other: Method,
    workers: Any,
    error: type[Exception],
    check_matches: CheckMatches,
) -> None:
    with pytest.raises(error):
        lib.analyze(workers=workers, method=other, force=True)
    check_matches(lib.similar("a"), ["b", "c"], [0.96, 0.36])
    assert lib.method == method


@pytest.mark.parametrize(
    ("unreadable", "error"),
    [("no-such-method", ValueError), (3, TypeError)],
    ids=["unknown name", "wrong type"],
)
def test_forced_call_with_a_method_that_cannot_be_read_leaves_every_old_vector_in_place(
    lib: Library,
    method: Method,
    unreadable: Any,
    error: type[Exception],
    check_matches: CheckMatches,
) -> None:
    with pytest.raises(error):
        lib.analyze(method=unreadable, force=True)
    check_matches(lib.similar("a"), ["b", "c"], [0.96, 0.36])
    assert lib.method == method


def test_forced_call_without_ffmpeg_raises_missing_dependency_error_when_nothing_is_pending(
    lib: Library, put_ffmpeg_at: PutFfmpegAt
) -> None:
    put_ffmpeg_at(None)
    with pytest.raises(MissingDependencyError, match="ffmpeg"):
        lib.analyze(force=True)


def test_forced_call_with_another_method_leaves_every_old_vector_in_place_without_ffmpeg(
    lib: Library,
    method: Method,
    other: Method,
    put_ffmpeg_at: PutFfmpegAt,
    check_matches: CheckMatches,
) -> None:
    put_ffmpeg_at(None)
    with pytest.raises(MissingDependencyError):
        lib.analyze(force=True, method=other, workers=1)
    check_matches(lib.similar("a"), ["b", "c"], [0.96, 0.36])
    assert lib.pending() == {}
    assert lib.method == method


# A forced run with the library method that is cut short.


@pytest.fixture
def fail_one_and_stop(
    lib: Library, decode_as: DecodeAs, before_each_batch: BeforeEachBatch
) -> FailOneAndStop:
    """Give a function that sets up a forced run of `lib` which fails on "b" and stops at "c".

    It takes the error that stops the run. "a" is decoded and has its new vector first. Then
    "b" cannot be decoded, which is noted before "c" is decoded. The batch of "c" is the
    second one computed, and the error is raised in its place, that once: a run that follows
    goes to its end, and fails on "b" again.
    """

    def fail_one_and_stop(error: BaseException) -> None:
        decode_as(NEW_WITHOUT_B)
        before_each_batch(raise_at(2, error))

    return fail_one_and_stop


@STOPPERS
def test_error_that_cuts_a_forced_run_short_is_raised_as_it_is(
    lib: Library, fail_one_and_stop: FailOneAndStop, kind: type[BaseException]
) -> None:
    error = kind("the batch could not be computed")
    fail_one_and_stop(error)
    with pytest.raises(kind) as raised:
        lib.analyze(force=True, workers=1)
    assert raised.value is error


@STOPPERS
def test_only_the_tracks_finished_have_new_vectors_when_a_forced_run_is_cut_short(
    lib: Library,
    fail_one_and_stop: FailOneAndStop,
    kind: type[BaseException],
    check_matches: CheckMatches,
) -> None:
    fail_one_and_stop(kind("the batch could not be computed"))
    with pytest.raises(kind):
        lib.analyze(force=True, workers=1)
    check_matches(lib.similar("a"), ["c", "b"], [0.64, 0.36])


@STOPPERS
def test_track_that_failed_before_a_forced_run_was_cut_short_keeps_its_old_vector(
    lib: Library,
    fail_one_and_stop: FailOneAndStop,
    kind: type[BaseException],
    check_matches: CheckMatches,
) -> None:
    fail_one_and_stop(kind("the batch could not be computed"))
    with pytest.raises(kind):
        lib.analyze(force=True, workers=1)
    check_matches(lib.similar("b"), ["c", "a"], [0.48, 0.36])


@STOPPERS
def test_no_track_is_pending_when_a_forced_run_with_the_library_method_is_cut_short(
    lib: Library, fail_one_and_stop: FailOneAndStop, kind: type[BaseException]
) -> None:
    fail_one_and_stop(kind("the batch could not be computed"))
    with pytest.raises(kind):
        lib.analyze(force=True, workers=1)
    assert lib.pending() == {}


@STOPPERS
def test_library_keeps_its_method_when_a_forced_run_with_it_is_cut_short(
    lib: Library, method: Method, fail_one_and_stop: FailOneAndStop, kind: type[BaseException]
) -> None:
    fail_one_and_stop(kind("the batch could not be computed"))
    with pytest.raises(kind):
        lib.analyze(force=True, workers=1)
    assert lib.method == method


@STOPPERS
def test_library_is_left_valid_when_a_forced_run_with_the_library_method_is_cut_short(
    lib: Library,
    fail_one_and_stop: FailOneAndStop,
    kind: type[BaseException],
    check_bookkeeping: CheckBookkeeping,
) -> None:
    fail_one_and_stop(kind("the batch could not be computed"))
    with pytest.raises(kind):
        lib.analyze(force=True, workers=1)
    check_bookkeeping(lib)


@STOPPERS
def test_forced_run_that_follows_one_cut_short_makes_the_failed_track_pending_and_reports_it(
    lib: Library, fail_one_and_stop: FailOneAndStop, kind: type[BaseException]
) -> None:
    fail_one_and_stop(kind("the batch could not be computed"))
    with pytest.raises(kind):
        lib.analyze(force=True, workers=1)
    report = lib.analyze(force=True, workers=1)
    assert report.analyzed == ["a", "c"]
    assert list(report.failed) == ["b"]
    assert list(lib.pending()) == ["b"]


# A forced run with another method that is cut short.


@STOPPERS
def test_only_the_tracks_finished_are_analysed_when_a_run_with_another_method_is_cut_short(
    lib: Library, other: Method, before_each_batch: BeforeEachBatch, kind: type[BaseException]
) -> None:
    before_each_batch(raise_at(2, kind("the batch could not be computed")))
    with pytest.raises(kind):
        lib.analyze(force=True, method=other, workers=1)
    assert list(lib.pending()) == ["b", "c"]
    assert lib.similar("a") == []


@STOPPERS
def test_library_has_the_other_method_when_a_run_with_it_is_cut_short_after_a_track(
    lib: Library, other: Method, before_each_batch: BeforeEachBatch, kind: type[BaseException]
) -> None:
    before_each_batch(raise_at(2, kind("the batch could not be computed")))
    with pytest.raises(kind):
        lib.analyze(force=True, method=other, workers=1)
    assert lib.method == other


@STOPPERS
def test_library_has_no_method_when_a_run_with_another_method_is_cut_short_before_any_track(
    lib: Library, other: Method, before_each_batch: BeforeEachBatch, kind: type[BaseException]
) -> None:
    before_each_batch(raise_at(1, kind("the batch could not be computed")))
    with pytest.raises(kind):
        lib.analyze(force=True, method=other, workers=1)
    assert list(lib.pending()) == ["a", "b", "c"]
    assert lib.method is None


@STOPPERS
def test_library_is_left_valid_when_a_forced_run_with_another_method_is_cut_short(
    lib: Library,
    other: Method,
    before_each_batch: BeforeEachBatch,
    kind: type[BaseException],
    check_bookkeeping: CheckBookkeeping,
) -> None:
    before_each_batch(raise_at(2, kind("the batch could not be computed")))
    with pytest.raises(kind):
        lib.analyze(force=True, method=other, workers=1)
    check_bookkeeping(lib)

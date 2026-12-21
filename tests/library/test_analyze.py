"""Analysing the pending tracks of a library.

No test here decodes anything, starts a program or needs a model. What decodes a track is
replaced by a stand-in that gives each file the samples, or raises the error, that the test
chose for it. ffmpeg counts as installed unless the test says it is missing, and the method is
a stand-in too. Every test runs inside a temporary folder, so the paths here are written
relative to it.

Unless a test sets it up otherwise, the stand-in method cuts the samples of a track into
slices of three, doubles every value and gives the track the mean of its slices. So the vector
of a track of one slice is twice its samples.
"""

import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest

from mlx_music_similarity import (
    AnalysisError,
    AnalyzeReport,
    AudioDecodeError,
    Library,
    Match,
    MissingDependencyError,
    NotAnalyzedError,
)
from mlx_music_similarity.methods._base import DEFAULT_METHOD_NAME, Method
from mlx_music_similarity.pipeline._runner import analyze_tracks

# The types of the helpers that the conftest files hand out.
type FakeMethod = Callable[..., Method]
type BeforeStep = Callable[[str, Callable[[mx.array], object]], None]
type RegisterMethod = Callable[[str, Callable[[], Method]], None]
type PutFfmpegAt = Callable[[str | None], None]
type DecodeAs = Callable[[Mapping[str, list[float] | Exception]], list[Path]]
type CheckMatches = Callable[[list[Match], list[str | int], list[float]], None]
type CheckBookkeeping = Callable[[Library], None]

# How long a wait on another thread may take, in seconds. Nothing here takes more than a
# moment, so this only decides how soon a broken test fails.
TIMEOUT = 10.0

# A score is worked out in float32, whose rounding is more than ten times finer than this.
TOLERANCE = 1e-6

# The samples of three tracks. The first has the vector 3, 4, 0, whose length is 5. The other
# two have vectors of that length too, so the score of each with the first is the sum of the
# products of their values, over 25.
QUERY = [1.5, 2.0, 0.0]
# Two slices, whose mean is 2, 1.5, 0. The vector is 4, 3, 0, and the score 24 / 25 = 0.96.
NEAR = [1.0, 1.0, 0.0, 3.0, 2.0, 0.0]
# The vector is 3, 0, 4, and the score 9 / 25 = 0.36.
FAR = [1.5, 0.0, 2.0]

# The samples of two tracks that tell stand-in methods apart. Cut into slices of two, the
# tracks have the vectors 6, 8 and 8, 6, both of length 10, and the score 96 / 100 = 0.96. Cut
# into slices of one, each has the one value 7, twice the mean of 3 and 4, and the score is 1.
LEFT = [3.0, 4.0]
RIGHT = [4.0, 3.0]

# Whether or not a library has anything to analyse, as the keys of its tracks. A malformed
# call is turned away either way.
STATES = pytest.mark.parametrize("keys", [[], ["a"]], ids=["nothing pending", "a track pending"])

# What cuts an analysis short on the thread that asked for it: an error, and what Ctrl-C
# raises there.
STOPPERS = pytest.mark.parametrize("kind", [RuntimeError, KeyboardInterrupt])


@pytest.fixture(autouse=True)
def music(tmp_path: Path) -> None:
    """Put one folder in the working folder, and no file."""
    (tmp_path / "albums").mkdir()


@pytest.fixture(autouse=True)
def no_program(decode_as: DecodeAs) -> None:
    """Have every test start with ffmpeg counted as installed and no file that can be decoded.

    So no test starts a program, whatever it forgets to set up and whatever is installed on
    the machine.
    """
    decode_as({})


@pytest.fixture
def method(fake_method: FakeMethod) -> Method:
    """The stand-in method, set up as the top of this file describes."""
    return fake_method()


def library_with(*keys: str) -> Library:
    """Return a library with a pending track for each key, in the order of the keys.

    The file of each track is made in the working folder and named after the key:
    `near.flac` for "near".
    """
    library = Library()
    for key in keys:
        Path(f"{key}.flac").touch()
        library.add_track(f"{key}.flac", key=key)
    return library


def test_returns_an_analyze_report(decode_as: DecodeAs, method: Method) -> None:
    lib = library_with("a")
    decode_as({"a.flac": QUERY})
    assert isinstance(lib.analyze(method=method), AnalyzeReport)


# What is analysed.


def test_every_pending_track_is_decoded_in_library_order(
    decode_as: DecodeAs, method: Method
) -> None:
    lib = library_with("zebra", "apple", "mango")
    decoded = decode_as({"zebra.flac": QUERY, "apple.flac": NEAR, "mango.flac": FAR})
    lib.analyze(method=method)
    # One worker decodes the tracks in the order it is given them.
    assert [path.name for path in decoded] == ["zebra.flac", "apple.flac", "mango.flac"]


def test_track_is_decoded_from_its_stored_path(
    decode_as: DecodeAs, method: Method, tmp_path: Path
) -> None:
    Path("a.flac").touch()
    lib = Library()
    lib.add_track("albums/../a.flac", key="a")
    decoded = decode_as({"a.flac": QUERY})
    lib.analyze(method=method)
    assert decoded == [tmp_path.resolve() / "a.flac"]


def test_only_pending_tracks_are_decoded(decode_as: DecodeAs, method: Method) -> None:
    lib = library_with("done")
    decode_as({"done.flac": QUERY})
    lib.analyze(method=method)
    Path("new.flac").touch()
    lib.add_track("new.flac", key="new")
    # The file of "done" is not named, so decoding it again would end the call with an error.
    decoded = decode_as({"new.flac": NEAR})
    lib.analyze(method=method)
    assert [path.name for path in decoded] == ["new.flac"]


def test_analyzed_lists_only_the_tracks_that_were_pending(
    decode_as: DecodeAs, method: Method
) -> None:
    lib = library_with("done")
    decode_as({"done.flac": QUERY})
    lib.analyze(method=method)
    Path("new.flac").touch()
    lib.add_track("new.flac", key="new")
    decode_as({"new.flac": NEAR})
    assert lib.analyze(method=method).analyzed == ["new"]


def test_analysed_tracks_are_no_longer_pending(decode_as: DecodeAs, method: Method) -> None:
    lib = library_with("a", "b")
    decode_as({"a.flac": QUERY, "b.flac": NEAR})
    lib.analyze(method=method)
    assert lib.pending() == {}


def test_track_with_an_int_key_is_analysed(decode_as: DecodeAs, method: Method) -> None:
    Path("a.flac").touch()
    lib = Library()
    lib.add_track("a.flac", key=7)
    decode_as({"a.flac": QUERY})
    assert lib.analyze(method=method).analyzed == [7]


# The report.


def test_analyzed_lists_keys_in_library_order(decode_as: DecodeAs, method: Method) -> None:
    lib = library_with("zebra", "apple", "mango")
    decode_as({"zebra.flac": QUERY, "apple.flac": NEAR, "mango.flac": FAR})
    assert lib.analyze(method=method).analyzed == ["zebra", "apple", "mango"]


def test_analyzed_is_in_library_order_when_the_tracks_finish_in_another_order(
    decode_as: DecodeAs,
    fake_method: FakeMethod,
    before_step: BeforeStep,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lib = library_with("slow", "quick")
    decode_as({"slow.flac": NEAR, "quick.flac": QUERY})
    # A batch holds one item, so "quick" is computed without waiting for the items of "slow".
    method = fake_method(batch_size=1)
    quick_is_stored = threading.Event()
    attach_vector = Library._attach_vector

    def tell(self: Library, key: str | int, vector: mx.array) -> None:
        attach_vector(self, key, vector)
        if key == "quick":
            quick_is_stored.set()

    def hold_the_slow_one(samples: mx.array) -> None:
        # "slow" is the track of six samples. It gets no further until "quick" has its vector.
        if samples.shape[0] == 6 and not quick_is_stored.wait(TIMEOUT):
            raise AssertionError("the track that was to finish first never did")

    monkeypatch.setattr(Library, "_attach_vector", tell)
    before_step("prepare", hold_the_slow_one)

    report = lib.analyze(workers=2, method=method)

    assert report.analyzed == ["slow", "quick"]


def test_failed_is_empty_when_every_track_is_analysed(decode_as: DecodeAs, method: Method) -> None:
    lib = library_with("a", "b")
    decode_as({"a.flac": QUERY, "b.flac": NEAR})
    assert lib.analyze(method=method).failed == {}


def test_failed_maps_the_key_of_a_track_to_the_error_that_stopped_it(
    decode_as: DecodeAs, method: Method
) -> None:
    lib = library_with("good", "bad")
    error = AudioDecodeError("bad.flac could not be decoded")
    decode_as({"good.flac": QUERY, "bad.flac": error})
    report = lib.analyze(method=method)
    assert list(report.failed) == ["bad"]
    assert report.failed["bad"] is error


def test_failed_lists_keys_in_library_order(decode_as: DecodeAs, method: Method) -> None:
    lib = library_with("zebra", "good", "apple")
    decode_as(
        {
            "zebra.flac": AudioDecodeError("zebra.flac could not be decoded"),
            "good.flac": QUERY,
            "apple.flac": AudioDecodeError("apple.flac could not be decoded"),
        }
    )
    assert list(lib.analyze(method=method).failed) == ["zebra", "apple"]


def test_analyzed_lists_the_tracks_that_did_not_fail(decode_as: DecodeAs, method: Method) -> None:
    lib = library_with("good", "bad", "fine")
    decode_as(
        {
            "good.flac": QUERY,
            "bad.flac": AudioDecodeError("bad.flac could not be decoded"),
            "fine.flac": NEAR,
        }
    )
    assert lib.analyze(method=method).analyzed == ["good", "fine"]


def test_failed_track_stays_pending(decode_as: DecodeAs, method: Method, tmp_path: Path) -> None:
    lib = library_with("good", "bad")
    decode_as({"good.flac": QUERY, "bad.flac": AudioDecodeError("bad.flac could not be decoded")})
    lib.analyze(method=method)
    assert lib.pending() == {"bad": tmp_path.resolve() / "bad.flac"}


def test_track_whose_vector_cannot_be_used_is_in_failed_with_analysis_error_and_stays_pending(
    decode_as: DecodeAs, method: Method, tmp_path: Path
) -> None:
    lib = library_with("good", "silent")
    # Samples that are all zero give a vector that is all zero.
    decode_as({"good.flac": QUERY, "silent.flac": [0.0, 0.0, 0.0]})
    report = lib.analyze(method=method)
    assert report.analyzed == ["good"]
    assert list(report.failed) == ["silent"]
    assert isinstance(report.failed["silent"], AnalysisError)
    assert lib.pending() == {"silent": tmp_path.resolve() / "silent.flac"}


def test_failed_track_is_analysed_by_a_later_call_that_can_decode_it(
    decode_as: DecodeAs, method: Method
) -> None:
    lib = library_with("good", "bad")
    decode_as({"good.flac": QUERY, "bad.flac": AudioDecodeError("bad.flac could not be decoded")})
    lib.analyze(method=method)
    decode_as({"bad.flac": NEAR})
    assert lib.analyze(method=method).analyzed == ["bad"]


@pytest.fixture
def report(decode_as: DecodeAs, method: Method) -> AnalyzeReport:
    """The report of a call that analysed one track and failed on another."""
    lib = library_with("good", "bad")
    decode_as({"good.flac": QUERY, "bad.flac": AudioDecodeError("bad.flac could not be decoded")})
    return lib.analyze(method=method)


@pytest.mark.parametrize("name", ["analyzed", "failed"])
def test_report_attribute_cannot_be_reassigned(report: AnalyzeReport, name: str) -> None:
    with pytest.raises(AttributeError):
        setattr(report, name, None)


@pytest.mark.parametrize("name", ["analyzed", "failed"])
def test_report_attribute_cannot_be_deleted(report: AnalyzeReport, name: str) -> None:
    with pytest.raises(AttributeError):
        delattr(report, name)


def test_report_cannot_be_given_a_new_attribute(report: AnalyzeReport) -> None:
    name = "extra"
    with pytest.raises(AttributeError):
        setattr(report, name, None)


def test_report_holds_an_ordinary_list_and_an_ordinary_dict(report: AnalyzeReport) -> None:
    assert type(report.analyzed) is list
    assert type(report.failed) is dict


def test_changing_what_the_report_holds_does_not_change_the_library(
    decode_as: DecodeAs, method: Method, tmp_path: Path
) -> None:
    lib = library_with("good", "bad", "fine")
    decode_as(
        {
            "good.flac": QUERY,
            "bad.flac": AudioDecodeError("bad.flac could not be decoded"),
            "fine.flac": NEAR,
        }
    )
    report = lib.analyze(method=method)
    report.analyzed.clear()
    report.failed.clear()
    assert lib.pending() == {"bad": tmp_path.resolve() / "bad.flac"}
    assert [match.key for match in lib.similar("good")] == ["fine"]


# Nothing to analyse.


def test_empty_library_gives_an_empty_report() -> None:
    report = Library().analyze()
    assert report.analyzed == []
    assert report.failed == {}


def test_library_with_nothing_pending_gives_an_empty_report(
    decode_as: DecodeAs, method: Method
) -> None:
    lib = library_with("a", "b")
    decode_as({"a.flac": QUERY, "b.flac": NEAR})
    lib.analyze(method=method)
    report = lib.analyze(method=method)
    assert report.analyzed == []
    assert report.failed == {}


def test_nothing_is_decoded_when_nothing_is_pending(decode_as: DecodeAs, method: Method) -> None:
    lib = library_with("a", "b")
    decoded = decode_as({"a.flac": QUERY, "b.flac": NEAR})
    lib.analyze(method=method)
    before = list(decoded)
    lib.analyze(method=method)
    assert decoded == before


def test_missing_ffmpeg_is_no_error_when_nothing_is_pending(
    decode_as: DecodeAs, method: Method, put_ffmpeg_at: PutFfmpegAt
) -> None:
    lib = library_with("a")
    decode_as({"a.flac": QUERY})
    lib.analyze(method=method)
    put_ffmpeg_at(None)
    assert lib.analyze(method=method).analyzed == []


def test_default_method_is_not_asked_for_when_nothing_is_pending(
    register_method: RegisterMethod,
) -> None:
    def refuse() -> Method:
        raise AssertionError("the default method was asked for")

    register_method(DEFAULT_METHOD_NAME, refuse)
    assert Library().analyze().analyzed == []


# A malformed call.


@STATES
@pytest.mark.parametrize("workers", [0, -1])
def test_workers_below_one_raises_value_error(
    keys: list[str], workers: int, method: Method
) -> None:
    lib = library_with(*keys)
    with pytest.raises(ValueError, match="workers"):
        lib.analyze(workers=workers, method=method)


@STATES
def test_unknown_method_name_raises_value_error(keys: list[str]) -> None:
    lib = library_with(*keys)
    with pytest.raises(ValueError, match="no-such-method"):
        lib.analyze(method="no-such-method")


@STATES
@pytest.mark.parametrize(
    "workers", [1.5, 2.0, "2", None, [2]], ids=["float", "whole float", "str", "None", "list"]
)
def test_workers_of_a_wrong_type_raises_type_error(
    keys: list[str], workers: Any, method: Method
) -> None:
    lib = library_with(*keys)
    with pytest.raises(TypeError):
        lib.analyze(workers=workers, method=method)


@STATES
def test_bool_is_not_accepted_as_workers(keys: list[str], method: Method) -> None:
    lib = library_with(*keys)
    workers: Any = True
    with pytest.raises(TypeError):
        lib.analyze(workers=workers, method=method)


def test_four_tracks_are_decoded_at_a_time_when_workers_is_left_out(
    decode_as: DecodeAs, method: Method, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = library_with("a")
    decode_as({"a.flac": QUERY})
    asked_for: list[int] = []

    def note_the_workers(tracks: Any, chosen: Any, workers: int, *args: Any, **kwargs: Any) -> Any:
        asked_for.append(workers)
        return analyze_tracks(tracks, chosen, workers, *args, **kwargs)

    monkeypatch.setattr("mlx_music_similarity.library._library.analyze_tracks", note_the_workers)
    lib.analyze(method=method)
    assert asked_for == [4]


@STATES
@pytest.mark.parametrize(
    "method", [3, 1.5, b"fake", ["fake"]], ids=["int", "float", "bytes", "list"]
)
def test_method_of_a_wrong_type_raises_type_error(keys: list[str], method: Any) -> None:
    lib = library_with(*keys)
    with pytest.raises(TypeError):
        lib.analyze(method=method)


@STATES
def test_wrong_type_is_reported_before_a_wrong_value(keys: list[str]) -> None:
    lib = library_with(*keys)
    method: Any = 3
    with pytest.raises(TypeError):
        lib.analyze(workers=0, method=method)


def test_arguments_cannot_be_given_by_position(decode_as: DecodeAs) -> None:
    lib = library_with("a")
    decode_as({"a.flac": QUERY})
    analyze: Any = lib.analyze
    with pytest.raises(TypeError):
        analyze(2)


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ({"workers": 0}, ValueError),
        ({"workers": 1.5}, TypeError),
        ({"method": "no-such-method"}, ValueError),
        ({"method": 3}, TypeError),
    ],
    ids=["workers below 1", "workers of a wrong type", "unknown method", "method of a wrong type"],
)
def test_malformed_call_analyses_nothing(
    arguments: dict[str, Any], error: type[Exception], decode_as: DecodeAs, tmp_path: Path
) -> None:
    lib = library_with("a")
    decoded = decode_as({"a.flac": QUERY})
    with pytest.raises(error):
        lib.analyze(**arguments)
    assert decoded == []
    assert lib.pending() == {"a": tmp_path.resolve() / "a.flac"}


# ffmpeg.


def test_missing_ffmpeg_raises_missing_dependency_error_when_a_track_is_pending(
    method: Method, put_ffmpeg_at: PutFfmpegAt
) -> None:
    lib = library_with("a")
    put_ffmpeg_at(None)
    with pytest.raises(MissingDependencyError, match="ffmpeg"):
        lib.analyze(method=method)


def test_missing_ffmpeg_is_reported_before_any_track_is_decoded(
    decode_as: DecodeAs, method: Method, put_ffmpeg_at: PutFfmpegAt
) -> None:
    lib = library_with("a", "b")
    decoded = decode_as({"a.flac": QUERY, "b.flac": NEAR})
    put_ffmpeg_at(None)
    with pytest.raises(MissingDependencyError):
        lib.analyze(method=method)
    assert decoded == []


def test_missing_ffmpeg_leaves_every_track_pending(
    decode_as: DecodeAs, method: Method, put_ffmpeg_at: PutFfmpegAt
) -> None:
    lib = library_with("a", "b")
    decode_as({"a.flac": QUERY, "b.flac": NEAR})
    put_ffmpeg_at(None)
    with pytest.raises(MissingDependencyError):
        lib.analyze(method=method)
    assert list(lib.pending()) == ["a", "b"]


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ({"workers": 0}, ValueError),
        ({"workers": 1.5}, TypeError),
        ({"method": "no-such-method"}, ValueError),
        ({"method": 3}, TypeError),
    ],
    ids=["workers below 1", "workers of a wrong type", "unknown method", "method of a wrong type"],
)
def test_malformed_call_is_reported_before_missing_ffmpeg(
    arguments: dict[str, Any], error: type[Exception], put_ffmpeg_at: PutFfmpegAt
) -> None:
    lib = library_with("a")
    put_ffmpeg_at(None)
    with pytest.raises(error):
        lib.analyze(**arguments)


# The method.


@pytest.fixture
def pair(decode_as: DecodeAs) -> Library:
    """A library of two pending tracks, "left" and "right", that tell stand-in methods apart.

    Analysed in slices of two samples, each is the other's match with the score 0.96.
    Analysed in slices of one sample, the score is 1.
    """
    library = library_with("left", "right")
    decode_as({"left.flac": LEFT, "right.flac": RIGHT})
    return library


def test_method_given_as_a_method_is_the_one_used(
    pair: Library, fake_method: FakeMethod, check_matches: CheckMatches
) -> None:
    pair.analyze(method=fake_method(length=2))
    check_matches(pair.similar("left"), ["right"], [0.96])


def test_method_given_by_name_is_the_one_registered_under_that_name(
    pair: Library,
    fake_method: FakeMethod,
    register_method: RegisterMethod,
    check_matches: CheckMatches,
) -> None:
    register_method("in-twos", lambda: fake_method(length=2))
    register_method("in-ones", lambda: fake_method(length=1))
    pair.analyze(method="in-twos")
    check_matches(pair.similar("left"), ["right"], [0.96])


def test_without_a_method_the_package_default_is_used(
    pair: Library,
    fake_method: FakeMethod,
    register_method: RegisterMethod,
    check_matches: CheckMatches,
) -> None:
    register_method(DEFAULT_METHOD_NAME, lambda: fake_method(length=2))
    register_method("in-ones", lambda: fake_method(length=1))
    pair.analyze()
    check_matches(pair.similar("left"), ["right"], [0.96])


# Searching afterwards.


@pytest.mark.parametrize("workers", [1, 4])
def test_similar_finds_the_analysed_tracks_with_the_scores_of_their_vectors(
    workers: int, decode_as: DecodeAs, method: Method, check_matches: CheckMatches
) -> None:
    lib = library_with("far", "query", "near")
    decode_as({"far.flac": FAR, "query.flac": QUERY, "near.flac": NEAR})
    lib.analyze(workers=workers, method=method)
    check_matches(lib.similar("query"), ["near", "far"], [0.96, 0.36])


def test_similar_does_not_find_a_track_that_failed(
    decode_as: DecodeAs, method: Method, check_matches: CheckMatches
) -> None:
    lib = library_with("far", "query", "near")
    decode_as(
        {
            "far.flac": FAR,
            "query.flac": QUERY,
            "near.flac": AudioDecodeError("near.flac could not be decoded"),
        }
    )
    lib.analyze(method=method)
    check_matches(lib.similar("query"), ["far"], [0.36])


def test_track_that_failed_cannot_be_asked_about(decode_as: DecodeAs, method: Method) -> None:
    lib = library_with("query", "near")
    decode_as({"query.flac": QUERY, "near.flac": AudioDecodeError("near.flac is not audio")})
    lib.analyze(method=method, workers=1)
    with pytest.raises(NotAnalyzedError):
        lib.similar("near")


# An analysis that is cut short.


# The type of the helper below.
type FailTheSecondBatch = Callable[[BaseException], tuple[Library, Method]]


@pytest.fixture
def fail_the_second_batch(
    decode_as: DecodeAs, fake_method: FakeMethod, before_step: BeforeStep
) -> FailTheSecondBatch:
    """Give a function that sets up an analysis whose second batch raises the error given.

    It returns a library of four pending tracks and the method to analyse them with. The
    tracks are "query", "near", "far" and "last", of one item each, and a batch holds two
    items. With one worker the first batch is "query" and "near", which are stored before the
    second batch is computed. The compute step raises the error for that batch, the first
    time there is a second batch and never again.
    """

    def fail_the_second_batch(error: BaseException) -> tuple[Library, Method]:
        library = library_with("query", "near", "far", "last")
        # The vector of "near" is 4, 3, 0 here as well, from one slice.
        decode_as(
            {
                "query.flac": QUERY,
                "near.flac": [2.0, 1.5, 0.0],
                "far.flac": FAR,
                "last.flac": QUERY,
            }
        )
        batches: list[int] = []

        def fail_the_second(items: mx.array) -> None:
            batches.append(items.shape[0])
            if len(batches) == 2:
                raise error

        before_step("compute", fail_the_second)
        return library, fake_method(batch_size=2)

    return fail_the_second_batch


@STOPPERS
def test_error_that_cuts_an_analysis_short_is_raised_as_it_is(
    fail_the_second_batch: FailTheSecondBatch, kind: type[BaseException]
) -> None:
    error = kind("the batch could not be computed")
    lib, method = fail_the_second_batch(error)
    with pytest.raises(kind) as raised:
        lib.analyze(method=method, workers=1)
    assert raised.value is error


@STOPPERS
def test_tracks_finished_before_an_analysis_was_cut_short_can_be_searched(
    fail_the_second_batch: FailTheSecondBatch,
    kind: type[BaseException],
    check_matches: CheckMatches,
) -> None:
    lib, method = fail_the_second_batch(kind("the batch could not be computed"))
    with pytest.raises(kind):
        lib.analyze(method=method, workers=1)
    check_matches(lib.similar("query"), ["near"], [0.96])


@STOPPERS
def test_tracks_not_finished_when_an_analysis_was_cut_short_are_pending(
    fail_the_second_batch: FailTheSecondBatch, kind: type[BaseException]
) -> None:
    lib, method = fail_the_second_batch(kind("the batch could not be computed"))
    with pytest.raises(kind):
        lib.analyze(method=method, workers=1)
    assert list(lib.pending()) == ["far", "last"]


@STOPPERS
def test_library_is_left_valid_when_an_analysis_is_cut_short(
    fail_the_second_batch: FailTheSecondBatch,
    kind: type[BaseException],
    check_bookkeeping: CheckBookkeeping,
) -> None:
    lib, method = fail_the_second_batch(kind("the batch could not be computed"))
    with pytest.raises(kind):
        lib.analyze(method=method, workers=1)
    check_bookkeeping(lib)


def test_analysis_that_was_cut_short_is_finished_by_the_next_call(
    fail_the_second_batch: FailTheSecondBatch,
) -> None:
    lib, method = fail_the_second_batch(RuntimeError("the batch could not be computed"))
    with pytest.raises(RuntimeError):
        lib.analyze(method=method, workers=1)
    assert lib.analyze(method=method, workers=1).analyzed == ["far", "last"]


# MLX's buffer cache. MLX keeps the buffers it has freed and reuses one only for a request of
# nearly the same size, so tracks of many lengths fill it. A run gives it back when it ends.


@pytest.fixture
def cache_clears(monkeypatch: pytest.MonkeyPatch) -> list[None]:
    """Write down each time MLX's cache is cleared, and make no real call."""
    clears: list[None] = []
    monkeypatch.setattr(mx, "clear_cache", lambda: clears.append(None))
    return clears


def test_the_cache_is_cleared_once_when_an_analysis_ends(
    decode_as: DecodeAs, method: Method, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = library_with("a", "b")
    decode_as({"a.flac": QUERY, "b.flac": NEAR})
    pending_at_each_clear: list[int] = []
    monkeypatch.setattr(mx, "clear_cache", lambda: pending_at_each_clear.append(len(lib.pending())))
    lib.analyze(method=method)
    assert pending_at_each_clear == [0]


@STOPPERS
def test_the_cache_is_cleared_when_an_analysis_is_cut_short(
    cache_clears: list[None], fail_the_second_batch: FailTheSecondBatch, kind: type[BaseException]
) -> None:
    lib, method = fail_the_second_batch(kind("the batch could not be computed"))
    with pytest.raises(kind):
        lib.analyze(method=method)
    assert len(cache_clears) == 1


def test_the_cache_is_not_cleared_when_nothing_is_pending(
    cache_clears: list[None], decode_as: DecodeAs, method: Method
) -> None:
    lib = library_with("a")
    decode_as({"a.flac": QUERY})
    lib.analyze(method=method)
    cache_clears.clear()
    lib.analyze(method=method)
    assert cache_clears == []

"""The method of a library: which one its tracks were analysed with, and what analysis may use.

No test here decodes anything, starts a program or needs a model. What decodes a track is a
stand-in that gives each file the samples a test chose for it, ffmpeg counts as installed
unless a test says it is missing, and the methods are stand-ins too. Every test runs inside a
temporary folder, so the paths here are written relative to it.

The stand-in method cuts the samples of a track into slices of three, multiplies every value
by its scale and gives the track the mean of its slices. Unless a test sets it up otherwise
the scale is 2, so the vector of a track of one slice is twice its samples.
"""

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest

from mlx_music_similarity import (
    AudioDecodeError,
    Library,
    Match,
    MethodMismatchError,
    MissingDependencyError,
)
from mlx_music_similarity.methods._base import DEFAULT_METHOD_NAME, Method

# The types of the helpers that the conftest files hand out.
type FakeMethod = Callable[..., Method]
type RegisterMethod = Callable[[str, Callable[[], Method]], None]
type PutFfmpegAt = Callable[[str | None], None]
type DecodeAs = Callable[[Mapping[str, list[float] | Exception]], list[Path]]
type LibraryOf = Callable[[Iterable[str | int]], Library]
type StoredRows = Callable[[Library], int]
type CheckMatches = Callable[[list[Match], list[str | int], list[float]], None]
type CheckBookkeeping = Callable[[Library], None]

# A score is worked out in float32, whose rounding is more than ten times finer than this.
TOLERANCE = 1e-6

# The samples of three tracks, of one slice each. Doubled, they give the vectors 3, 4, 0 and
# 4, 3, 0 and 3, 0, 4, each of length 5. So the score of the first two is 24 / 25 = 0.96, and
# the third has 9 / 25 = 0.36 with the first and 12 / 25 = 0.48 with the second.
LEFT = [1.5, 2.0, 0.0]
RIGHT = [2.0, 1.5, 0.0]
NEW = [1.5, 0.0, 2.0]

# What decoding gives for each file the tests make. `library_of` names the files of its
# tracks `0.flac` and `1.flac`, and the track that is added later has `new.flac`.
SAMPLES: dict[str, list[float] | Exception] = {"0.flac": LEFT, "1.flac": RIGHT, "new.flac": NEW}

# How a method can differ from the stand-in method with its default values, as the arguments
# that make such a method. With a scale below zero a vector points the other way, so a track
# analysed that way has the scores above with their signs turned.
DIFFERENCES = pytest.mark.parametrize(
    "difference",
    [{"name": "other"}, {"scale": -2.0}, {"version": 2}],
    ids=["another name", "another setting", "another version"],
)


def remove_both(library: Library) -> None:
    """Remove the two analysed tracks."""
    library.remove("left")
    library.remove("right")


def set_path_of_both(library: Library) -> None:
    """Give each analysed track its own path again, one call a track, which makes it pending."""
    library.set_path("left", "0.flac")
    library.set_path("right", "1.flac")


def set_paths_of_both(library: Library) -> None:
    """Give both analysed tracks their own paths again in one call, which makes them pending."""
    library.set_paths({"left": "0.flac", "right": "1.flac"})


# The ways a library can be left without an analysed track once it has had some.
LOSSES = pytest.mark.parametrize(
    "lose",
    [remove_both, set_path_of_both, set_paths_of_both],
    ids=["remove", "set_path", "set_paths"],
)

# The same ways, used on one of the two analysed tracks only.
PARTIAL_LOSSES = pytest.mark.parametrize(
    "lose_one",
    [
        lambda library: library.remove("left"),
        lambda library: library.set_path("left", "0.flac"),
        lambda library: library.set_paths({"left": "0.flac"}),
    ],
    ids=["remove", "set_path", "set_paths"],
)


@pytest.fixture(autouse=True)
def every_file_decodes(decode_as: DecodeAs) -> None:
    """Have each file of these tests decode to its samples, with ffmpeg counted as installed.

    A test that wants a file to fail, or wants to see what was decoded, sets up a stand-in of
    its own in place of this one.
    """
    decode_as(SAMPLES)


@pytest.fixture
def library_method(fake_method: FakeMethod) -> Method:
    """The method that the library of these tests is analysed with: the stand-in as it comes."""
    return fake_method()


@pytest.fixture
def fresh(library_of: LibraryOf) -> Library:
    """A library that has never been analysed: the pending tracks "left" and "right"."""
    return library_of(["left", "right"])


@pytest.fixture
def lib(fresh: Library, library_method: Method) -> Library:
    """A library analysed with `library_method`, with one track still to analyse.

    "left" and "right" are analysed, and each is the other's only match, with the score 0.96.
    "new" was added afterwards and is pending.
    """
    fresh.analyze(method=library_method)
    Path("new.flac").touch()
    fresh.add_track("new.flac", key="new")
    return fresh


# Which method a library has.


def test_first_analysed_track_sets_the_method(fresh: Library, library_method: Method) -> None:
    fresh.analyze(method=library_method)
    assert fresh.method == library_method


@DIFFERENCES
def test_any_method_becomes_the_method_of_a_library_that_has_none(
    fresh: Library, fake_method: FakeMethod, difference: dict[str, Any]
) -> None:
    other = fake_method(**difference)
    fresh.analyze(method=other)
    assert fresh.method == other


def test_method_given_by_name_becomes_the_library_method(
    fresh: Library, fake_method: FakeMethod, register_method: RegisterMethod
) -> None:
    register_method("in-threes", lambda: fake_method(name="in-threes"))
    fresh.analyze(method="in-threes")
    assert fresh.method == fake_method(name="in-threes")


def test_method_is_set_when_only_some_tracks_of_the_first_call_are_analysed(
    fresh: Library, library_method: Method, decode_as: DecodeAs
) -> None:
    decode_as({"0.flac": LEFT, "1.flac": AudioDecodeError("1.flac could not be decoded")})
    fresh.analyze(method=library_method)
    assert fresh.method == library_method


def test_library_has_no_method_when_every_track_of_the_first_call_fails(
    fresh: Library, library_method: Method, decode_as: DecodeAs
) -> None:
    decode_as(
        {
            "0.flac": AudioDecodeError("0.flac could not be decoded"),
            "1.flac": AudioDecodeError("1.flac could not be decoded"),
        }
    )
    fresh.analyze(method=library_method)
    assert fresh.method is None


def test_method_is_set_when_the_first_call_is_cut_short_after_a_track_was_analysed(
    fresh: Library, library_method: Method, monkeypatch: pytest.MonkeyPatch
) -> None:
    attach_vector = Library._attach_vector
    stored: list[str | int] = []

    def fail_after_the_first(self: Library, key: str | int, vector: mx.array) -> None:
        # Vectors are handed over one at a time, on the thread that asked for the analysis.
        if stored:
            raise RuntimeError("the vector could not be stored")
        attach_vector(self, key, vector)
        stored.append(key)

    monkeypatch.setattr(Library, "_attach_vector", fail_after_the_first)
    with pytest.raises(RuntimeError):
        fresh.analyze(method=library_method)
    assert fresh.method == library_method


def test_library_has_no_method_when_the_first_call_is_cut_short_before_a_track_was_analysed(
    fresh: Library, library_method: Method, decode_as: DecodeAs
) -> None:
    # No file is named, so decoding the first track ends the call with a KeyError.
    decode_as({})
    with pytest.raises(KeyError):
        fresh.analyze(method=library_method)
    assert fresh.method is None


def test_adding_a_track_leaves_the_method_as_it_was(lib: Library, library_method: Method) -> None:
    assert lib.method == library_method


# A call that names no method.


def test_without_a_method_the_pending_tracks_are_analysed_with_the_library_method(
    lib: Library,
    fake_method: FakeMethod,
    register_method: RegisterMethod,
    check_matches: CheckMatches,
) -> None:
    # Analysed with the package default, "new" would have the scores -0.36 and -0.48.
    register_method(DEFAULT_METHOD_NAME, lambda: fake_method(scale=-2.0))
    lib.analyze()
    check_matches(lib.similar("new"), ["right", "left"], [0.48, 0.36])


def test_without_a_method_the_library_keeps_its_method(
    lib: Library,
    library_method: Method,
    fake_method: FakeMethod,
    register_method: RegisterMethod,
) -> None:
    register_method(DEFAULT_METHOD_NAME, lambda: fake_method(scale=-2.0))
    lib.analyze()
    assert lib.method == library_method


def test_without_a_method_a_library_that_has_none_takes_the_package_default(
    fresh: Library, fake_method: FakeMethod, register_method: RegisterMethod
) -> None:
    register_method(DEFAULT_METHOD_NAME, lambda: fake_method(name=DEFAULT_METHOD_NAME))
    fresh.analyze()
    assert fresh.method == fake_method(name=DEFAULT_METHOD_NAME)


# A call that names the library method.


def test_equal_method_that_is_another_object_analyses_the_pending_tracks(
    lib: Library, library_method: Method, fake_method: FakeMethod
) -> None:
    equal = fake_method()
    assert equal is not library_method
    assert lib.analyze(method=equal).analyzed == ["new"]


def test_name_that_stands_for_the_library_method_analyses_the_pending_tracks(
    lib: Library, fake_method: FakeMethod, register_method: RegisterMethod
) -> None:
    register_method("fake", fake_method)
    assert lib.analyze(method="fake").analyzed == ["new"]


def test_library_keeps_its_method_when_it_is_named_again(
    lib: Library, library_method: Method, fake_method: FakeMethod
) -> None:
    lib.analyze(method=fake_method())
    assert lib.method == library_method


def test_library_method_stays_that_of_the_first_analysis_when_an_equal_method_is_named(
    lib: Library, library_method: Method, fake_method: FakeMethod
) -> None:
    # The size of a batch takes no part in whether two methods are equal.
    equal = fake_method(batch_size=library_method.batch_size + 1)
    assert equal == library_method
    lib.analyze(method=equal)
    kept = lib.method
    assert kept is not None
    assert kept.batch_size == library_method.batch_size


# A call that names another method.


@DIFFERENCES
def test_another_method_raises_method_mismatch_error(
    lib: Library, fake_method: FakeMethod, difference: dict[str, Any]
) -> None:
    with pytest.raises(MethodMismatchError):
        lib.analyze(method=fake_method(**difference))


def test_name_that_stands_for_another_method_raises_method_mismatch_error(
    lib: Library, fake_method: FakeMethod, register_method: RegisterMethod
) -> None:
    register_method("other", lambda: fake_method(name="other"))
    with pytest.raises(MethodMismatchError):
        lib.analyze(method="other")


@DIFFERENCES
def test_another_method_decodes_nothing(
    lib: Library, fake_method: FakeMethod, difference: dict[str, Any], decode_as: DecodeAs
) -> None:
    decoded = decode_as(SAMPLES)
    with pytest.raises(MethodMismatchError):
        lib.analyze(method=fake_method(**difference))
    assert decoded == []


@DIFFERENCES
def test_another_method_leaves_the_pending_tracks_pending(
    lib: Library, fake_method: FakeMethod, difference: dict[str, Any], tmp_path: Path
) -> None:
    with pytest.raises(MethodMismatchError):
        lib.analyze(method=fake_method(**difference))
    assert lib.pending() == {"new": tmp_path.resolve() / "new.flac"}


@DIFFERENCES
def test_another_method_leaves_the_search_results_as_they_were(
    lib: Library,
    fake_method: FakeMethod,
    difference: dict[str, Any],
    check_matches: CheckMatches,
) -> None:
    with pytest.raises(MethodMismatchError):
        lib.analyze(method=fake_method(**difference))
    check_matches(lib.similar("left"), ["right"], [0.96])
    check_matches(lib.similar("right"), ["left"], [0.96])


@DIFFERENCES
def test_another_method_leaves_the_library_method_as_it_was(
    lib: Library, library_method: Method, fake_method: FakeMethod, difference: dict[str, Any]
) -> None:
    with pytest.raises(MethodMismatchError):
        lib.analyze(method=fake_method(**difference))
    assert lib.method == library_method


@DIFFERENCES
def test_another_method_leaves_the_library_valid(
    lib: Library,
    fake_method: FakeMethod,
    difference: dict[str, Any],
    check_bookkeeping: CheckBookkeeping,
) -> None:
    with pytest.raises(MethodMismatchError):
        lib.analyze(method=fake_method(**difference))
    check_bookkeeping(lib)


def test_library_method_is_accepted_after_another_method_was_turned_away(
    lib: Library, library_method: Method, fake_method: FakeMethod
) -> None:
    with pytest.raises(MethodMismatchError):
        lib.analyze(method=fake_method(name="other"))
    assert lib.analyze(method=library_method).analyzed == ["new"]


# What the error says.


def test_mismatch_message_names_both_methods(lib: Library, fake_method: FakeMethod) -> None:
    with pytest.raises(MethodMismatchError) as raised:
        lib.analyze(method=fake_method(name="other"))
    assert "'fake'" in str(raised.value)
    assert "'other'" in str(raised.value)


def test_mismatch_message_shows_the_setting_that_differs(
    lib: Library, fake_method: FakeMethod
) -> None:
    with pytest.raises(MethodMismatchError) as raised:
        lib.analyze(method=fake_method(scale=-2.0))
    assert "scale=2.0" in str(raised.value)
    assert "scale=-2.0" in str(raised.value)


def test_mismatch_message_shows_both_versions(lib: Library, fake_method: FakeMethod) -> None:
    with pytest.raises(MethodMismatchError) as raised:
        lib.analyze(method=fake_method(version=2))
    assert "version 1" in str(raised.value)
    assert "version 2" in str(raised.value)


def test_mismatch_message_says_how_the_method_of_a_library_is_changed(
    lib: Library, fake_method: FakeMethod
) -> None:
    with pytest.raises(MethodMismatchError, match="force=True"):
        lib.analyze(method=fake_method(name="other"))


# When the mismatch is looked for.


@DIFFERENCES
def test_another_method_raises_method_mismatch_error_when_nothing_is_pending(
    lib: Library, fake_method: FakeMethod, difference: dict[str, Any]
) -> None:
    lib.remove("new")
    with pytest.raises(MethodMismatchError):
        lib.analyze(method=fake_method(**difference))


def test_name_that_stands_for_another_method_raises_when_nothing_is_pending(
    lib: Library, fake_method: FakeMethod, register_method: RegisterMethod
) -> None:
    register_method("other", lambda: fake_method(name="other"))
    lib.remove("new")
    with pytest.raises(MethodMismatchError):
        lib.analyze(method="other")


def test_no_method_named_is_no_mismatch_when_the_package_default_is_another_method(
    lib: Library, fake_method: FakeMethod, register_method: RegisterMethod
) -> None:
    register_method(DEFAULT_METHOD_NAME, lambda: fake_method(name=DEFAULT_METHOD_NAME))
    lib.remove("new")
    assert lib.analyze().analyzed == []


@pytest.mark.parametrize(
    ("workers", "error"), [(1.5, TypeError), (0, ValueError)], ids=["wrong type", "below 1"]
)
def test_malformed_workers_is_reported_before_a_mismatch(
    lib: Library, fake_method: FakeMethod, workers: Any, error: type[Exception]
) -> None:
    with pytest.raises(error):
        lib.analyze(workers=workers, method=fake_method(name="other"))


@pytest.mark.parametrize(
    ("method", "error"),
    [(3, TypeError), ("no-such-method", ValueError)],
    ids=["method of a wrong type", "unknown method"],
)
def test_method_that_cannot_be_read_is_reported_as_such_by_an_analysed_library(
    lib: Library, method: Any, error: type[Exception]
) -> None:
    with pytest.raises(error):
        lib.analyze(method=method)


def test_mismatch_is_reported_before_missing_ffmpeg(
    lib: Library, fake_method: FakeMethod, put_ffmpeg_at: PutFfmpegAt
) -> None:
    put_ffmpeg_at(None)
    with pytest.raises(MethodMismatchError):
        lib.analyze(method=fake_method(name="other"))


def test_missing_ffmpeg_is_reported_when_the_library_method_is_named(
    lib: Library, library_method: Method, put_ffmpeg_at: PutFfmpegAt
) -> None:
    put_ffmpeg_at(None)
    with pytest.raises(MissingDependencyError):
        lib.analyze(method=library_method)


# A library that loses its analysed tracks.


@LOSSES
def test_library_without_an_analysed_track_has_no_method_again(
    lib: Library, lose: Callable[[Library], None]
) -> None:
    lose(lib)
    assert lib.method is None


@PARTIAL_LOSSES
def test_library_keeps_its_method_while_one_analysed_track_is_left(
    lib: Library, library_method: Method, lose_one: Callable[[Library], object]
) -> None:
    lose_one(lib)
    assert lib.method == library_method


def test_set_path_that_keeps_the_analysis_keeps_the_method(
    lib: Library, library_method: Method
) -> None:
    lib.set_path("left", "0.flac", keep_analysis=True)
    lib.set_path("right", "1.flac", keep_analysis=True)
    assert lib.method == library_method


def test_library_keeps_its_method_when_its_vector_store_is_compacted(
    lib: Library, library_method: Method, stored_rows: StoredRows
) -> None:
    lib.analyze(method=library_method)
    lib.remove("left")
    lib.remove("right")
    # Two of three rows were dead, so the store was rebuilt around the one that is left.
    assert stored_rows(lib) == 1
    assert lib.method == library_method


@LOSSES
@DIFFERENCES
def test_library_that_lost_its_method_takes_another_method(
    lib: Library,
    lose: Callable[[Library], None],
    fake_method: FakeMethod,
    difference: dict[str, Any],
) -> None:
    lose(lib)
    other = fake_method(**difference)
    lib.analyze(method=other)
    assert lib.method == other


@LOSSES
def test_library_that_lost_its_method_analyses_its_pending_tracks_with_another_method(
    lib: Library, lose: Callable[[Library], None], fake_method: FakeMethod
) -> None:
    lose(lib)
    report = lib.analyze(method=fake_method(name="other"))
    assert report.analyzed == list(lib)
    assert report.failed == {}


@LOSSES
def test_library_that_lost_its_method_takes_a_method_whose_vectors_have_another_length(
    lib: Library,
    lose: Callable[[Library], None],
    fake_method: FakeMethod,
    check_matches: CheckMatches,
) -> None:
    lose(lib)
    # In slices of one sample, "new" has the vector 2, 0, 4 over 3, which is one value: the
    # mean of its samples, doubled. Every vector of one positive value has the score 1 with
    # every other.
    lib.analyze(method=fake_method(length=1))
    assert lib.pending() == {}
    assert [match.score for match in lib.similar("new")] == pytest.approx(
        [1.0] * (len(lib) - 1), abs=TOLERANCE
    )


@LOSSES
def test_library_that_lost_its_method_takes_the_package_default_when_none_is_named(
    lib: Library,
    lose: Callable[[Library], None],
    fake_method: FakeMethod,
    register_method: RegisterMethod,
) -> None:
    register_method(DEFAULT_METHOD_NAME, lambda: fake_method(name=DEFAULT_METHOD_NAME))
    lose(lib)
    lib.analyze()
    assert lib.method == fake_method(name=DEFAULT_METHOD_NAME)


@DIFFERENCES
def test_library_whose_first_analysis_failed_for_every_track_takes_another_method(
    fresh: Library,
    library_method: Method,
    fake_method: FakeMethod,
    difference: dict[str, Any],
    decode_as: DecodeAs,
) -> None:
    decode_as(
        {
            "0.flac": AudioDecodeError("0.flac could not be decoded"),
            "1.flac": AudioDecodeError("1.flac could not be decoded"),
        }
    )
    fresh.analyze(method=library_method)
    decode_as(SAMPLES)
    other = fake_method(**difference)
    fresh.analyze(method=other)
    assert fresh.method == other


# A library that was loaded from a file.


def test_loaded_library_analyses_its_pending_tracks_with_the_method_it_was_analysed_with(
    lib: Library,
    library_method: Method,
    fake_method: FakeMethod,
    register_method: RegisterMethod,
    check_matches: CheckMatches,
) -> None:
    # A file can only be loaded while the name of its method is registered.
    register_method("fake", fake_method)
    lib.save("library.mms")
    loaded = Library.load("library.mms")
    assert loaded.analyze(method=library_method).analyzed == ["new"]
    check_matches(loaded.similar("new"), ["right", "left"], [0.48, 0.36])

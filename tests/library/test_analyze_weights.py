"""Looking for the files of a method before a library is analysed with it.

No test here decodes anything, starts a program, needs a model or uses the network. What
decodes a track is a stand-in that gives each file the samples a test chose for it, ffmpeg
counts as installed unless a test says it is missing, and the methods are stand-ins too. The
files a method needs are a few bytes that this file states, with hashes worked out from them,
and the cache they belong in is a folder inside the temporary folder of the test. Every test
runs inside that temporary folder, so the paths of the tracks are written relative to it.

The stand-in method cuts the samples of a track into slices of three, doubles every value and
gives the track the mean of its slices. Every track here has one slice, so its vector is
twice its samples. The stand-in never reads the files it declares: the tests are about
whether an analysis is let through, not about what the files are for.
"""

import hashlib
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import pytest

from mlx_music_similarity import (
    Library,
    Match,
    MethodMismatchError,
    MissingDependencyError,
    MissingWeightsError,
    download,
)
from mlx_music_similarity.assets._download import Asset
from mlx_music_similarity.methods._base import DEFAULT_METHOD_NAME, Method

# The types of the helpers that the conftest files hand out.
type FakeMethod = Callable[..., Method]
type RegisterMethod = Callable[[str, Callable[[], Method]], None]
type PutFfmpegAt = Callable[[str | None], None]
type FetchAs = Callable[[Mapping[str, bytes | BaseException]], list[str]]
type PlaceFile = Callable[[Method, str, bytes], Path]
type DecodeAs = Callable[[Mapping[str, list[float] | Exception]], list[Path]]
type LibraryOf = Callable[[Iterable[str | int]], Library]
type CheckMatches = Callable[[list[Match], list[str | int], list[float]], None]
type CheckBookkeeping = Callable[[Library], None]

# What the two files of a method hold, what they are called, where they are fetched from,
# and the assets that pin them.
WEIGHTS = b"the weights of a model"
LABELS = b"the names of what the model tells apart"
WEIGHTS_NAME = "model.safetensors"
LABELS_NAME = "labels.json"
WEIGHTS_ADDRESS = "https://example.org/files/model.safetensors"
LABELS_ADDRESS = "https://example.org/files/labels.json"
ASSETS = [
    Asset(name=WEIGHTS_NAME, url=WEIGHTS_ADDRESS, sha256=hashlib.sha256(WEIGHTS).hexdigest()),
    Asset(name=LABELS_NAME, url=LABELS_ADDRESS, sha256=hashlib.sha256(LABELS).hexdigest()),
]

# What is found at the two addresses when the files are fetched.
FOUND: dict[str, bytes | BaseException] = {WEIGHTS_ADDRESS: WEIGHTS, LABELS_ADDRESS: LABELS}

NOTICE = "These files may be used on the terms of their licence."

# What decoding gives for each file the tests make. `library_of` names the files of its
# tracks `0.flac` and `1.flac`, and the track that is added later has `new.flac`. The vectors
# point along 3, 4, 0 and 4, 3, 0 and 3, 0, 4, so the score of the first two is
# 24 / 25 = 0.96.
SAMPLES: dict[str, list[float] | Exception] = {
    "0.flac": [1.5, 2.0, 0.0],
    "1.flac": [2.0, 1.5, 0.0],
    "new.flac": [1.5, 0.0, 2.0],
}

# The file a library is saved to, in the working folder.
SAVED = Path("library.mms")

# The types of the helpers below.
type PlaceFiles = Callable[[Method], list[Path]]


@pytest.fixture(autouse=True)
def every_file_decodes(decode_as: DecodeAs) -> None:
    """Have each file of these tests decode to its samples, with ffmpeg counted as installed.

    A test that wants to see what was decoded sets up a stand-in of its own in place of this
    one.
    """
    decode_as(SAMPLES)


@pytest.fixture
def needy(fake_method: FakeMethod) -> Method:
    """A method that needs both files: the stand-in as it comes, called "fake", at version 1.

    No file of it is in the cache until a test puts one there.
    """
    return fake_method(assets=ASSETS, licence_notice=NOTICE)


@pytest.fixture
def plain(fake_method: FakeMethod) -> Method:
    """A method that needs no file, and that is another method than `needy` by its name."""
    return fake_method(name="plain")


@pytest.fixture
def place_files(place_file: PlaceFile) -> PlaceFiles:
    """Give a function that puts both files of a method into its folder by hand, intact.

    It returns the paths of the two files, the weights first.
    """

    def place_files(method: Method) -> list[Path]:
        return [
            place_file(method, WEIGHTS_NAME, WEIGHTS),
            place_file(method, LABELS_NAME, LABELS),
        ]

    return place_files


@pytest.fixture
def fresh(library_of: LibraryOf) -> Library:
    """A library that has never been analysed: the pending tracks "a" and "b"."""
    return library_of(["a", "b"])


@pytest.fixture
def lib(fresh: Library, plain: Method) -> Library:
    """A library analysed with `plain`: "a" and "b", each the other's only match at 0.96."""
    fresh.analyze(method=plain)
    return fresh


@pytest.fixture
def stranded(fresh: Library, needy: Method, place_files: PlaceFiles) -> Library:
    """A library analysed with `needy`, whose files have gone from the cache since then.

    "a" and "b" are analysed, each the other's only match at 0.96, and nothing is pending.
    """
    files = place_files(needy)
    fresh.analyze(method=needy)
    for file in files:
        file.unlink()
    return fresh


@pytest.fixture
def outdated(fresh: Library, fake_method: FakeMethod, register_method: RegisterMethod) -> Library:
    """A library loaded from a file whose method is at an earlier version than the package has.

    "a" and "b" were analysed with version 1 of the method "fake", which needed no file, and
    each is the other's only match at 0.96. Nothing is pending. By the time the file is
    loaded, the name stands for version 2, which needs both files. None is in the cache.
    """
    register_method("fake", fake_method)
    fresh.analyze(method="fake")
    fresh.save(SAVED)
    register_method("fake", lambda: fake_method(version=2, assets=ASSETS))
    return Library.load(SAVED)


def add_new(library: Library) -> None:
    """Add the track "new" to a library, with a file of its own. It is pending."""
    Path("new.flac").touch()
    library.add_track("new.flac", key="new")


# A method whose files are not there.


def test_absent_files_raise_missing_weights_error(fresh: Library, needy: Method) -> None:
    with pytest.raises(MissingWeightsError):
        fresh.analyze(method=needy)


def test_one_absent_file_of_two_raises_missing_weights_error(
    fresh: Library, needy: Method, place_file: PlaceFile
) -> None:
    place_file(needy, WEIGHTS_NAME, WEIGHTS)
    with pytest.raises(MissingWeightsError):
        fresh.analyze(method=needy)


def test_file_with_other_bytes_raises_missing_weights_error(
    fresh: Library, needy: Method, place_file: PlaceFile
) -> None:
    place_file(needy, WEIGHTS_NAME, WEIGHTS)
    place_file(needy, LABELS_NAME, LABELS + b"!")
    with pytest.raises(MissingWeightsError):
        fresh.analyze(method=needy)


def test_method_given_by_name_needs_its_files(
    fresh: Library, needy: Method, register_method: RegisterMethod
) -> None:
    register_method("fake", lambda: needy)
    with pytest.raises(MissingWeightsError):
        fresh.analyze(method="fake")


def test_package_default_needs_its_files_when_no_method_is_named(
    fresh: Library, fake_method: FakeMethod, register_method: RegisterMethod
) -> None:
    register_method(
        DEFAULT_METHOD_NAME, lambda: fake_method(name=DEFAULT_METHOD_NAME, assets=ASSETS)
    )
    with pytest.raises(MissingWeightsError):
        fresh.analyze()


def test_library_method_needs_its_files_when_they_went_missing_after_an_analysis(
    stranded: Library,
) -> None:
    add_new(stranded)
    with pytest.raises(MissingWeightsError):
        stranded.analyze()


def test_message_says_which_method_lacks_which_file_and_how_to_fetch_it(
    fresh: Library, needy: Method, place_file: PlaceFile, temporary_cache: Path
) -> None:
    place_file(needy, WEIGHTS_NAME, WEIGHTS)
    with pytest.raises(MissingWeightsError) as raised:
        fresh.analyze(method=needy)
    message = str(raised.value)
    assert "'fake'" in message
    assert str(temporary_cache / "fake" / "1" / LABELS_NAME) in message
    assert "mlx-music-similarity download fake" in message
    assert 'download("fake")' in message


def test_absent_files_are_reported_before_any_track_is_decoded(
    fresh: Library, needy: Method, decode_as: DecodeAs
) -> None:
    decoded = decode_as(SAMPLES)
    with pytest.raises(MissingWeightsError):
        fresh.analyze(method=needy)
    assert decoded == []


def test_absent_files_leave_every_track_pending_and_the_library_without_a_method(
    fresh: Library, needy: Method
) -> None:
    with pytest.raises(MissingWeightsError):
        fresh.analyze(method=needy)
    assert list(fresh.pending()) == ["a", "b"]
    assert fresh.method is None


def test_absent_files_leave_the_analysed_tracks_with_their_vectors_and_the_pending_one_pending(
    stranded: Library, needy: Method, check_matches: CheckMatches
) -> None:
    add_new(stranded)
    with pytest.raises(MissingWeightsError):
        stranded.analyze()
    check_matches(stranded.similar("a"), ["b"], [0.96])
    assert list(stranded.pending()) == ["new"]
    assert stranded.method == needy


# A forced call with another method, which would discard every vector before it decodes.


def test_forced_call_with_another_method_raises_when_its_files_are_absent(
    lib: Library, needy: Method
) -> None:
    with pytest.raises(MissingWeightsError):
        lib.analyze(method=needy, force=True)


def test_forced_call_with_another_method_keeps_every_vector_when_its_files_are_absent(
    lib: Library, needy: Method, check_matches: CheckMatches
) -> None:
    with pytest.raises(MissingWeightsError):
        lib.analyze(method=needy, force=True)
    assert lib.pending() == {}
    check_matches(lib.similar("a"), ["b"], [0.96])
    check_matches(lib.similar("b"), ["a"], [0.96])


def test_forced_call_with_another_method_keeps_the_library_method_when_its_files_are_absent(
    lib: Library, needy: Method, plain: Method
) -> None:
    with pytest.raises(MissingWeightsError):
        lib.analyze(method=needy, force=True)
    assert lib.method == plain


def test_forced_call_with_another_method_leaves_the_library_valid_when_its_files_are_absent(
    lib: Library, needy: Method, check_bookkeeping: CheckBookkeeping
) -> None:
    with pytest.raises(MissingWeightsError):
        lib.analyze(method=needy, force=True)
    check_bookkeeping(lib)


def test_forced_call_with_another_method_decodes_nothing_when_its_files_are_absent(
    lib: Library, needy: Method, decode_as: DecodeAs
) -> None:
    decoded = decode_as(SAMPLES)
    with pytest.raises(MissingWeightsError):
        lib.analyze(method=needy, force=True)
    assert decoded == []


def test_forced_call_with_the_library_method_keeps_every_vector_when_its_files_are_absent(
    stranded: Library, needy: Method, check_matches: CheckMatches
) -> None:
    with pytest.raises(MissingWeightsError):
        stranded.analyze(force=True)
    assert stranded.pending() == {}
    check_matches(stranded.similar("a"), ["b"], [0.96])
    assert stranded.method == needy


# A method whose files are there.


def test_files_put_in_place_by_hand_let_the_tracks_be_analysed(
    fresh: Library, needy: Method, place_files: PlaceFiles
) -> None:
    place_files(needy)
    report = fresh.analyze(method=needy)
    assert report.analyzed == ["a", "b"]
    assert report.failed == {}


def test_files_fetched_by_download_let_the_tracks_be_analysed_and_matched(
    fresh: Library, needy: Method, fetch_as: FetchAs, check_matches: CheckMatches
) -> None:
    fetch_as(FOUND)
    download(needy)
    assert fresh.analyze(method=needy).analyzed == ["a", "b"]
    check_matches(fresh.similar("a"), ["b"], [0.96])


def test_call_that_was_turned_away_goes_through_after_the_download_its_message_names(
    fresh: Library, needy: Method, register_method: RegisterMethod, fetch_as: FetchAs
) -> None:
    register_method("fake", lambda: needy)
    fetch_as(FOUND)
    with pytest.raises(MissingWeightsError, match='download\\("fake"\\)'):
        fresh.analyze(method="fake")
    download("fake")
    assert fresh.analyze(method="fake").analyzed == ["a", "b"]


def test_forced_call_with_another_method_gives_the_library_that_method_when_its_files_are_there(
    lib: Library, needy: Method, place_files: PlaceFiles
) -> None:
    place_files(needy)
    assert lib.analyze(method=needy, force=True).analyzed == ["a", "b"]
    assert lib.method == needy


def test_method_that_needs_no_file_analyses_the_tracks_with_no_file_looked_at(
    fresh: Library, plain: Method, checked_files: list[Path]
) -> None:
    assert fresh.analyze(method=plain).analyzed == ["a", "b"]
    assert checked_files == []


def test_each_file_is_looked_at_once_in_a_call_and_not_once_for_each_track(
    fresh: Library, needy: Method, place_files: PlaceFiles, checked_files: list[Path]
) -> None:
    files = place_files(needy)
    assert fresh.analyze(method=needy).analyzed == ["a", "b"]
    assert checked_files == files


# The files are looked for last.


@pytest.mark.parametrize(
    ("arguments", "error"),
    [({"workers": 0}, ValueError), ({"workers": 1.5}, TypeError), ({"force": "yes"}, TypeError)],
    ids=["workers below 1", "workers of a wrong type", "force of a wrong type"],
)
def test_malformed_call_is_reported_before_absent_files(
    fresh: Library, needy: Method, arguments: dict[str, Any], error: type[Exception]
) -> None:
    with pytest.raises(error):
        fresh.analyze(method=needy, **arguments)


def test_mismatch_is_reported_before_absent_files(lib: Library, needy: Method) -> None:
    add_new(lib)
    with pytest.raises(MethodMismatchError):
        lib.analyze(method=needy)


def test_mismatch_for_a_library_of_another_version_is_reported_before_absent_files(
    outdated: Library,
) -> None:
    add_new(outdated)
    with pytest.raises(MethodMismatchError):
        outdated.analyze()


def test_missing_ffmpeg_is_reported_before_absent_files(
    fresh: Library, needy: Method, put_ffmpeg_at: PutFfmpegAt
) -> None:
    put_ffmpeg_at(None)
    with pytest.raises(MissingDependencyError):
        fresh.analyze(method=needy)


# Nothing to analyse.


@pytest.mark.parametrize("force", [False, True], ids=["not forced", "forced"])
def test_absent_files_are_no_error_for_a_library_without_tracks(needy: Method, force: bool) -> None:
    report = Library().analyze(method=needy, force=force)
    assert report.analyzed == []
    assert report.failed == {}


@pytest.mark.parametrize("named", [False, True], ids=["no method named", "the method named"])
def test_absent_files_are_no_error_when_no_track_is_pending(
    stranded: Library, needy: Method, named: bool
) -> None:
    report = stranded.analyze(method=needy if named else None)
    assert report.analyzed == []
    assert report.failed == {}


def test_no_file_is_looked_at_when_no_track_is_pending(
    fresh: Library, needy: Method, place_files: PlaceFiles, checked_files: list[Path]
) -> None:
    place_files(needy)
    fresh.analyze(method=needy)
    del checked_files[:]
    fresh.analyze(method=needy)
    assert checked_files == []


# A library saved under another version of its method than the package has.


def test_forced_call_on_a_library_of_another_version_needs_the_files_of_the_current_version(
    outdated: Library, fake_method: FakeMethod, place_files: PlaceFiles, temporary_cache: Path
) -> None:
    # The folder of the version the library was saved under is not where they are looked for.
    place_files(fake_method(version=1))
    with pytest.raises(MissingWeightsError) as raised:
        outdated.analyze(force=True)
    assert str(temporary_cache / "fake" / "2" / WEIGHTS_NAME) in str(raised.value)


def test_forced_call_on_a_library_of_another_version_runs_with_the_files_of_the_current_version(
    outdated: Library, fake_method: FakeMethod, place_files: PlaceFiles
) -> None:
    place_files(fake_method(version=2))
    assert outdated.analyze(force=True).analyzed == ["a", "b"]
    assert outdated.method == fake_method(version=2)


def test_library_of_another_version_keeps_its_vectors_and_its_method_when_the_files_are_absent(
    outdated: Library, fake_method: FakeMethod, check_matches: CheckMatches
) -> None:
    with pytest.raises(MissingWeightsError):
        outdated.analyze(force=True)
    assert outdated.pending() == {}
    check_matches(outdated.similar("a"), ["b"], [0.96])
    assert outdated.method == fake_method(version=1)

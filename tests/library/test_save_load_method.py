"""The method of a library in its file: what is saved of it, and what a load makes of that.

No test here decodes anything, starts a program or needs a model. What decodes a track is a
stand-in that gives each file the samples a test chose for it, ffmpeg counts as installed,
and the methods are stand-ins too. Every test runs inside a temporary folder, so the paths
here are written relative to it.

The stand-in method cuts the samples of a track into slices of three, multiplies every value
by its scale and gives the track the mean of its slices. Every track here has one slice, so
its vector is its samples times the scale. The method is registered under the name "fake",
through a helper that takes the name away again when the test ends. A file that records
another version than the package has is made without editing it: the library is saved while
the name stands for one version, and loaded once it stands for another.
"""

import json
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

import mlx.core as mx
import pytest

from mlx_music_similarity import Library, LibraryFormatError, Match, MethodMismatchError
from mlx_music_similarity._mlx import load_safetensors
from mlx_music_similarity.methods._base import Method

# The types of the helpers that the conftest files hand out.
type FakeMethod = Callable[..., Method]
type RegisterMethod = Callable[[str, Callable[[], Method]], None]
type PutFfmpegAt = Callable[[str | None], None]
type DecodeAs = Callable[[Mapping[str, list[float] | Exception]], list[Path]]
type LibraryOf = Callable[[Iterable[str | int]], Library]
type Rewritten = Callable[[Path, Mapping[str, str]], Path]
type CheckMatches = Callable[[list[Match], list[str | int], list[float]], None]

# The samples of three tracks, of one slice each. Whatever they are multiplied by, as long as
# it is above zero, the vectors point along 3, 4, 0 and 4, 3, 0 and 3, 0, 4. So the score of
# the first two is 24 / 25 = 0.96, and the third has 9 / 25 = 0.36 with the first and
# 12 / 25 = 0.48 with the second.
LEFT = [1.5, 2.0, 0.0]
RIGHT = [2.0, 1.5, 0.0]
NEW = [1.5, 0.0, 2.0]

# What decoding gives for each file the tests make. `library_of` names the files of its
# tracks `0.flac` and `1.flac`, and the track that is added later has `new.flac`.
SAMPLES: dict[str, list[float] | Exception] = {"0.flac": LEFT, "1.flac": RIGHT, "new.flac": NEW}

# The file the libraries of these tests are saved to, in the working folder.
SAVED = Path("library.mms")

# The version of the stand-in method that the package has in the tests of a library saved
# under another one.
CURRENT = 2


@pytest.fixture(autouse=True)
def every_file_decodes(decode_as: DecodeAs) -> None:
    """Have each file of these tests decode to its samples, with ffmpeg counted as installed.

    A test that wants to see what was decoded, or wants decoding to fail, sets up a stand-in
    of its own in place of this one.
    """
    decode_as(SAMPLES)


@pytest.fixture(autouse=True)
def fake_is_registered(fake_method: FakeMethod, register_method: RegisterMethod) -> None:
    """Have the name "fake" stand for the stand-in method as it comes, which is at version 1.

    A test that wants the name to stand for something else registers it again.
    """
    register_method("fake", fake_method)


@pytest.fixture
def fresh(library_of: LibraryOf) -> Library:
    """A library that has never been analysed: the pending tracks "left" and "right"."""
    return library_of(["left", "right"])


@pytest.fixture
def lib(fresh: Library, fake_method: FakeMethod) -> Library:
    """A library whose two tracks were analysed with the stand-in set up in its own way.

    Neither setting has its default value: the slices are of three samples as always, which
    is given in full, and the scale is a half.
    """
    fresh.analyze(method=fake_method(length=3, scale=0.5))
    return fresh


def add_new(library: Library) -> None:
    """Add the track "new", which is pending, to a library."""
    Path("new.flac").touch()
    library.add_track("new.flac", key="new")


def round_trip(library: Library) -> Library:
    """Save the library and return what is loaded from the file."""
    library.save(SAVED)
    return Library.load(SAVED)


def method_entry(library: Library) -> str:
    """Save the library and return what the header of the file gives as its method."""
    library.save(SAVED)
    _, metadata = load_safetensors(SAVED)
    return metadata["method"]


def entry(name: object = "fake", version: object = 1, settings: object = None) -> str:
    """Write a method as the header of a file gives it, with any part replaced by a wrong one."""
    return json.dumps(
        {"name": name, "version": version, "settings": {} if settings is None else settings}
    )


# What is written.


def test_header_gives_the_method_as_json_with_its_name_version_and_settings(lib: Library) -> None:
    # A half is the same number however it is written, so nothing is lost by `==` here.
    assert json.loads(method_entry(lib)) == {
        "name": "fake",
        "version": 1,
        "settings": {"length": 3, "scale": 0.5},
    }


def test_header_gives_no_method_for_a_library_that_was_never_analysed(fresh: Library) -> None:
    assert method_entry(fresh) == "null"


def test_header_gives_no_method_once_no_track_is_analysed_any_more(lib: Library) -> None:
    lib.set_paths({"left": "0.flac", "right": "1.flac"})
    assert method_entry(lib) == "null"


def test_format_version_is_the_same_with_a_method_in_the_header(lib: Library) -> None:
    lib.save(SAVED)
    _, metadata = load_safetensors(SAVED)
    assert metadata["format_version"] == "1"


def test_saving_leaves_the_method_of_the_library_as_it_was(
    lib: Library, fake_method: FakeMethod
) -> None:
    lib.save(SAVED)
    assert lib.method == fake_method(length=3, scale=0.5)


# What is loaded.


def test_loaded_library_has_a_method_equal_to_that_of_the_saved_one(lib: Library) -> None:
    loaded = round_trip(lib)
    assert loaded.method is not None
    assert loaded.method == lib.method


def test_loaded_method_hashes_the_same_as_the_saved_one(lib: Library) -> None:
    assert hash(round_trip(lib).method) == hash(lib.method)


def test_loaded_method_has_the_name_of_the_saved_one(
    fresh: Library, fake_method: FakeMethod, register_method: RegisterMethod
) -> None:
    register_method("in-threes", lambda: fake_method(name="in-threes"))
    fresh.analyze(method="in-threes")
    loaded = round_trip(fresh).method
    assert loaded is not None
    assert loaded.name == "in-threes"


def test_loaded_method_has_the_version_of_the_saved_one(lib: Library) -> None:
    loaded = round_trip(lib).method
    assert loaded is not None
    assert loaded.version == 1


def test_loaded_method_has_the_settings_of_the_saved_one_and_not_the_defaults(
    lib: Library, fake_method: FakeMethod
) -> None:
    loaded = round_trip(lib).method
    assert loaded is not None
    assert loaded.settings["scale"] == pytest.approx(0.5, abs=1e-12)
    assert loaded != fake_method()


def test_int_setting_is_loaded_as_an_int_and_float_setting_as_a_float(lib: Library) -> None:
    loaded = round_trip(lib).method
    assert loaded is not None
    assert {name: type(value) for name, value in loaded.settings.items()} == {
        "length": int,
        "scale": float,
    }


@pytest.mark.parametrize("scale", [0.1, 1 / 3, 2.0, 2.5e-3], ids=repr)
def test_float_setting_is_loaded_as_exactly_the_number_it_was(
    fresh: Library, fake_method: FakeMethod, scale: float
) -> None:
    saved = fake_method(scale=scale)
    fresh.analyze(method=saved)
    # Two methods are equal only if their settings are the very same numbers, so this is
    # the comparison a library makes, and no tolerance belongs in it.
    assert round_trip(fresh).method == saved


def test_setting_the_file_leaves_out_takes_its_default(
    lib: Library, fake_method: FakeMethod, register_method: RegisterMethod
) -> None:
    lib.save(SAVED)
    # The method has a third setting now, which it did not have when the file was written.
    register_method("fake", lambda: fake_method(shortest=1))
    assert Library.load(SAVED).method == fake_method(length=3, scale=0.5, shortest=1)


def test_library_that_was_never_analysed_loads_without_a_method(fresh: Library) -> None:
    assert round_trip(fresh).method is None


def test_library_that_lost_its_analysed_tracks_loads_without_a_method(lib: Library) -> None:
    lib.set_paths({"left": "0.flac", "right": "1.flac"})
    assert round_trip(lib).method is None


def test_loaded_library_analyses_its_pending_tracks_when_no_method_is_named(
    lib: Library, check_matches: CheckMatches
) -> None:
    add_new(lib)
    loaded = round_trip(lib)
    assert loaded.analyze().analyzed == ["new"]
    check_matches(loaded.similar("new"), ["right", "left"], [0.48, 0.36])


def test_loaded_library_keeps_its_method_when_it_analyses_more_tracks(lib: Library) -> None:
    add_new(lib)
    loaded = round_trip(lib)
    loaded.analyze()
    assert loaded.method == lib.method


def test_loaded_library_turns_away_another_method(lib: Library, fake_method: FakeMethod) -> None:
    loaded = round_trip(lib)
    with pytest.raises(MethodMismatchError):
        loaded.analyze(method=fake_method())


# Files whose method cannot be made again.


def test_file_whose_method_has_a_name_that_is_not_registered_raises_library_format_error(
    fresh: Library, fake_method: FakeMethod
) -> None:
    fresh.analyze(method=fake_method(name="never-registered"))
    fresh.save(SAVED)
    with pytest.raises(LibraryFormatError):
        Library.load(SAVED)


def test_file_whose_method_has_a_setting_the_method_does_not_have_raises_library_format_error(
    fresh: Library, fake_method: FakeMethod
) -> None:
    # With `shortest` the stand-in has a third setting, which the registered one does not.
    fresh.analyze(method=fake_method(shortest=1))
    fresh.save(SAVED)
    with pytest.raises(LibraryFormatError):
        Library.load(SAVED)


def test_file_rewritten_with_a_well_formed_method_loads_with_that_method(
    lib: Library, fake_method: FakeMethod, rewritten: Rewritten
) -> None:
    # The check on the tests below: writing the method by hand is not what makes a file
    # unreadable.
    lib.save(SAVED)
    by_hand = rewritten(SAVED, {"method": entry(settings={"length": 3, "scale": 4.0})})
    assert Library.load(by_hand).method == fake_method(scale=4.0)


@pytest.mark.parametrize(
    "written",
    [
        "",
        '{"name": "fake", "version": 1, "settings": {}',
        "5",
        "true",
        '"fake"',
        '["fake", 1, {}]',
        "{}",
        '{"version": 1, "settings": {}}',
        '{"name": "fake", "settings": {}}',
        '{"name": "fake", "version": 1}',
        '{"name": "fake", "version": 1, "settings": null}',
        entry(name=5),
        entry(name=None),
        entry(name=["fake"]),
        entry(version="1"),
        entry(version=1.5),
        entry(version=1.0),
        entry(version=True),
        entry(version=None),
        entry(settings=[]),
        entry(settings=["length"]),
        entry(settings="length"),
        entry(settings=3),
    ],
    ids=[
        "empty",
        "cut short",
        "a number",
        "a boolean",
        "a string",
        "a list",
        "an empty object",
        "no name",
        "no version",
        "no settings",
        "settings null",
        "name a number",
        "name null",
        "name a list",
        "version a string",
        "version a fraction",
        "version a float",
        "version a boolean",
        "version null",
        "settings an empty list",
        "settings a list",
        "settings a string",
        "settings a number",
    ],
)
def test_file_whose_method_is_not_written_as_expected_raises_library_format_error(
    lib: Library, rewritten: Rewritten, written: str
) -> None:
    lib.save(SAVED)
    with pytest.raises(LibraryFormatError):
        Library.load(rewritten(SAVED, {"method": written}))


def test_file_whose_header_has_no_method_entry_raises_library_format_error(lib: Library) -> None:
    lib.save(SAVED)
    arrays, metadata = load_safetensors(SAVED)
    del metadata["method"]
    target = Path("no-method-entry.safetensors")
    mx.save_safetensors(str(target), arrays, metadata)
    with pytest.raises(LibraryFormatError):
        Library.load(target)


# A file that names a method although none of its tracks is analysed, which no save writes.


@pytest.fixture
def named_without_vectors(fresh: Library, rewritten: Rewritten) -> Library:
    """The library loaded from a file of two pending tracks whose header names a method."""
    fresh.save(SAVED)
    return Library.load(rewritten(SAVED, {"method": entry(settings={"scale": 0.5})}))


def test_file_that_names_a_method_without_an_analysed_track_loads_without_a_method(
    named_without_vectors: Library,
) -> None:
    assert named_without_vectors.method is None


def test_library_from_a_file_that_names_a_method_without_an_analysed_track_takes_any_method(
    named_without_vectors: Library, fake_method: FakeMethod
) -> None:
    other = fake_method(name="other")
    named_without_vectors.analyze(method=other)
    assert named_without_vectors.method == other


def test_file_that_names_an_unknown_method_without_an_analysed_track_raises_library_format_error(
    fresh: Library, rewritten: Rewritten
) -> None:
    fresh.save(SAVED)
    with pytest.raises(LibraryFormatError):
        Library.load(rewritten(SAVED, {"method": entry(name="never-registered")}))


# A library saved under another version of its method than the package has.


@pytest.fixture(params=[1, 3], ids=["saved under an earlier version", "saved under a later one"])
def saved_version(request: pytest.FixtureRequest) -> int:
    """The version of the method that the library of these tests was analysed and saved with."""
    version: int = request.param
    return version


@pytest.fixture
def other(
    fresh: Library, fake_method: FakeMethod, register_method: RegisterMethod, saved_version: int
) -> Library:
    """A library loaded from a file whose method is at another version than the package has.

    "left" and "right" were analysed with a scale of a half, under `saved_version`, and each
    is the other's only match, with the score 0.96. Nothing is pending. By the time the file
    is loaded, the name of the method stands for version 2 with its default settings.
    """
    register_method("fake", lambda: fake_method(version=saved_version))
    fresh.analyze(method=fake_method(version=saved_version, scale=0.5))
    fresh.save(SAVED)
    register_method("fake", lambda: fake_method(version=CURRENT))
    return Library.load(SAVED)


@pytest.fixture
def other_with_pending(other: Library) -> Library:
    """The same library with the track "new" added after loading, which is pending."""
    add_new(other)
    return other


# What a call passes as its method, by the name the tests below are listed under. A call
# asks for the method as the package has it by naming nothing, or by naming it: as a method
# with the settings of the library, or by its name, which stands for the default settings.
def method_argument(how: str, fake_method: FakeMethod) -> Method | str | None:
    """Return the `method` argument of a call that is made in the way `how` says."""
    if how == "no method":
        return None
    if how == "the current version as a method":
        return fake_method(version=CURRENT, scale=0.5)
    assert how == "the current version by name"
    return "fake"


NAMED_CALLS = ["the current version as a method", "the current version by name"]
ANY_CALL = pytest.mark.parametrize("how", ["no method", *NAMED_CALLS])
NAMED_CALL = pytest.mark.parametrize("how", NAMED_CALLS)


def test_library_saved_under_another_version_loads_with_the_version_it_was_saved_under(
    other: Library, fake_method: FakeMethod, saved_version: int
) -> None:
    assert other.method == fake_method(version=saved_version, scale=0.5)


def test_library_saved_under_another_version_loads_with_its_tracks_analysed(
    other: Library,
) -> None:
    assert list(other) == ["left", "right"]
    assert other.pending() == {}


def test_library_saved_under_another_version_answers_with_the_vectors_it_was_saved_with(
    other: Library, check_matches: CheckMatches
) -> None:
    check_matches(other.similar("left"), ["right"], [0.96])
    check_matches(other.similar("right"), ["left"], [0.96])


def test_library_saved_under_another_version_is_saved_again_under_that_version(
    other: Library, saved_version: int
) -> None:
    assert json.loads(method_entry(other))["version"] == saved_version


def test_library_saved_under_another_version_loads_again_as_it_is(
    other: Library, fake_method: FakeMethod, saved_version: int, check_matches: CheckMatches
) -> None:
    again = round_trip(other)
    assert again.method == fake_method(version=saved_version, scale=0.5)
    check_matches(again.similar("left"), ["right"], [0.96])


def test_track_can_be_removed_from_a_library_saved_under_another_version(
    other_with_pending: Library, fake_method: FakeMethod, saved_version: int
) -> None:
    other_with_pending.remove("left")
    assert list(other_with_pending) == ["right", "new"]
    assert other_with_pending.similar("right") == []
    assert other_with_pending.method == fake_method(version=saved_version, scale=0.5)


# Analysing more tracks of such a library, which is not possible.


@ANY_CALL
def test_analysis_raises_method_mismatch_error_when_a_track_is_pending(
    other_with_pending: Library, fake_method: FakeMethod, how: str
) -> None:
    with pytest.raises(MethodMismatchError):
        other_with_pending.analyze(method=method_argument(how, fake_method))


@ANY_CALL
def test_analysis_that_is_turned_away_decodes_nothing(
    other_with_pending: Library, fake_method: FakeMethod, how: str, decode_as: DecodeAs
) -> None:
    decoded = decode_as(SAMPLES)
    with pytest.raises(MethodMismatchError):
        other_with_pending.analyze(method=method_argument(how, fake_method))
    assert decoded == []


@ANY_CALL
def test_analysis_that_is_turned_away_leaves_the_pending_track_pending(
    other_with_pending: Library, fake_method: FakeMethod, how: str, tmp_path: Path
) -> None:
    with pytest.raises(MethodMismatchError):
        other_with_pending.analyze(method=method_argument(how, fake_method))
    assert other_with_pending.pending() == {"new": tmp_path.resolve() / "new.flac"}


@ANY_CALL
def test_analysis_that_is_turned_away_leaves_the_method_and_the_answers_as_they_were(
    other_with_pending: Library,
    fake_method: FakeMethod,
    how: str,
    saved_version: int,
    check_matches: CheckMatches,
) -> None:
    with pytest.raises(MethodMismatchError):
        other_with_pending.analyze(method=method_argument(how, fake_method))
    assert other_with_pending.method == fake_method(version=saved_version, scale=0.5)
    check_matches(other_with_pending.similar("left"), ["right"], [0.96])


@ANY_CALL
def test_mismatch_message_gives_the_version_of_the_library_and_that_of_the_package(
    other_with_pending: Library, fake_method: FakeMethod, how: str, saved_version: int
) -> None:
    with pytest.raises(MethodMismatchError) as raised:
        other_with_pending.analyze(method=method_argument(how, fake_method))
    assert f"version {saved_version}" in str(raised.value)
    assert f"version {CURRENT}" in str(raised.value)


@ANY_CALL
def test_mismatch_message_says_that_a_forced_analysis_analyses_every_track_again(
    other_with_pending: Library, fake_method: FakeMethod, how: str
) -> None:
    with pytest.raises(MethodMismatchError, match="force=True"):
        other_with_pending.analyze(method=method_argument(how, fake_method))


@NAMED_CALL
def test_mismatch_message_does_not_advise_leaving_the_method_out(
    other_with_pending: Library, fake_method: FakeMethod, how: str
) -> None:
    # That is the advice for a library whose method the package has. Here a call that names
    # no method is turned away as well.
    with pytest.raises(MethodMismatchError) as raised:
        other_with_pending.analyze(method=method_argument(how, fake_method))
    assert "Leave `method` out" not in str(raised.value)


def test_no_method_named_is_turned_away_before_ffmpeg_is_looked_for(
    other_with_pending: Library, put_ffmpeg_at: PutFfmpegAt
) -> None:
    put_ffmpeg_at(None)
    with pytest.raises(MethodMismatchError):
        other_with_pending.analyze()


def test_malformed_call_is_reported_before_the_version(other_with_pending: Library) -> None:
    with pytest.raises(ValueError):
        other_with_pending.analyze(workers=0)


def test_no_method_named_gives_an_empty_report_when_nothing_is_pending(other: Library) -> None:
    report = other.analyze()
    assert report.analyzed == []
    assert report.failed == {}


def test_no_method_named_decodes_nothing_when_nothing_is_pending(
    other: Library, decode_as: DecodeAs
) -> None:
    decoded = decode_as(SAMPLES)
    other.analyze()
    assert decoded == []


@NAMED_CALL
def test_named_method_raises_method_mismatch_error_when_nothing_is_pending(
    other: Library, fake_method: FakeMethod, how: str
) -> None:
    with pytest.raises(MethodMismatchError):
        other.analyze(method=method_argument(how, fake_method))


# Naming the method of such a library as the library gives it, at the version of the file.
# The package cannot work that version out, so the call is taken as one that names no method.


def test_method_named_at_the_version_of_the_file_raises_when_a_track_is_pending(
    other_with_pending: Library,
) -> None:
    with pytest.raises(MethodMismatchError):
        other_with_pending.analyze(method=other_with_pending.method)


def test_method_named_at_the_version_of_the_file_decodes_nothing(
    other_with_pending: Library, decode_as: DecodeAs
) -> None:
    decoded = decode_as(SAMPLES)
    with pytest.raises(MethodMismatchError):
        other_with_pending.analyze(method=other_with_pending.method)
    assert decoded == []


def test_method_named_at_the_version_of_the_file_gives_an_empty_report_when_nothing_is_pending(
    other: Library,
) -> None:
    report = other.analyze(method=other.method)
    assert report.analyzed == []
    assert report.failed == {}


def test_forced_analysis_that_names_the_method_at_the_version_of_the_file_uses_the_current_one(
    other: Library, fake_method: FakeMethod
) -> None:
    other.analyze(method=other.method, force=True)
    assert other.method == fake_method(version=CURRENT, scale=0.5)


def test_library_without_a_method_takes_the_current_version_of_a_method_from_such_a_file(
    other: Library, fake_method: FakeMethod, library_of: LibraryOf
) -> None:
    # The files of this library are those of the other one, which decode as they did.
    another = library_of(["a", "b"])
    another.analyze(method=other.method)
    assert another.method == fake_method(version=CURRENT, scale=0.5)


# Analysing every track of such a library again.


def test_forced_analysis_analyses_every_track(other_with_pending: Library) -> None:
    report = other_with_pending.analyze(force=True)
    assert report.analyzed == ["left", "right", "new"]
    assert report.failed == {}


def test_forced_analysis_decodes_every_track(
    other_with_pending: Library, decode_as: DecodeAs
) -> None:
    decoded = decode_as(SAMPLES)
    other_with_pending.analyze(force=True)
    assert sorted(path.name for path in decoded) == ["0.flac", "1.flac", "new.flac"]


def test_forced_analysis_gives_the_library_the_current_version_with_the_settings_it_had(
    other: Library, fake_method: FakeMethod
) -> None:
    other.analyze(force=True)
    assert other.method == fake_method(version=CURRENT, scale=0.5)


def test_forced_analysis_works_with_the_settings_of_the_library_and_not_the_defaults(
    other: Library,
    fake_method: FakeMethod,
    register_method: RegisterMethod,
    check_matches: CheckMatches,
) -> None:
    # In slices of one sample every vector would be one value above zero, and every score 1.
    register_method("fake", lambda: fake_method(version=CURRENT, length=1))
    other.analyze(force=True)
    check_matches(other.similar("left"), ["right"], [0.96])


def test_forced_analysis_discards_every_vector_before_the_first_track_is_decoded(
    other: Library, decode_as: DecodeAs
) -> None:
    # No file is named, so decoding the first track ends the call with a KeyError.
    decode_as({})
    with pytest.raises(KeyError):
        other.analyze(force=True)
    assert list(other.pending()) == ["left", "right"]
    assert other.method is None


def test_forced_analysis_with_a_named_method_gives_the_library_that_method(
    other: Library, fake_method: FakeMethod
) -> None:
    other.analyze(method="fake", force=True)
    assert other.method == fake_method(version=CURRENT)


def test_track_added_after_a_forced_analysis_is_analysed_when_no_method_is_named(
    other: Library, check_matches: CheckMatches
) -> None:
    other.analyze(force=True)
    add_new(other)
    assert other.analyze().analyzed == ["new"]
    check_matches(other.similar("new"), ["right", "left"], [0.48, 0.36])


def test_library_saved_after_a_forced_analysis_loads_with_the_current_version(
    other: Library, fake_method: FakeMethod
) -> None:
    other.analyze(force=True)
    assert round_trip(other).method == fake_method(version=CURRENT, scale=0.5)

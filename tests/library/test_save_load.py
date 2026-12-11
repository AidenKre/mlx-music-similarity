"""Saving a library to a file, and loading one back.

No track is analysed here. The tests want to choose the vectors, so they give tracks their
vectors through the library's internal method for that. Every test runs inside a temporary
folder, so the paths here are written relative to it.

Whether the vector store was compacted cannot be seen from outside the library. The tests
that need to know read the library's private store.
"""

import os
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest

from mlx_music_similarity import (
    DuplicateKeyError,
    DuplicatePathError,
    Library,
    LibraryFormatError,
    Match,
    NotAnalyzedError,
)
from mlx_music_similarity._mlx import load_safetensors, to_list
from mlx_music_similarity.index._store import VectorStore
from mlx_music_similarity.library._fileformat import read_library
from mlx_music_similarity.library._library import _is_writable
from mlx_music_similarity.library._tracks import TrackTable
from mlx_music_similarity.methods._base import Method

# The types of the helpers that the conftest files hand out.
type IsEvaluated = Callable[[mx.array], bool]
type LibraryOf = Callable[[Iterable[str | int]], Library]
type Attach = Callable[[Library, Mapping[str | int, list[float]]], None]
type KeysOf = Callable[[list[Match]], list[str | int]]
type CheckMatches = Callable[[list[Match], list[str | int], list[float]], None]
type StoredRows = Callable[[Library], int]
type CheckBookkeeping = Callable[[Library], None]
type Rewritten = Callable[[Path, Mapping[str, str]], Path]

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

# What `similar` gives for a track: its matches, or `None` for a track that is not analysed.
Answers = dict[str | int, list[Match] | None]

# The type of this file's own helper for comparing answers, which is a fixture further down.
type CheckAnswers = Callable[[Library, Answers], None]


@pytest.fixture(autouse=True)
def music(tmp_path: Path) -> None:
    """Put `spare.flac` in the working folder, and an empty folder `out` to save into."""
    (tmp_path / "spare.flac").touch()
    (tmp_path / "out").mkdir()


def tracks_of(library: Library) -> list[tuple[str | int, Path, bool]]:
    """Return the key and the stored path of every track, and whether it is pending, in order."""
    pending = library.pending()
    return [(key, library.get_path(key), key in pending) for key in library]


def answers_of(library: Library) -> Answers:
    """Ask the library about every track in turn, and return what it answers for each."""
    answers: Answers = {}
    for key in library:
        try:
            answers[key] = library.similar(key)
        except NotAnalyzedError:
            answers[key] = None
    return answers


@pytest.fixture
def check_answers(check_matches: CheckMatches, keys_of: KeysOf) -> CheckAnswers:
    """Give a check that a library answers for every track as expected, scores included."""

    def check_answers(library: Library, expected: Answers) -> None:
        answers = answers_of(library)
        assert list(answers) == list(expected)
        for key, wanted in expected.items():
            found = answers[key]
            if wanted is None or found is None:
                assert found is wanted
            else:
                check_matches(found, keys_of(wanted), [match.score for match in wanted])

    return check_answers


def everything_under(folder: Path) -> list[Path]:
    """List every file and folder below `folder`, however deep."""
    return sorted(folder.rglob("*"))


@pytest.fixture
def lib(attach: Attach, library_of: LibraryOf) -> Library:
    """A library of six tracks: "far", "query", "44", "waiting", 44 and "near", in that order.

    All but "waiting" have a vector. That of "44" is SAME and that of 44 is SKEW; the others
    are named after the key. The vectors were attached in another order than the tracks were
    added in. Asked about "query", the library answers "44", "near", 44 and "far", with the
    scores 1, 0.96, 0.64 and 0.36.
    """
    library = library_of(["far", "query", "44", "waiting", 44, "near"])
    attach(library, {"near": NEAR, "query": QUERY, 44: SKEW, "far": FAR, "44": SAME})
    return library


@pytest.fixture
def saved(lib: Library, tmp_path: Path) -> Path:
    """The file that `lib` was saved to."""
    target = tmp_path / "out" / "library.mms"
    lib.save(target)
    return target


@pytest.fixture
def loaded(saved: Path) -> Library:
    """The library loaded from the file that `lib` was saved to."""
    return Library.load(saved)


def round_trip(library: Library, folder: Path) -> Library:
    """Save the library into `folder` and return what is loaded from the file."""
    target = folder / "round-trip.mms"
    library.save(target)
    return Library.load(target)


# Where a library is saved.


@pytest.mark.parametrize(
    "name", ["library", "library.mms", "library.safetensors", "archive.tar.gz", ".hidden"]
)
def test_save_writes_one_file_at_exactly_the_given_path(
    lib: Library, tmp_path: Path, name: str
) -> None:
    lib.save(tmp_path / "out" / name)
    assert everything_under(tmp_path / "out") == [tmp_path / "out" / name]
    assert (tmp_path / "out" / name).is_file()


def test_save_takes_a_path_written_as_text(lib: Library, tmp_path: Path) -> None:
    lib.save("out/library.mms")
    assert (tmp_path / "out" / "library.mms").is_file()


def test_save_takes_a_bare_file_name_as_a_file_in_the_working_folder(
    lib: Library, tmp_path: Path
) -> None:
    lib.save("library.mms")
    assert (tmp_path / "library.mms").is_file()


def test_save_does_not_read_a_leading_tilde_as_the_home_folder(
    lib: Library, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "home").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "~").mkdir()
    lib.save("~/library.mms")
    assert (tmp_path / "~" / "library.mms").is_file()
    assert everything_under(tmp_path / "home") == []


def test_save_replaces_the_file_that_is_at_the_path(lib: Library, tmp_path: Path) -> None:
    target = tmp_path / "out" / "library.mms"
    target.write_bytes(b"what was here before")
    lib.save(target)
    assert list(Library.load(target)) == ["far", "query", "44", "waiting", 44, "near"]


# What a save does to the library.


def test_save_leaves_the_tracks_of_the_library_as_they_were(lib: Library, tmp_path: Path) -> None:
    before = tracks_of(lib)
    lib.save(tmp_path / "out" / "library.mms")
    assert len(lib) == 6
    assert tracks_of(lib) == before


def test_save_leaves_the_answers_of_the_library_as_they_were(
    lib: Library, tmp_path: Path, check_answers: CheckAnswers, check_matches: CheckMatches
) -> None:
    before = answers_of(lib)
    lib.save(tmp_path / "out" / "library.mms")
    check_answers(lib, before)
    check_matches(lib.similar("query"), ["44", "near", 44, "far"], [1.0, 0.96, 0.64, 0.36])


def test_library_can_be_changed_and_saved_again_after_a_save(
    lib: Library, tmp_path: Path, attach: Attach, check_matches: CheckMatches
) -> None:
    target = tmp_path / "out" / "library.mms"
    lib.save(target)
    lib.remove("near")
    attach(lib, {"waiting": NEAR})
    lib.save(target)
    check_matches(
        Library.load(target).similar("query"), ["44", "waiting", 44, "far"], [1.0, 0.96, 0.64, 0.36]
    )


# The errors of a save.


@pytest.mark.parametrize("path", [None, 5, b"out/library.mms"], ids=["None", "int", "bytes"])
def test_save_rejects_a_path_that_is_not_text_or_path_like(lib: Library, path: Any) -> None:
    with pytest.raises(TypeError):
        lib.save(path)


def test_save_into_a_folder_that_does_not_exist_raises_file_not_found_error(lib: Library) -> None:
    with pytest.raises(FileNotFoundError):
        lib.save("no-such-folder/library.mms")


def test_save_to_a_path_that_is_a_folder_raises_is_a_directory_error(lib: Library) -> None:
    with pytest.raises(IsADirectoryError):
        lib.save("out")


def test_save_where_the_user_may_not_write_raises_permission_error(
    lib: Library, make_every_folder_unwritable: Callable[[], None]
) -> None:
    make_every_folder_unwritable()
    with pytest.raises(PermissionError):
        lib.save("out/library.mms")


# The other save tests replace the check on writing with a stand-in, so that they do not
# depend on file modes. This one looks at the check itself. Putting a file in a folder needs
# the right to search the folder as well as to write in it.
def test_a_folder_that_may_be_written_in_but_not_searched_counts_as_closed_to_writing(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "unsearchable"
    folder.mkdir()
    folder.chmod(0o600)
    try:
        assert not _is_writable(folder)
    finally:
        folder.chmod(0o700)


# Each path cannot be saved to: of a wrong type, in no folder, a folder, and a name that no
# file can have.
rejected_paths = pytest.mark.parametrize(
    ("path", "error"),
    [
        (None, TypeError),
        ("no-such-folder/library.mms", FileNotFoundError),
        ("out", IsADirectoryError),
        ("out/library\0.mms", ValueError),
    ],
    ids=["wrong type", "no folder", "folder", "null character"],
)


@rejected_paths
def test_rejected_save_leaves_the_library_as_it_was(
    lib: Library, path: Any, error: type[Exception], check_answers: CheckAnswers
) -> None:
    tracks, answers = tracks_of(lib), answers_of(lib)
    with pytest.raises(error):
        lib.save(path)
    assert tracks_of(lib) == tracks
    check_answers(lib, answers)


@rejected_paths
def test_rejected_save_writes_nothing(
    lib: Library, tmp_path: Path, path: Any, error: type[Exception]
) -> None:
    before = everything_under(tmp_path)
    with pytest.raises(error):
        lib.save(path)
    assert everything_under(tmp_path) == before


def test_save_that_is_not_permitted_leaves_the_library_as_it_was(
    lib: Library, make_every_folder_unwritable: Callable[[], None], check_answers: CheckAnswers
) -> None:
    tracks, answers = tracks_of(lib), answers_of(lib)
    make_every_folder_unwritable()
    with pytest.raises(PermissionError):
        lib.save("out/library.mms")
    assert tracks_of(lib) == tracks
    check_answers(lib, answers)


def test_save_that_is_not_permitted_leaves_the_file_that_was_at_the_path(
    lib: Library, tmp_path: Path, make_every_folder_unwritable: Callable[[], None]
) -> None:
    target = tmp_path / "out" / "library.mms"
    target.write_bytes(b"what was here before")
    make_every_folder_unwritable()
    with pytest.raises(PermissionError):
        lib.save(target)
    assert target.read_bytes() == b"what was here before"
    assert everything_under(tmp_path / "out") == [target]


@pytest.mark.usefixtures("cut_the_write_short")
def test_save_to_a_folder_is_turned_away_before_anything_is_written(lib: Library) -> None:
    # Here every write fails with an error of its own, so this one was raised ahead of it.
    with pytest.raises(IsADirectoryError):
        lib.save("out")


@pytest.mark.usefixtures("cut_the_write_short")
def test_save_whose_write_fails_leaves_the_library_as_it_was(
    lib: Library, check_answers: CheckAnswers
) -> None:
    tracks, answers = tracks_of(lib), answers_of(lib)
    with pytest.raises(OSError, match="the write was cut short"):
        lib.save("out/library.mms")
    assert tracks_of(lib) == tracks
    check_answers(lib, answers)


@pytest.mark.usefixtures("cut_the_write_short")
def test_save_whose_write_fails_leaves_the_file_that_was_at_the_path(
    lib: Library, tmp_path: Path
) -> None:
    target = tmp_path / "out" / "library.mms"
    target.write_bytes(b"what was here before")
    with pytest.raises(OSError, match="the write was cut short"):
        lib.save(target)
    assert target.read_bytes() == b"what was here before"
    assert everything_under(tmp_path / "out") == [target]


# What is raised while the vectors are put in order for the file: an error of MLX's, or the
# user's Ctrl-C.
@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_save_stopped_while_the_vectors_are_put_in_order_leaves_the_library_as_it_was(
    lib: Library,
    error: type[BaseException],
    check_answers: CheckAnswers,
    check_bookkeeping: CheckBookkeeping,
    tmp_path: Path,
) -> None:
    tracks, answers = tracks_of(lib), answers_of(lib)
    evaluate = mx.eval

    def evaluate_then_fail(*arrays: object) -> None:
        # The work is done before the error comes, as it is when Ctrl-C arrives during it.
        evaluate(*arrays)
        raise error("stand-in for a failure while values are worked out")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mx, "eval", evaluate_then_fail)
        with pytest.raises(error):
            lib.save("out/library.mms")
    assert tracks_of(lib) == tracks
    check_answers(lib, answers)
    check_bookkeeping(lib)
    # The library can still be saved, and the file holds each vector under its own track.
    check_answers(round_trip(lib, tmp_path), answers)


# What is loaded.


def test_loaded_library_has_as_many_tracks_as_the_saved_one(loaded: Library) -> None:
    assert len(loaded) == 6


def test_loaded_library_has_the_keys_in_their_order_with_int_and_str_kept_apart(
    loaded: Library,
) -> None:
    # A str is never equal to an int, so this also tells "44" from 44.
    assert list(loaded) == ["far", "query", "44", "waiting", 44, "near"]


def test_loaded_library_finds_a_track_under_the_int_and_under_the_str_of_the_same_text(
    lib: Library, loaded: Library
) -> None:
    assert loaded.get_path("44") == lib.get_path("44")
    assert loaded.get_path(44) == lib.get_path(44)
    assert loaded.get_path("44") != loaded.get_path(44)


def test_loaded_library_has_the_stored_path_of_every_track(
    lib: Library, loaded: Library, tmp_path: Path
) -> None:
    assert [loaded.get_path(key) for key in loaded] == [lib.get_path(key) for key in lib]
    assert loaded.get_path("far") == tmp_path.resolve() / "0.flac"


def test_loaded_library_has_the_same_pending_tracks(lib: Library, loaded: Library) -> None:
    assert list(loaded.pending().items()) == list(lib.pending().items())
    assert list(loaded.pending()) == ["waiting"]


def test_loaded_library_gives_the_matches_and_scores_of_the_saved_one(
    loaded: Library, check_matches: CheckMatches
) -> None:
    check_matches(loaded.similar("query"), ["44", "near", 44, "far"], [1.0, 0.96, 0.64, 0.36])


def test_loaded_library_puts_tracks_with_the_same_score_in_library_order(
    loaded: Library, check_matches: CheckMatches
) -> None:
    # NEAR against QUERY and against SAME is 0.96. Against FAR and against SKEW it is 12 / 25.
    check_matches(loaded.similar("near"), ["query", "44", "far", 44], [0.96, 0.96, 0.48, 0.48])


def test_loaded_library_answers_for_every_track_as_the_saved_one_does(
    lib: Library, loaded: Library, check_answers: CheckAnswers
) -> None:
    check_answers(loaded, answers_of(lib))


def test_loaded_library_limits_the_matches_to_k(
    loaded: Library, check_matches: CheckMatches
) -> None:
    check_matches(loaded.similar("query", k=2), ["44", "near"], [1.0, 0.96])


def test_pending_track_of_a_loaded_library_cannot_be_asked_about(loaded: Library) -> None:
    with pytest.raises(NotAnalyzedError):
        loaded.similar("waiting")


def test_loaded_library_has_no_method(loaded: Library) -> None:
    assert loaded.method is None


def test_tracks_and_store_agree_in_a_loaded_library(
    loaded: Library, check_bookkeeping: CheckBookkeeping
) -> None:
    check_bookkeeping(loaded)


def test_load_takes_a_path_written_as_text(saved: Path) -> None:
    assert list(Library.load("out/library.mms")) == ["far", "query", "44", "waiting", 44, "near"]


def test_load_does_not_read_a_leading_tilde_as_the_home_folder(
    lib: Library, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "home").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "~").mkdir()
    lib.save(tmp_path / "~" / "library.mms")
    assert len(Library.load("~/library.mms")) == 6


def test_load_called_on_library_returns_a_library(saved: Path) -> None:
    assert type(Library.load(saved)) is Library


def test_load_called_on_a_subclass_returns_an_instance_of_that_subclass(saved: Path) -> None:
    class Shelf(Library):
        pass

    assert type(Shelf.load(saved)) is Shelf


def test_loading_leaves_the_saved_library_as_it_was(
    lib: Library, saved: Path, check_answers: CheckAnswers
) -> None:
    tracks, answers = tracks_of(lib), answers_of(lib)
    changed = Library.load(saved)
    changed.remove("near")
    assert tracks_of(lib) == tracks
    check_answers(lib, answers)


def test_loaded_library_can_be_saved_over_the_file_it_came_from(
    lib: Library, loaded: Library, saved: Path, check_answers: CheckAnswers
) -> None:
    loaded.save(saved)
    again = Library.load(saved)
    assert tracks_of(again) == tracks_of(lib)
    check_answers(again, answers_of(lib))


# Loading without the audio files.


@pytest.fixture
def without_audio(saved: Path, tmp_path: Path) -> Library:
    """The library loaded from the file of `lib` after every audio file has been deleted."""
    for audio in tmp_path.glob("*.flac"):
        audio.unlink()
    return Library.load(saved)


def test_load_succeeds_when_the_audio_files_are_gone(without_audio: Library) -> None:
    assert list(without_audio) == ["far", "query", "44", "waiting", 44, "near"]


def test_library_loaded_without_its_audio_files_has_the_stored_paths(
    lib: Library, without_audio: Library
) -> None:
    assert tracks_of(without_audio) == tracks_of(lib)


def test_library_loaded_without_its_audio_files_answers_as_the_saved_one_does(
    lib: Library, without_audio: Library, check_answers: CheckAnswers
) -> None:
    check_answers(without_audio, answers_of(lib))


# When the vectors are read from the file.


def test_load_has_read_the_vectors_from_the_file_when_it_returns(
    loaded: Library, is_evaluated: IsEvaluated
) -> None:
    store = loaded._store
    assert store is not None
    assert is_evaluated(store.blocks[0])


def test_load_has_worked_out_the_lengths_of_the_vectors_when_it_returns(
    loaded: Library, is_evaluated: IsEvaluated
) -> None:
    # The store keeps the lengths that a search divides by, one array for each block. Load
    # needs them to check the file, so the first search has no need to work them out again.
    store = loaded._store
    assert store is not None
    assert [is_evaluated(lengths) for lengths in store._block_norms] == [True]


def test_loaded_library_answers_after_its_file_has_lost_its_contents(
    loaded: Library, saved: Path, check_matches: CheckMatches
) -> None:
    os.truncate(saved, 0)
    check_matches(loaded.similar("query"), ["44", "near", 44, "far"], [1.0, 0.96, 0.64, 0.36])


def test_file_whose_vectors_cannot_be_read_is_refused_by_load(
    saved: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # MLX takes the values of an array from the file only when they are first needed. Here
    # the file loses them after it has been opened and checked, so only that step can fail.
    def read_then_empty(path: Path) -> tuple[TrackTable, mx.array, Method | None]:
        read = read_library(path)
        os.truncate(path, 0)
        return read

    monkeypatch.setattr("mlx_music_similarity.library._library.read_library", read_then_empty)
    with pytest.raises(LibraryFormatError):
        Library.load(saved)


# Changing a loaded library.


def test_track_added_to_a_loaded_library_comes_last_and_is_pending(loaded: Library) -> None:
    loaded.add_track("spare.flac", key="new")
    assert list(loaded) == ["far", "query", "44", "waiting", 44, "near", "new"]
    assert list(loaded.pending()) == ["waiting", "new"]


def test_loaded_library_turns_away_a_key_it_has(loaded: Library) -> None:
    with pytest.raises(DuplicateKeyError):
        loaded.add_track("spare.flac", key=44)


def test_loaded_library_turns_away_a_file_it_has(loaded: Library) -> None:
    with pytest.raises(DuplicatePathError):
        loaded.add_track("0.flac", key="new")


def test_vector_attached_after_loading_is_found_with_its_score(
    loaded: Library, attach: Attach, check_matches: CheckMatches
) -> None:
    attach(loaded, {"waiting": OPPOSITE})
    assert list(loaded.pending()) == []
    check_matches(
        loaded.similar("query"), ["44", "near", 44, "far", "waiting"], [1.0, 0.96, 0.64, 0.36, -1.0]
    )


def test_track_added_and_analysed_after_loading_comes_after_its_equals(
    loaded: Library, attach: Attach, keys_of: KeysOf
) -> None:
    loaded.add_track("spare.flac", key="new")
    attach(loaded, {"new": SAME, "waiting": SAME})
    # Three tracks have the score 1, and come in library order.
    assert keys_of(loaded.similar("query", k=3)) == ["44", "waiting", "new"]


def test_vector_attached_after_loading_is_in_the_file_saved_next(
    loaded: Library,
    attach: Attach,
    tmp_path: Path,
    check_answers: CheckAnswers,
    stored_rows: StoredRows,
) -> None:
    loaded.add_track("spare.flac", key="new")
    attach(loaded, {"new": OPPOSITE})
    # The vectors that were loaded are one block, and the one attached is in the tail. Its
    # track comes last, so every vector is already in the order of its track.
    store = loaded._store
    assert store is not None
    assert (len(store.blocks), store.tail_size) == (1, 1)
    answers = answers_of(loaded)

    again = round_trip(loaded, tmp_path)

    assert stored_rows(again) == 6
    assert list(again.pending()) == ["waiting"]
    check_answers(again, answers)


def test_vector_of_another_length_is_turned_away_after_loading(loaded: Library) -> None:
    with pytest.raises(ValueError):
        loaded._attach_vector("waiting", mx.array([1.0, 2.0]))


def test_track_removed_after_loading_is_in_no_results(
    loaded: Library, check_matches: CheckMatches
) -> None:
    loaded.remove("near")
    check_matches(loaded.similar("query"), ["44", 44, "far"], [1.0, 0.64, 0.36])


def test_set_path_after_loading_makes_its_track_pending(
    loaded: Library, check_matches: CheckMatches
) -> None:
    loaded.set_path("near", "spare.flac")
    assert list(loaded.pending()) == ["waiting", "near"]
    check_matches(loaded.similar("query"), ["44", 44, "far"], [1.0, 0.64, 0.36])


def test_loaded_library_compacts_its_store_once_more_than_half_its_rows_are_dead(
    loaded: Library,
    check_bookkeeping: CheckBookkeeping,
    check_matches: CheckMatches,
    stored_rows: StoredRows,
) -> None:
    removed: list[str | int] = ["far", 44, "near"]
    for key in removed:
        loaded.remove(key)
    assert stored_rows(loaded) == 2
    check_matches(loaded.similar("query"), ["44"], [1.0])
    check_bookkeeping(loaded)


# The errors of a load.


@pytest.mark.parametrize("path", [None, 5, b"out/library.mms"], ids=["None", "int", "bytes"])
def test_load_rejects_a_path_that_is_not_text_or_path_like(path: Any) -> None:
    with pytest.raises(TypeError):
        Library.load(path)


def test_load_where_there_is_nothing_raises_file_not_found_error() -> None:
    with pytest.raises(FileNotFoundError):
        Library.load("out/library.mms")


def test_load_of_a_folder_raises_is_a_directory_error() -> None:
    with pytest.raises(IsADirectoryError):
        Library.load("out")


def test_load_of_a_file_the_user_may_not_read_raises_permission_error(
    saved: Path, make_every_file_unreadable: Callable[[], None]
) -> None:
    make_every_file_unreadable()
    with pytest.raises(PermissionError):
        Library.load(saved)


def test_load_of_a_named_pipe_raises_library_format_error_without_opening_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipe = Path("out/library.mms")
    os.mkfifo(pipe)

    def opened(path: Path) -> None:
        raise AssertionError(f"{path} was opened")

    # Opening a named pipe waits until something opens it to write, which here nothing
    # ever does. The reader of the file is replaced by a stand-in that fails at once, so
    # that a load which opens the pipe fails instead of waiting for ever.
    monkeypatch.setattr("mlx_music_similarity.library._library.read_library", opened)
    with pytest.raises(LibraryFormatError, match="not a regular file"):
        Library.load(pipe)


def test_load_follows_a_symbolic_link_to_a_library_file(
    lib: Library, saved: Path, check_answers: CheckAnswers
) -> None:
    link = Path("out/link.mms")
    link.symlink_to(saved)
    check_answers(Library.load(link), answers_of(lib))


def test_load_of_a_file_that_is_not_a_library_file_raises_library_format_error(
    tmp_path: Path,
) -> None:
    target = tmp_path / "out" / "notes.txt"
    target.write_bytes(b"this was never a library file, only some text")
    with pytest.raises(LibraryFormatError):
        Library.load(target)


def test_load_of_another_kind_of_safetensors_file_raises_library_format_error(
    tmp_path: Path,
) -> None:
    target = tmp_path / "out" / "weights.safetensors"
    mx.save_safetensors(str(target), {"weights": mx.zeros((2, 2))})
    with pytest.raises(LibraryFormatError):
        Library.load(target)


def test_load_of_a_library_file_cut_short_raises_library_format_error(saved: Path) -> None:
    whole = saved.read_bytes()
    saved.write_bytes(whole[: len(whole) - 10])
    with pytest.raises(LibraryFormatError):
        Library.load(saved)


def test_load_of_a_library_file_whose_arrays_disagree_raises_library_format_error(
    saved: Path,
) -> None:
    arrays, metadata = load_safetensors(saved)
    target = saved.with_name("one-vector-short.safetensors")
    mx.save_safetensors(str(target), {**arrays, "vectors": arrays["vectors"][:-1]}, metadata)
    with pytest.raises(LibraryFormatError):
        Library.load(target)


def with_third_vector(source: Path, vector: list[float]) -> Path:
    """Copy a library file with its third vector replaced, and return the copy.

    In the file of `lib` that is the vector of "44".
    """
    arrays, metadata = load_safetensors(source)
    vectors = arrays["vectors"]
    target = source.with_name("another-vector.safetensors")
    changed = mx.concatenate([vectors[:2], mx.array([vector]), vectors[3:]])
    mx.save_safetensors(str(target), {**arrays, "vectors": changed}, metadata)
    return target


# A vector that points nowhere, because every value is zero or one is not a number, cannot be
# compared with another: its track would be missing from every result without an error.
@pytest.mark.parametrize(
    "vector",
    [[0.0, 0.0, 0.0], [3.0, float("nan"), 0.0], [3.0, float("inf"), 0.0]],
    ids=["all zero", "a NaN", "an infinity"],
)
def test_load_of_a_library_file_with_a_vector_that_points_nowhere_raises_library_format_error(
    saved: Path, vector: list[float]
) -> None:
    with pytest.raises(LibraryFormatError, match="1 of the 5 vectors"):
        Library.load(with_third_vector(saved, vector))


def test_file_rewritten_with_another_usable_vector_loads(
    saved: Path, check_matches: CheckMatches
) -> None:
    # The check on the test above: replacing a vector is not what makes a file unreadable.
    loaded = Library.load(with_third_vector(saved, OPPOSITE))
    check_matches(loaded.similar("query"), ["near", 44, "far", "44"], [0.96, 0.64, 0.36, -1.0])


# Vectors whose values are all finite and not all zero, so that a library can hold them, but
# so small or so large that their length, worked out in float32, comes out as zero or as
# infinity. Such a length does not make a file unreadable: what is in a vector does.
TINY = [1e-30, 2e-30, 0.0]
HUGE = [1e30, 0.0, 0.0]


@pytest.mark.parametrize("vector", [TINY, HUGE], ids=["length of zero", "length of infinity"])
def test_library_with_a_vector_whose_float32_length_is_not_usable_saves_and_loads_again(
    tmp_path: Path, vector: list[float], attach: Attach, library_of: LibraryOf
) -> None:
    library = library_of(["plain", "extreme"])
    attach(library, {"plain": QUERY, "extreme": vector})
    loaded = round_trip(library, tmp_path / "out")
    store = loaded._store
    assert store is not None
    assert list(loaded.pending()) == []
    # Float32 keeps about seven digits, and the zero comes back as exactly zero.
    assert to_list(store.blocks[0][1], float) == pytest.approx(vector, rel=1e-6, abs=0.0)


def test_load_counts_only_the_vectors_that_point_nowhere(
    tmp_path: Path, attach: Attach, library_of: LibraryOf
) -> None:
    # Two of the three vectors have a float32 length that is zero or infinity, and can be
    # held all the same. Only the third, which is made all zero in the file, is at fault.
    library = library_of(["tiny", "huge", "plain"])
    attach(library, {"tiny": TINY, "huge": HUGE, "plain": QUERY})
    target = tmp_path / "out" / "library.mms"
    library.save(target)
    with pytest.raises(LibraryFormatError, match="1 of the 3 vectors"):
        Library.load(with_third_vector(target, [0.0, 0.0, 0.0]))


def test_load_of_a_file_in_a_later_format_version_raises_library_format_error(
    saved: Path, rewritten: Rewritten
) -> None:
    with pytest.raises(LibraryFormatError):
        Library.load(rewritten(saved, {"format_version": "2"}))


def test_file_rewritten_with_its_own_header_loads(saved: Path, rewritten: Rewritten) -> None:
    # The check on the test above: rewriting a file is not what makes it unreadable.
    assert len(Library.load(rewritten(saved, {}))) == 6


# Libraries without vectors.


def test_library_without_tracks_loads_as_a_library_without_tracks(tmp_path: Path) -> None:
    loaded = round_trip(Library(), tmp_path / "out")
    assert len(loaded) == 0
    assert list(loaded) == []


def test_library_of_only_pending_tracks_loads_with_every_track_pending(
    tmp_path: Path, library_of: LibraryOf
) -> None:
    library = library_of(["a", 2, "c"])
    loaded = round_trip(library, tmp_path / "out")
    assert tracks_of(loaded) == tracks_of(library)
    assert list(loaded.pending()) == ["a", 2, "c"]


@pytest.mark.parametrize("length", [2, 5])
def test_first_vector_after_loading_a_library_that_never_had_one_may_have_any_length(
    tmp_path: Path, length: int, check_matches: CheckMatches, library_of: LibraryOf
) -> None:
    loaded = round_trip(library_of(["a", "b"]), tmp_path / "out")
    loaded._attach_vector("a", mx.ones((length,)))
    loaded._attach_vector("b", mx.ones((length,)))
    check_matches(loaded.similar("a"), ["b"], [1.0])


@pytest.fixture
def emptied(lib: Library) -> Library:
    """`lib` after every one of its vectors has been dropped: its tracks are all pending."""
    analysed: list[str | int] = ["far", "query", "44", 44, "near"]
    lib.set_paths({key: lib.get_path(key) for key in analysed})
    return lib


def test_library_whose_vectors_were_all_dropped_loads_with_every_track_pending(
    emptied: Library, tmp_path: Path
) -> None:
    loaded = round_trip(emptied, tmp_path / "out")
    assert tracks_of(loaded) == tracks_of(emptied)
    assert list(loaded.pending()) == ["far", "query", "44", "waiting", 44, "near"]


def test_library_whose_vectors_were_all_dropped_takes_new_ones_after_loading(
    emptied: Library, tmp_path: Path, attach: Attach, check_matches: CheckMatches
) -> None:
    loaded = round_trip(emptied, tmp_path / "out")
    attach(loaded, {"query": QUERY, "near": NEAR})
    check_matches(loaded.similar("query"), ["near"], [0.96])


# A library without a vector does not hold on to the length its vectors had: the next vector
# it is given settles the length anew. That is so for the library as it is and for the one
# that comes back from its file, although the file still tells how long the vectors were.
EMPTIED = pytest.mark.parametrize("reload", [False, True], ids=["as it is", "after loading"])


@EMPTIED
def test_library_whose_vectors_were_all_dropped_takes_vectors_of_another_length(
    emptied: Library, tmp_path: Path, reload: bool, attach: Attach, check_matches: CheckMatches
) -> None:
    library = round_trip(emptied, tmp_path / "out") if reload else emptied
    # The vectors that were dropped had three values each.
    attach(library, {"query": [3.0, 4.0], "near": [4.0, 3.0]})
    check_matches(library.similar("query"), ["near"], [0.96])


@EMPTIED
@pytest.mark.parametrize("length", [3, 4], ids=["the old length", "a third length"])
def test_library_whose_vectors_were_all_dropped_takes_only_the_new_length_once_it_has_a_vector(
    emptied: Library, tmp_path: Path, reload: bool, length: int
) -> None:
    library = round_trip(emptied, tmp_path / "out") if reload else emptied
    library._attach_vector("query", mx.array([3.0, 4.0]))
    with pytest.raises(ValueError):
        library._attach_vector("near", mx.ones((length,)))


def test_library_whose_vectors_were_all_dropped_is_left_as_it_was_by_a_save(
    emptied: Library, tmp_path: Path, attach: Attach, check_matches: CheckMatches
) -> None:
    tracks = tracks_of(emptied)
    emptied.save(tmp_path / "out" / "library.mms")
    assert tracks_of(emptied) == tracks
    attach(emptied, {"query": QUERY, "near": NEAR})
    check_matches(emptied.similar("query"), ["near"], [0.96])


# Saving a store that is in several pieces and holds dead rows.

EXTRAS: list[str | int] = ["x1", "x2", "x3", "x4"]


@pytest.fixture(params=[None, 2], ids=["one tail", "blocks of two"])
def crowd(request: pytest.FixtureRequest, attach: Attach, library_of: LibraryOf) -> Library:
    """A library of ten tracks, of which six still have a vector and one never had one.

    The tracks left are "near", "query", 7, "waiting", "same" and "x5", in that order. All
    but "waiting" have a vector, in rows that run against the order of the tracks. Four more
    tracks were analysed and then removed, so four of the nine rows of the store are dead:
    not enough for the library to have compacted the store by itself.

    The library is built twice. Once its store is the one it makes itself, where so few
    vectors all stay in the tail. Once it is handed a store whose tail holds two vectors, so
    that the nine rows are four blocks and a tail of one.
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
    for key in EXTRAS:
        library.remove(key)
    return library


def test_save_compacts_the_store_to_the_vectors_that_tracks_have(
    crowd: Library, tmp_path: Path, stored_rows: StoredRows
) -> None:
    assert stored_rows(crowd) == 9
    crowd.save(tmp_path / "out" / "library.mms")
    assert stored_rows(crowd) == 5


def test_save_leaves_the_store_as_one_block_with_the_rows_in_library_order(
    crowd: Library, tmp_path: Path
) -> None:
    crowd.save(tmp_path / "out" / "library.mms")
    store = crowd._store
    assert store is not None
    assert (len(store.blocks), store.tail_size) == (1, 0)
    assert crowd._tracks.rows() == [0, 1, 2, 3, 4]


def test_results_are_unchanged_by_a_save_that_compacts_the_store(
    crowd: Library, tmp_path: Path, check_answers: CheckAnswers, check_matches: CheckMatches
) -> None:
    before = answers_of(crowd)
    crowd.save(tmp_path / "out" / "library.mms")
    check_answers(crowd, before)
    # "same" and "x5" have the same score, and come in library order.
    check_matches(crowd.similar("query"), ["same", "x5", "near", 7], [1.0, 1.0, 0.96, 0.64])


def test_tracks_are_unchanged_by_a_save_that_compacts_the_store(
    crowd: Library, tmp_path: Path
) -> None:
    before = tracks_of(crowd)
    crowd.save(tmp_path / "out" / "library.mms")
    assert tracks_of(crowd) == before


def test_tracks_and_store_agree_after_a_save_that_compacts_the_store(
    crowd: Library, tmp_path: Path, check_bookkeeping: CheckBookkeeping
) -> None:
    crowd.save(tmp_path / "out" / "library.mms")
    check_bookkeeping(crowd)


def test_vectors_of_the_analysed_tracks_are_written_in_library_order(
    crowd: Library, tmp_path: Path
) -> None:
    target = tmp_path / "out" / "library.mms"
    crowd.save(target)
    arrays, _ = load_safetensors(target)
    assert arrays["vectors"].shape == (5, 3)
    assert to_list(arrays["vectors"].flatten(), float) == pytest.approx(
        [*NEAR, *QUERY, *SKEW, *SAME, *SAME], abs=TOLERANCE
    )


def test_library_saved_with_dead_rows_loads_with_the_same_tracks(
    crowd: Library, tmp_path: Path
) -> None:
    loaded = round_trip(crowd, tmp_path / "out")
    assert list(loaded) == ["near", "query", 7, "waiting", "same", "x5"]
    assert tracks_of(loaded) == tracks_of(crowd)


def test_library_saved_with_dead_rows_loads_with_the_same_answers(
    crowd: Library, tmp_path: Path, check_answers: CheckAnswers, check_matches: CheckMatches
) -> None:
    before = answers_of(crowd)
    loaded = round_trip(crowd, tmp_path / "out")
    check_answers(loaded, before)
    check_matches(loaded.similar("query"), ["same", "x5", "near", 7], [1.0, 1.0, 0.96, 0.64])


def test_vector_attached_after_a_save_is_found_with_its_score(
    crowd: Library, tmp_path: Path, attach: Attach, check_matches: CheckMatches
) -> None:
    crowd.save(tmp_path / "out" / "library.mms")
    attach(crowd, {"waiting": FAR})
    check_matches(
        crowd.similar("query"), ["same", "x5", "near", 7, "waiting"], [1.0, 1.0, 0.96, 0.64, 0.36]
    )


def test_track_removed_after_a_save_is_in_no_results(
    crowd: Library, tmp_path: Path, check_matches: CheckMatches
) -> None:
    crowd.save(tmp_path / "out" / "library.mms")
    crowd.remove("near")
    check_matches(crowd.similar("query"), ["same", "x5", 7], [1.0, 1.0, 0.64])


@pytest.mark.usefixtures("cut_the_write_short")
def test_save_whose_write_fails_after_compacting_leaves_the_answers_as_they_were(
    crowd: Library, check_answers: CheckAnswers, check_bookkeeping: CheckBookkeeping
) -> None:
    before = answers_of(crowd)
    with pytest.raises(OSError, match="the write was cut short"):
        crowd.save("out/library.mms")
    check_answers(crowd, before)
    check_bookkeeping(crowd)

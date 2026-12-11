"""Pointing many tracks of a library at other files in one call, and the report of it.

Every test runs inside a temporary folder, so the paths here are written relative to it.
"""

from collections.abc import Callable
from pathlib import Path
from types import MappingProxyType
from typing import Any

import mlx.core as mx
import pytest

from mlx_music_similarity import DuplicatePathError, Library, SetPathsReport
from mlx_music_similarity.library._tracks import TrackState

# The types of the helpers that the conftest files hand out.
type Tracks = Callable[[Library], list[tuple[str | int, Path, TrackState]]]
type Kinds = Callable[[SetPathsReport], dict[str | int, type[Exception]]]


@pytest.fixture(autouse=True)
def music(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Work in a folder that holds six files and a folder. There is no `missing.flac` in it."""
    for name in ["a.flac", "b.flac", "c.flac", "d.flac", "free.flac", "spare.flac"]:
        (tmp_path / name).touch()
    (tmp_path / "albums").mkdir()
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def lib() -> Library:
    """A library with the tracks "a", "b", "c" and "d", in that order.

    Each has the file named after it. The track "b" has been analysed. No track has
    `free.flac` or `spare.flac`.
    """
    library = Library()
    for key in ["a", "b", "c", "d"]:
        library.add_track(f"{key}.flac", key=key)
    # Stand in for analysis, which nothing public can do yet.
    library._attach_vector("b", mx.array([1.0, 0.0, 0.0]))
    return library


def files(lib: Library) -> dict[str | int, str]:
    """Return the file of each track, as its stored path is written from the temporary folder."""
    here = Path.cwd().resolve()
    return {key: lib.get_path(key).relative_to(here).as_posix() for key in lib}


def test_returns_a_set_paths_report(lib: Library) -> None:
    assert isinstance(lib.set_paths({"a": "free.flac"}), SetPathsReport)


def test_each_track_gets_its_new_path(lib: Library) -> None:
    lib.set_paths({"c": "free.flac", "a": "spare.flac"})
    assert files(lib) == {"a": "spare.flac", "b": "b.flac", "c": "free.flac", "d": "d.flac"}


def test_new_path_is_stored_absolute_however_it_was_written(lib: Library, tmp_path: Path) -> None:
    lib.set_paths({"a": "albums/../free.flac"})
    assert lib.get_path("a") == tmp_path.resolve() / "free.flac"


def test_new_path_may_be_a_path_object(lib: Library, tmp_path: Path) -> None:
    lib.set_paths({"a": Path("free.flac")})
    assert lib.get_path("a") == tmp_path.resolve() / "free.flac"


def test_mapping_that_is_not_a_dict_is_accepted(lib: Library) -> None:
    lib.set_paths(MappingProxyType({"a": "free.flac"}))
    assert files(lib)["a"] == "free.flac"


def test_int_key_is_accepted() -> None:
    lib = Library()
    lib.add_track("a.flac", key=7)
    report = lib.set_paths({7: "free.flac"})
    assert (report.updated, files(lib)) == ([7], {7: "free.flac"})


def test_updated_lists_the_keys_in_input_order(lib: Library) -> None:
    report = lib.set_paths({"c": "free.flac", "a": "spare.flac"})
    assert report.updated == ["c", "a"]


def test_failed_is_empty_when_every_update_is_applied(lib: Library) -> None:
    report = lib.set_paths({"c": "free.flac", "a": "spare.flac"})
    assert report.failed == {}


def test_empty_mapping_gives_an_empty_report(lib: Library) -> None:
    report = lib.set_paths({})
    assert (report.updated, report.failed) == ([], {})


def test_tracks_keep_their_positions(lib: Library) -> None:
    lib.set_paths({"c": "free.flac", "a": "spare.flac"})
    assert list(lib) == ["a", "b", "c", "d"]


def test_old_path_of_a_moved_track_can_be_added_under_another_key(lib: Library) -> None:
    lib.set_paths({"a": "free.flac"})
    lib.add_track("a.flac", key="again")
    assert files(lib)["again"] == "a.flac"


def test_new_path_of_a_moved_track_cannot_be_added_under_another_key(lib: Library) -> None:
    lib.set_paths({"a": "free.flac"})
    with pytest.raises(DuplicatePathError):
        lib.add_track("free.flac", key="again")


def test_analysed_track_becomes_pending_by_default(lib: Library) -> None:
    lib.set_paths({"b": "free.flac"})
    assert list(lib.pending()) == ["a", "b", "c", "d"]


def test_analysed_track_stays_analysed_when_analysis_is_kept(lib: Library) -> None:
    lib.set_paths({"b": "free.flac"}, keep_analysis=True)
    assert list(lib.pending()) == ["a", "c", "d"]


def test_pending_track_stays_pending_when_analysis_is_kept(lib: Library) -> None:
    lib.set_paths({"a": "free.flac"}, keep_analysis=True)
    assert list(lib.pending()) == ["a", "c", "d"]


def test_keep_analysis_applies_to_every_track_of_the_batch(lib: Library) -> None:
    lib._attach_vector("d", mx.array([1.0, 0.0, 0.0]))
    lib.set_paths({"b": "free.flac", "d": "spare.flac"}, keep_analysis=True)
    assert list(lib.pending()) == ["a", "c"]


def test_every_analysed_track_of_the_batch_becomes_pending_by_default(lib: Library) -> None:
    lib._attach_vector("d", mx.array([1.0, 0.0, 0.0]))
    lib.set_paths({"b": "free.flac", "d": "spare.flac"})
    assert list(lib.pending()) == ["a", "b", "c", "d"]


def test_analysed_track_outside_the_batch_stays_analysed(lib: Library) -> None:
    lib.set_paths({"a": "free.flac"})
    assert list(lib.pending()) == ["a", "c", "d"]


@pytest.mark.parametrize("path", ["b.flac", "albums/../b.flac"], ids=["same", "respelled"])
def test_setting_the_path_a_track_already_has_is_an_update(lib: Library, path: str) -> None:
    report = lib.set_paths({"b": path})
    assert (report.updated, report.failed, files(lib)["b"]) == (["b"], {}, "b.flac")


def test_setting_the_path_it_already_has_makes_an_analysed_track_pending(lib: Library) -> None:
    lib.set_paths({"b": "b.flac"})
    assert list(lib.pending()) == ["a", "b", "c", "d"]


def test_unknown_key_fails_with_key_error(lib: Library, kinds: Kinds) -> None:
    report = lib.set_paths({"absent": "free.flac"})
    assert (report.updated, kinds(report)) == ([], {"absent": KeyError})


def test_unknown_key_aiming_at_the_path_of_a_track_fails_with_key_error(
    lib: Library, kinds: Kinds
) -> None:
    report = lib.set_paths({"absent": "a.flac"})
    assert kinds(report) == {"absent": KeyError}


@pytest.mark.parametrize(
    ("path", "error"),
    [("missing.flac", FileNotFoundError), ("albums", IsADirectoryError)],
    ids=["missing file", "directory"],
)
def test_path_that_is_not_a_file_fails_with_the_error_set_path_raises(
    lib: Library, path: str, error: type[Exception], kinds: Kinds
) -> None:
    report = lib.set_paths({"a": path})
    assert (report.updated, kinds(report)) == ([], {"a": error})


def test_unreadable_file_fails_with_permission_error(
    lib: Library, make_every_file_unreadable: Callable[[], None], kinds: Kinds
) -> None:
    make_every_file_unreadable()
    report = lib.set_paths({"a": "free.flac"})
    assert (report.updated, kinds(report)) == ([], {"a": PermissionError})


UNRESOLVABLE = pytest.mark.parametrize(
    "path", ["loop.flac", "null\0.flac"], ids=["symlink loop", "null character"]
)


@UNRESOLVABLE
def test_path_that_cannot_be_resolved_fails_and_the_updates_around_it_are_applied(
    lib: Library, path: str
) -> None:
    Path("loop.flac").symlink_to("loop.flac")
    report = lib.set_paths({"a": "free.flac", "b": path, "c": "spare.flac"})
    assert (report.updated, list(report.failed)) == (["a", "c"], ["b"])
    assert isinstance(report.failed["b"], OSError)


@UNRESOLVABLE
def test_path_that_cannot_be_resolved_leaves_an_analysed_track_as_it_was(
    lib: Library, path: str, tracks: Tracks
) -> None:
    Path("loop.flac").symlink_to("loop.flac")
    before = tracks(lib)
    lib.set_paths({"b": path})
    assert tracks(lib) == before


@UNRESOLVABLE
def test_update_aiming_at_the_path_of_a_track_whose_new_path_cannot_be_resolved_fails_too(
    lib: Library, path: str, kinds: Kinds
) -> None:
    Path("loop.flac").symlink_to("loop.flac")
    report = lib.set_paths({"a": "b.flac", "b": path})
    assert (report.updated, kinds(report)["a"]) == ([], DuplicatePathError)
    assert isinstance(report.failed["b"], OSError)


def test_file_whose_name_starts_with_a_tilde_is_taken_by_its_bare_name(lib: Library) -> None:
    Path("~b.flac").touch()
    report = lib.set_paths({"a": "~b.flac"})
    assert (report.updated, files(lib)["a"]) == (["a"], "~b.flac")


def test_failed_error_has_the_message_set_path_gives(lib: Library) -> None:
    with pytest.raises(FileNotFoundError) as raised:
        lib.set_path("a", "missing.flac")
    report = lib.set_paths({"a": "missing.flac"})
    assert str(report.failed["a"]) == str(raised.value)


MIXED: dict[str | int, str] = {
    "a": "missing.flac",
    "c": "free.flac",
    "absent": "spare.flac",
    "b": "albums",
    "d": "spare.flac",
}


def test_updated_lists_the_valid_updates_when_others_fail(lib: Library) -> None:
    assert lib.set_paths(MIXED).updated == ["c", "d"]


def test_failed_maps_each_failed_key_to_its_error(lib: Library, kinds: Kinds) -> None:
    assert kinds(lib.set_paths(MIXED)) == {
        "a": FileNotFoundError,
        "absent": KeyError,
        "b": IsADirectoryError,
    }


def test_valid_updates_are_applied_when_others_fail(lib: Library) -> None:
    lib.set_paths(MIXED)
    assert files(lib) == {"a": "a.flac", "b": "b.flac", "c": "free.flac", "d": "spare.flac"}


def test_failed_updates_leave_their_tracks_as_they_were_when_others_are_applied(
    lib: Library, tracks: Tracks
) -> None:
    before = tracks(lib)
    lib.set_paths(MIXED)
    assert tracks(lib)[:2] == before[:2]


@pytest.mark.parametrize(
    "path",
    ["missing.flac", "albums", "d.flac"],
    ids=["missing file", "directory", "path of another track"],
)
def test_failed_update_leaves_an_analysed_track_as_it_was(
    lib: Library, path: str, tracks: Tracks
) -> None:
    before = tracks(lib)
    report = lib.set_paths({"b": path})
    assert (list(report.failed), tracks(lib)) == (["b"], before)


def test_unreadable_file_leaves_an_analysed_track_as_it_was(
    lib: Library, make_every_file_unreadable: Callable[[], None], tracks: Tracks
) -> None:
    before = tracks(lib)
    make_every_file_unreadable()
    lib.set_paths({"b": "free.flac"})
    assert tracks(lib) == before


def test_unknown_key_is_not_added_to_the_library(lib: Library, tracks: Tracks) -> None:
    before = tracks(lib)
    lib.set_paths({"absent": "free.flac"})
    assert tracks(lib) == before


def test_path_a_failed_update_aimed_at_can_be_added_once_its_file_is_there(lib: Library) -> None:
    lib.set_paths({"a": "missing.flac"})
    Path("missing.flac").touch()
    lib.add_track("missing.flac", key="again")
    assert files(lib)["again"] == "missing.flac"


def test_two_tracks_swap_paths(lib: Library) -> None:
    lib.set_paths({"a": "b.flac", "b": "a.flac"})
    assert files(lib) == {"a": "b.flac", "b": "a.flac", "c": "c.flac", "d": "d.flac"}


def test_swap_reports_both_keys_as_updated(lib: Library) -> None:
    report = lib.set_paths({"a": "b.flac", "b": "a.flac"})
    assert (report.updated, report.failed) == (["a", "b"], {})


def test_swap_written_with_other_spellings_of_the_paths_succeeds(lib: Library) -> None:
    report = lib.set_paths({"a": "albums/../b.flac", "b": Path("a.flac").resolve()})
    assert (report.updated, files(lib)["a"], files(lib)["b"]) == (["a", "b"], "b.flac", "a.flac")


@pytest.mark.parametrize("path", ["a.flac", "b.flac"])
def test_swapped_path_cannot_be_added_under_another_key(lib: Library, path: str) -> None:
    lib.set_paths({"a": "b.flac", "b": "a.flac"})
    with pytest.raises(DuplicatePathError):
        lib.add_track(path, key="again")


def test_swapped_tracks_become_pending_by_default(lib: Library) -> None:
    lib.set_paths({"a": "b.flac", "b": "a.flac"})
    assert list(lib.pending()) == ["a", "b", "c", "d"]


def test_swapped_tracks_keep_their_states_when_analysis_is_kept(lib: Library) -> None:
    lib.set_paths({"a": "b.flac", "b": "a.flac"}, keep_analysis=True)
    assert list(lib.pending()) == ["a", "c", "d"]


def test_three_tracks_pass_their_paths_round(lib: Library) -> None:
    report = lib.set_paths({"a": "b.flac", "b": "c.flac", "c": "a.flac"})
    assert (report.updated, report.failed) == (["a", "b", "c"], {})
    assert files(lib) == {"a": "b.flac", "b": "c.flac", "c": "a.flac", "d": "d.flac"}


def test_four_tracks_pass_their_paths_round(lib: Library) -> None:
    report = lib.set_paths({"c": "d.flac", "a": "b.flac", "d": "a.flac", "b": "c.flac"})
    assert (report.updated, report.failed) == (["c", "a", "d", "b"], {})
    assert files(lib) == {"a": "b.flac", "b": "c.flac", "c": "d.flac", "d": "a.flac"}


@pytest.mark.parametrize(
    "order",
    [["a", "b", "c"], ["c", "b", "a"], ["b", "c", "a"]],
    ids=["tail first", "head first", "middle first"],
)
def test_each_track_of_a_chain_takes_the_path_the_next_one_leaves(
    lib: Library, order: list[str]
) -> None:
    chain = {"a": "b.flac", "b": "c.flac", "c": "free.flac"}
    report = lib.set_paths({key: chain[key] for key in order})
    assert (report.updated, report.failed) == (order, {})
    assert files(lib) == {"a": "b.flac", "b": "c.flac", "c": "free.flac", "d": "d.flac"}


def test_path_left_by_the_tail_of_a_chain_is_free(lib: Library) -> None:
    lib.set_paths({"a": "b.flac", "b": "c.flac", "c": "free.flac"})
    lib.add_track("a.flac", key="again")
    assert files(lib)["again"] == "a.flac"


@pytest.mark.parametrize(
    ("order", "winner", "loser"),
    [(["a", "c"], "a", "c"), (["c", "a"], "c", "a")],
    ids=["a first", "c first"],
)
def test_of_two_updates_aiming_at_one_path_the_earlier_is_applied(
    lib: Library, order: list[str], winner: str, loser: str, kinds: Kinds
) -> None:
    report = lib.set_paths({key: "free.flac" for key in order})
    assert (report.updated, kinds(report)) == ([winner], {loser: DuplicatePathError})
    assert (files(lib)[winner], files(lib)[loser]) == ("free.flac", f"{loser}.flac")


def test_two_spellings_of_one_path_collide(lib: Library, kinds: Kinds) -> None:
    report = lib.set_paths({"a": "free.flac", "c": "albums/../free.flac"})
    assert (report.updated, kinds(report)) == (["a"], {"c": DuplicatePathError})


def test_of_three_updates_aiming_at_one_path_only_the_first_is_applied(
    lib: Library, kinds: Kinds
) -> None:
    report = lib.set_paths({"c": "free.flac", "a": "free.flac", "b": "free.flac"})
    assert (report.updated, kinds(report)) == (
        ["c"],
        {"a": DuplicatePathError, "b": DuplicatePathError},
    )


def test_of_two_updates_aiming_at_a_path_being_left_the_earlier_is_applied(
    lib: Library, kinds: Kinds
) -> None:
    report = lib.set_paths({"c": "free.flac", "b": "c.flac", "a": "c.flac"})
    assert (report.updated, kinds(report)) == (["c", "b"], {"a": DuplicatePathError})
    assert files(lib) == {"a": "a.flac", "b": "c.flac", "c": "free.flac", "d": "d.flac"}


def test_loser_of_a_collision_leaves_its_analysed_track_as_it_was(
    lib: Library, tracks: Tracks
) -> None:
    before = tracks(lib)
    lib.set_paths({"a": "free.flac", "b": "free.flac"})
    assert tracks(lib)[1] == before[1]


def test_update_aiming_at_the_path_of_a_track_that_is_not_moved_fails(
    lib: Library, kinds: Kinds
) -> None:
    report = lib.set_paths({"a": "d.flac", "c": "free.flac"})
    assert (report.updated, kinds(report)) == (["c"], {"a": DuplicatePathError})
    assert files(lib) == {"a": "a.flac", "b": "b.flac", "c": "free.flac", "d": "d.flac"}


def test_another_spelling_of_the_path_of_a_track_that_is_not_moved_fails(
    lib: Library, kinds: Kinds
) -> None:
    report = lib.set_paths({"a": "albums/../d.flac"})
    assert kinds(report) == {"a": DuplicatePathError}


@pytest.mark.parametrize("order", [["a", "b"], ["b", "a"]], ids=["given first", "given last"])
def test_update_aiming_at_the_path_of_a_track_set_to_its_own_path_fails(
    lib: Library, order: list[str], kinds: Kinds
) -> None:
    wanted = {"a": "b.flac", "b": "b.flac"}
    report = lib.set_paths({key: wanted[key] for key in order})
    assert (report.updated, kinds(report)) == (["b"], {"a": DuplicatePathError})


def test_update_aiming_at_the_path_of_a_track_whose_own_update_fails_fails_too(
    lib: Library, kinds: Kinds
) -> None:
    report = lib.set_paths({"a": "b.flac", "b": "missing.flac"})
    assert (report.updated, kinds(report)) == (
        [],
        {"a": DuplicatePathError, "b": FileNotFoundError},
    )


def test_swap_fails_whole_when_the_file_of_one_half_is_missing(
    lib: Library, tracks: Tracks
) -> None:
    before = tracks(lib)
    Path("a.flac").unlink()
    report = lib.set_paths({"a": "b.flac", "b": "a.flac"})
    assert (report.updated, list(report.failed), tracks(lib)) == ([], ["a", "b"], before)


@pytest.mark.parametrize(
    "order",
    [["a", "b", "c"], ["c", "b", "a"], ["b", "a", "c"]],
    ids=["tail first", "head first", "middle first"],
)
def test_chain_that_ends_at_the_path_of_a_track_that_is_not_moved_fails_whole(
    lib: Library, order: list[str], kinds: Kinds, tracks: Tracks
) -> None:
    before = tracks(lib)
    chain = {"a": "b.flac", "b": "c.flac", "c": "d.flac"}
    report = lib.set_paths({key: chain[key] for key in order})
    assert (report.updated, kinds(report)) == ([], dict.fromkeys(order, DuplicatePathError))
    assert tracks(lib) == before


def test_chain_fails_up_to_the_update_whose_file_is_missing(lib: Library, kinds: Kinds) -> None:
    report = lib.set_paths({"a": "b.flac", "b": "c.flac", "c": "missing.flac", "d": "free.flac"})
    assert (report.updated, kinds(report)) == (
        ["d"],
        {"a": DuplicatePathError, "b": DuplicatePathError, "c": FileNotFoundError},
    )


def test_round_of_three_fails_whole_when_the_file_of_one_of_them_is_missing(
    lib: Library, tracks: Tracks
) -> None:
    before = tracks(lib)
    Path("a.flac").unlink()
    report = lib.set_paths({"a": "b.flac", "b": "c.flac", "c": "a.flac"})
    assert (report.updated, list(report.failed), tracks(lib)) == ([], ["a", "b", "c"], before)


def test_swap_with_a_missing_file_reports_the_missing_file(lib: Library, kinds: Kinds) -> None:
    Path("a.flac").unlink()
    report = lib.set_paths({"a": "b.flac", "b": "a.flac"})
    assert kinds(report) == {"a": DuplicatePathError, "b": FileNotFoundError}


def test_round_of_three_with_a_missing_file_reports_the_missing_file(
    lib: Library, kinds: Kinds
) -> None:
    Path("a.flac").unlink()
    report = lib.set_paths({"a": "b.flac", "b": "c.flac", "c": "a.flac"})
    assert kinds(report) == {
        "a": DuplicatePathError,
        "b": DuplicatePathError,
        "c": FileNotFoundError,
    }


def test_round_of_three_with_two_missing_files_reports_both(lib: Library, kinds: Kinds) -> None:
    Path("b.flac").unlink()
    Path("c.flac").unlink()
    report = lib.set_paths({"a": "b.flac", "b": "c.flac", "c": "a.flac"})
    assert kinds(report) == {
        "a": FileNotFoundError,
        "b": FileNotFoundError,
        "c": DuplicatePathError,
    }


def test_swap_of_unreadable_files_reports_each_as_unreadable(
    lib: Library, make_every_file_unreadable: Callable[[], None], kinds: Kinds
) -> None:
    make_every_file_unreadable()
    report = lib.set_paths({"a": "b.flac", "b": "a.flac"})
    assert kinds(report) == {"a": PermissionError, "b": PermissionError}


def test_missing_file_at_a_path_whose_track_cannot_move_away_is_a_duplicate_path(
    lib: Library, kinds: Kinds
) -> None:
    Path("b.flac").unlink()
    report = lib.set_paths({"a": "b.flac", "b": "d.flac"})
    assert kinds(report) == {"a": DuplicatePathError, "b": DuplicatePathError}


def test_two_updates_aiming_at_one_missing_file_both_report_it(lib: Library, kinds: Kinds) -> None:
    report = lib.set_paths({"a": "missing.flac", "b": "missing.flac"})
    assert kinds(report) == {"a": FileNotFoundError, "b": FileNotFoundError}


def test_update_aiming_at_the_path_of_the_loser_of_a_collision_fails(
    lib: Library, kinds: Kinds
) -> None:
    report = lib.set_paths({"a": "free.flac", "b": "free.flac", "c": "b.flac"})
    assert (report.updated, kinds(report)) == (
        ["a"],
        {"b": DuplicatePathError, "c": DuplicatePathError},
    )
    assert files(lib) == {"a": "free.flac", "b": "b.flac", "c": "c.flac", "d": "d.flac"}


def test_update_aiming_at_the_path_of_the_winner_of_a_collision_is_applied(
    lib: Library, kinds: Kinds
) -> None:
    report = lib.set_paths({"a": "free.flac", "b": "free.flac", "c": "a.flac"})
    assert (report.updated, kinds(report)) == (["a", "c"], {"b": DuplicatePathError})
    assert files(lib) == {"a": "free.flac", "b": "b.flac", "c": "a.flac", "d": "d.flac"}


def test_later_update_aiming_into_a_round_fails_and_the_round_is_applied(
    lib: Library, kinds: Kinds
) -> None:
    report = lib.set_paths({"a": "b.flac", "b": "c.flac", "c": "a.flac", "d": "a.flac"})
    assert (report.updated, kinds(report)) == (["a", "b", "c"], {"d": DuplicatePathError})
    assert files(lib) == {"a": "b.flac", "b": "c.flac", "c": "a.flac", "d": "d.flac"}


def test_earlier_update_aiming_into_a_round_makes_the_round_fail_with_it(
    lib: Library, kinds: Kinds, tracks: Tracks
) -> None:
    before = tracks(lib)
    report = lib.set_paths({"d": "a.flac", "a": "b.flac", "b": "c.flac", "c": "a.flac"})
    assert (report.updated, kinds(report)) == (
        [],
        dict.fromkeys(["d", "a", "b", "c"], DuplicatePathError),
    )
    assert tracks(lib) == before


def test_path_of_a_track_that_is_not_moved_is_reported_before_a_missing_file(
    lib: Library, kinds: Kinds
) -> None:
    Path("d.flac").unlink()
    report = lib.set_paths({"a": "d.flac"})
    assert kinds(report) == {"a": DuplicatePathError}


def test_missing_file_is_reported_when_the_track_that_had_the_path_moves_away(
    lib: Library, kinds: Kinds
) -> None:
    Path("b.flac").unlink()
    report = lib.set_paths({"a": "b.flac", "b": "free.flac"})
    assert (report.updated, kinds(report)) == (["b"], {"a": FileNotFoundError})


def test_update_whose_file_is_missing_does_not_keep_a_later_one_from_another_path(
    lib: Library, kinds: Kinds
) -> None:
    report = lib.set_paths({"a": "missing.flac", "c": "free.flac"})
    assert (report.updated, kinds(report)) == (["c"], {"a": FileNotFoundError})


class BytesLocation:
    """A path-like object that gives its path as bytes."""

    def __fspath__(self) -> bytes:
        return b"spare.flac"


# Each wrong item comes after an update that could be applied, so that an early stop would show.
MALFORMED = [
    pytest.param([("a", "free.flac")], id="list of pairs"),
    pytest.param(["free.flac"], id="list of paths"),
    pytest.param("free.flac", id="bare str"),
    pytest.param(None, id="None"),
    pytest.param({"a": "free.flac", "c": 7}, id="int path"),
    pytest.param({"a": "free.flac", "c": None}, id="None path"),
    pytest.param({"a": "free.flac", "c": b"spare.flac"}, id="bytes path"),
    pytest.param(
        {"a": "free.flac", "absent": BytesLocation()}, id="path-like that gives bytes, unknown key"
    ),
    pytest.param({"a": "free.flac", 1.5: "spare.flac"}, id="float key"),
    pytest.param({"a": "free.flac", True: "spare.flac"}, id="bool key"),
    pytest.param({"a": "free.flac", None: "spare.flac"}, id="None key"),
    pytest.param({"a": "free.flac", b"c": "spare.flac"}, id="bytes key"),
]


@pytest.mark.parametrize("paths", MALFORMED)
def test_malformed_paths_raise_type_error(lib: Library, paths: Any) -> None:
    with pytest.raises(TypeError):
        lib.set_paths(paths)


@pytest.mark.parametrize("paths", MALFORMED)
def test_malformed_paths_change_nothing(lib: Library, paths: Any, tracks: Tracks) -> None:
    before = tracks(lib)
    with pytest.raises(TypeError):
        lib.set_paths(paths)
    assert tracks(lib) == before


@pytest.mark.parametrize("keep_analysis", [1, 0, "yes", None], ids=["1", "0", "str", "None"])
def test_keep_analysis_that_is_not_a_bool_raises_type_error(
    lib: Library, keep_analysis: Any
) -> None:
    with pytest.raises(TypeError):
        lib.set_paths({"b": "free.flac"}, keep_analysis=keep_analysis)


@pytest.mark.parametrize("keep_analysis", [1, 0, "yes", None], ids=["1", "0", "str", "None"])
def test_keep_analysis_that_is_not_a_bool_changes_nothing(
    lib: Library, keep_analysis: Any, tracks: Tracks
) -> None:
    before = tracks(lib)
    with pytest.raises(TypeError):
        lib.set_paths({"b": "free.flac"}, keep_analysis=keep_analysis)
    assert tracks(lib) == before


def test_keep_analysis_given_by_position_is_rejected(lib: Library) -> None:
    set_paths: Any = lib.set_paths
    with pytest.raises(TypeError):
        set_paths({"b": "free.flac"}, True)


def test_wrong_type_is_raised_rather_than_an_unknown_key_collected(lib: Library) -> None:
    paths: Any = {"absent": "free.flac", "a": 7}
    with pytest.raises(TypeError):
        lib.set_paths(paths)


@pytest.mark.parametrize("name", ["updated", "failed"])
def test_report_attribute_cannot_be_reassigned(lib: Library, name: str) -> None:
    report = lib.set_paths({"a": "free.flac"})
    with pytest.raises(AttributeError):
        setattr(report, name, None)


@pytest.mark.parametrize("name", ["updated", "failed"])
def test_report_attribute_cannot_be_deleted(lib: Library, name: str) -> None:
    report = lib.set_paths({"a": "free.flac"})
    with pytest.raises(AttributeError):
        delattr(report, name)


def test_report_cannot_be_given_a_new_attribute(lib: Library) -> None:
    report = lib.set_paths({"a": "free.flac"})
    name = "extra"
    with pytest.raises(AttributeError):
        setattr(report, name, None)


# The next three pass when run whatever the annotations say. What they pin is that the type
# checker, which also goes over the tests, accepts each of these ways of writing a batch.


def test_dict_typed_with_int_keys_is_accepted(lib: Library) -> None:
    lib.add_track("free.flac", key=7)
    batch: dict[int, str] = {7: "spare.flac"}
    assert lib.set_paths(batch).updated == [7]


def test_dict_typed_with_str_keys_and_path_values_is_accepted(lib: Library) -> None:
    batch: dict[str, Path] = {"a": Path("free.flac")}
    assert lib.set_paths(batch).updated == ["a"]


def test_dict_of_str_and_int_keys_written_in_the_call_is_accepted(lib: Library) -> None:
    lib.add_track("free.flac", key=7)
    assert lib.set_paths({"a": "spare.flac", 7: "free.flac"}).updated == ["a", 7]

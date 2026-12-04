"""Track bookkeeping: the keys and paths that are accepted, and the table that holds the tracks."""

import errno
from pathlib import Path
from typing import Any

import pytest

from mlx_music_similarity.errors import DuplicateKeyError, DuplicatePathError
from mlx_music_similarity.library._tracks import (
    TrackState,
    TrackTable,
    default_key,
    normalise_path,
    validate_key,
)

MUSIC = Path("/music")


class Location:
    """A path-like object that is not a `Path`."""

    def __init__(self, text: str) -> None:
        self._text = text

    def __fspath__(self) -> str:
        return self._text


def test_str_key_is_accepted() -> None:
    validate_key("song")


def test_int_key_is_accepted() -> None:
    validate_key(7)


@pytest.mark.parametrize("key", [True, False])
def test_bool_key_is_rejected(key: bool) -> None:
    with pytest.raises(TypeError):
        validate_key(key)


def test_float_key_is_rejected() -> None:
    with pytest.raises(TypeError):
        validate_key(1.5)


def test_none_key_is_rejected() -> None:
    with pytest.raises(TypeError):
        validate_key(None)


@pytest.mark.parametrize("key", [b"song", ("song",), Path("song")], ids=["bytes", "tuple", "Path"])
def test_key_of_another_type_is_rejected(key: object) -> None:
    with pytest.raises(TypeError):
        validate_key(key)


def test_str_path_is_accepted(tmp_path: Path) -> None:
    resolved = tmp_path.resolve()
    assert normalise_path(str(resolved / "a.mp3")) == resolved / "a.mp3"


def test_path_object_is_accepted(tmp_path: Path) -> None:
    resolved = tmp_path.resolve()
    assert normalise_path(resolved / "a.mp3") == resolved / "a.mp3"


def test_other_path_like_object_is_accepted(tmp_path: Path) -> None:
    resolved = tmp_path.resolve()
    assert normalise_path(Location(str(resolved / "a.mp3"))) == resolved / "a.mp3"


@pytest.mark.parametrize(
    "path", [7, 1.5, None, b"a.mp3", ["a.mp3"]], ids=["int", "float", "None", "bytes", "list"]
)
def test_path_of_another_type_is_rejected(path: Any) -> None:
    with pytest.raises(TypeError):
        normalise_path(path)


class BytesLocation:
    """A path-like object that gives its path as bytes."""

    def __fspath__(self) -> bytes:
        return b"a.mp3"


def test_path_like_object_that_gives_bytes_is_rejected() -> None:
    path: Any = BytesLocation()
    with pytest.raises(TypeError, match="must give its path as a str"):
        normalise_path(path)


def test_relative_path_is_made_absolute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert normalise_path("a.mp3") == tmp_path.resolve() / "a.mp3"


def test_home_folder_shorthand_is_expanded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    assert normalise_path("~/a.mp3") == tmp_path.resolve() / "a.mp3"


def test_name_that_starts_with_a_tilde_and_names_no_user_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert normalise_path("~b.mp3") == tmp_path.resolve() / "~b.mp3"


# pathlib drops a leading `./` before it looks for the tilde, and so does the library.
@pytest.mark.parametrize("path", ["./~/a.mp3", Path("./~/a.mp3")], ids=["str", "Path"])
def test_home_folder_shorthand_after_a_leading_dot_step_is_expanded(
    path: str | Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    assert normalise_path(path) == tmp_path.resolve() / "home" / "a.mp3"


def test_name_that_starts_with_a_tilde_after_a_leading_dot_step_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert normalise_path("./~b.mp3") == tmp_path.resolve() / "~b.mp3"


def test_parent_folder_step_is_removed(tmp_path: Path) -> None:
    resolved = tmp_path.resolve()
    assert normalise_path(resolved / "albums" / ".." / "a.mp3") == resolved / "a.mp3"


def test_symlink_is_resolved(tmp_path: Path) -> None:
    target = tmp_path.resolve() / "a.mp3"
    target.touch()
    link = tmp_path / "link.mp3"
    link.symlink_to(target)
    assert normalise_path(link) == target


# Which paths `Path.resolve` refuses, and how, differs between Python versions, so a
# stand-in refuses here. The tests of the library methods use real paths.
@pytest.mark.parametrize(
    ("refusal", "code"),
    [
        (RuntimeError("Symlink loop from 'a.mp3'"), errno.ELOOP),
        (ValueError("lstat: embedded null character in path"), errno.EINVAL),
    ],
    ids=["symlink loop", "null character"],
)
def test_path_that_cannot_be_resolved_raises_os_error(
    refusal: Exception, code: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: Path, strict: bool = False) -> Path:
        raise refusal

    monkeypatch.setattr(Path, "resolve", refuse)
    with pytest.raises(OSError) as raised:
        normalise_path("a.mp3")
    assert (raised.value.errno, raised.value.filename) == (code, "a.mp3")


@pytest.mark.parametrize("path", ["a.mp3", "~/a.mp3", "albums/../a.mp3"])
def test_default_key_is_the_path_text_as_passed(path: str) -> None:
    assert default_key(path) == path


def test_default_key_of_a_path_object_is_its_text() -> None:
    assert default_key(Path("albums/../a.mp3")) == "albums/../a.mp3"


def test_tracks_are_listed_in_the_order_they_were_added() -> None:
    table = TrackTable()
    for key in ["b", "a", "c"]:
        table.add(key, MUSIC / f"{key}.mp3")
    assert [track.key for track in table] == ["b", "a", "c"]


def test_track_is_found_by_its_key() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    added = table.add("b", MUSIC / "b.mp3")
    found = table.by_key("b")
    assert found is added
    assert (found.key, found.path) == ("b", MUSIC / "b.mp3")


def test_str_and_int_keys_with_the_same_digits_are_different_tracks() -> None:
    table = TrackTable()
    table.add("44", MUSIC / "text.mp3")
    table.add(44, MUSIC / "number.mp3")
    assert table.by_key("44").path == MUSIC / "text.mp3"
    assert table.by_key(44).path == MUSIC / "number.mp3"


def test_looking_up_an_absent_key_raises_key_error() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    with pytest.raises(KeyError):
        table.by_key("b")


def test_track_is_found_by_its_normalised_path(tmp_path: Path) -> None:
    table = TrackTable()
    table.add("a", normalise_path(tmp_path / "a.mp3"))
    added = table.add("b", normalise_path(tmp_path / "albums" / ".." / "b.mp3"))
    assert table.by_path(normalise_path(tmp_path / "b.mp3")) is added


def test_looking_up_an_absent_path_finds_nothing() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    assert table.by_path(MUSIC / "b.mp3") is None


def test_adding_an_existing_key_is_a_duplicate_key() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    with pytest.raises(DuplicateKeyError):
        table.add("a", MUSIC / "b.mp3")


def test_adding_an_existing_path_under_another_key_is_a_duplicate_path(tmp_path: Path) -> None:
    table = TrackTable()
    table.add("a", normalise_path(tmp_path / "a.mp3"))
    with pytest.raises(DuplicatePathError):
        table.add("b", normalise_path(tmp_path / "albums" / ".." / "a.mp3"))


def test_adding_the_same_key_and_path_again_is_a_duplicate_key() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    with pytest.raises(DuplicateKeyError):
        table.add("a", MUSIC / "a.mp3")


def test_rejected_duplicate_leaves_the_table_unchanged() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    with pytest.raises(DuplicatePathError):
        table.add("b", MUSIC / "a.mp3")
    with pytest.raises(DuplicateKeyError):
        table.add("a", MUSIC / "c.mp3")
    assert [(track.key, track.path) for track in table] == [("a", MUSIC / "a.mp3")]
    assert table.by_path(MUSIC / "c.mp3") is None
    with pytest.raises(KeyError):
        table.by_key("b")


def test_new_track_is_pending() -> None:
    table = TrackTable()
    assert table.add("a", MUSIC / "a.mp3").state is TrackState.PENDING


def test_state_set_on_a_track_is_kept_by_the_table() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3").state = TrackState.ANALYSED
    table.add("b", MUSIC / "b.mp3")
    assert [track.state for track in table] == [TrackState.ANALYSED, TrackState.PENDING]


def test_removed_track_is_no_longer_listed() -> None:
    table = TrackTable()
    for key in ["b", "a", "c"]:
        table.add(key, MUSIC / f"{key}.mp3")
    table.remove("a")
    assert [track.key for track in table] == ["b", "c"]


def test_removing_a_track_frees_its_key() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    table.remove("a")
    table.add("a", MUSIC / "b.mp3")
    assert table.by_key("a").path == MUSIC / "b.mp3"


def test_removing_a_track_frees_its_path() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    table.remove("a")
    assert table.by_path(MUSIC / "a.mp3") is None
    added = table.add("b", MUSIC / "a.mp3")
    assert table.by_path(MUSIC / "a.mp3") is added


def test_removing_an_absent_key_raises_key_error() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    with pytest.raises(KeyError):
        table.remove("b")


def test_table_counts_its_tracks() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    table.add("b", MUSIC / "b.mp3")
    assert len(table) == 2


def test_key_of_a_track_is_in_the_table() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    assert "a" in table


def test_key_of_no_track_is_not_in_the_table() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    assert "b" not in table


def test_setting_a_path_changes_the_path_of_the_track() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    table.set_path("a", MUSIC / "moved.mp3")
    assert table.by_key("a").path == MUSIC / "moved.mp3"


def test_setting_a_path_returns_the_track() -> None:
    table = TrackTable()
    added = table.add("a", MUSIC / "a.mp3")
    assert table.set_path("a", MUSIC / "moved.mp3") is added


def test_track_is_found_by_the_path_it_was_set_to() -> None:
    table = TrackTable()
    added = table.add("a", MUSIC / "a.mp3")
    table.set_path("a", MUSIC / "moved.mp3")
    assert table.by_path(MUSIC / "moved.mp3") is added


def test_setting_a_path_frees_the_old_path() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    table.set_path("a", MUSIC / "moved.mp3")
    assert table.by_path(MUSIC / "a.mp3") is None
    added = table.add("b", MUSIC / "a.mp3")
    assert table.by_path(MUSIC / "a.mp3") is added


def test_setting_a_path_keeps_the_track_in_its_position() -> None:
    table = TrackTable()
    for key in ["b", "a", "c"]:
        table.add(key, MUSIC / f"{key}.mp3")
    table.set_path("a", MUSIC / "moved.mp3")
    assert [track.key for track in table] == ["b", "a", "c"]


def test_setting_a_path_leaves_the_state_of_the_track_alone() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3").state = TrackState.ANALYSED
    table.set_path("a", MUSIC / "moved.mp3")
    assert table.by_key("a").state is TrackState.ANALYSED


def test_setting_the_path_a_track_already_has_keeps_it_found_by_that_path() -> None:
    table = TrackTable()
    added = table.add("a", MUSIC / "a.mp3")
    table.set_path("a", MUSIC / "a.mp3")
    assert added.path == MUSIC / "a.mp3"
    assert table.by_path(MUSIC / "a.mp3") is added


def test_setting_the_path_of_another_track_is_a_duplicate_path() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    table.add("b", MUSIC / "b.mp3")
    with pytest.raises(DuplicatePathError):
        table.set_path("a", MUSIC / "b.mp3")


def test_setting_the_path_of_an_absent_key_raises_key_error() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    with pytest.raises(KeyError):
        table.set_path("b", MUSIC / "b.mp3")


def test_rejected_path_leaves_the_table_unchanged() -> None:
    table = TrackTable()
    first = table.add("a", MUSIC / "a.mp3")
    second = table.add("b", MUSIC / "b.mp3")
    with pytest.raises(DuplicatePathError):
        table.set_path("a", MUSIC / "b.mp3")
    with pytest.raises(KeyError):
        table.set_path("c", MUSIC / "c.mp3")
    assert [(track.key, track.path) for track in table] == [
        ("a", MUSIC / "a.mp3"),
        ("b", MUSIC / "b.mp3"),
    ]
    assert table.by_path(MUSIC / "a.mp3") is first
    assert table.by_path(MUSIC / "b.mp3") is second
    assert table.by_path(MUSIC / "c.mp3") is None


def test_path_that_no_track_has_passes_the_check_for_a_path_change() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    table.check_path_change("a", MUSIC / "moved.mp3")


def test_path_the_track_already_has_passes_the_check_for_a_path_change() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    table.check_path_change("a", MUSIC / "a.mp3")


def test_path_of_another_track_fails_the_check_for_a_path_change() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    table.add("b", MUSIC / "b.mp3")
    with pytest.raises(DuplicatePathError):
        table.check_path_change("a", MUSIC / "b.mp3")


def test_absent_key_fails_the_check_for_a_path_change() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    with pytest.raises(KeyError):
        table.check_path_change("b", MUSIC / "b.mp3")


def test_absent_key_is_reported_before_the_path_of_another_track() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    with pytest.raises(KeyError):
        table.check_path_change("b", MUSIC / "a.mp3")


def test_checking_a_path_change_changes_nothing() -> None:
    table = TrackTable()
    added = table.add("a", MUSIC / "a.mp3")
    table.check_path_change("a", MUSIC / "moved.mp3")
    assert added.path == MUSIC / "a.mp3"
    assert table.by_path(MUSIC / "a.mp3") is added
    assert table.by_path(MUSIC / "moved.mp3") is None


def paths_in(table: TrackTable) -> dict[str | int, Path]:
    """Return the path of each track in the table, under its key, in the order of the tracks."""
    return {track.key: track.path for track in table}


@pytest.fixture
def trio() -> TrackTable:
    """A table with the tracks "a", "b" and "c", in that order, each at the file named after it."""
    table = TrackTable()
    for key in ["a", "b", "c"]:
        table.add(key, MUSIC / f"{key}.mp3")
    return table


def test_setting_paths_together_changes_the_path_of_each_track(trio: TrackTable) -> None:
    trio.set_paths({"c": MUSIC / "moved.mp3", "a": MUSIC / "other.mp3"})
    assert paths_in(trio) == {
        "a": MUSIC / "other.mp3",
        "b": MUSIC / "b.mp3",
        "c": MUSIC / "moved.mp3",
    }


def test_two_tracks_can_swap_paths_when_set_together(trio: TrackTable) -> None:
    trio.set_paths({"a": MUSIC / "b.mp3", "b": MUSIC / "a.mp3"})
    assert paths_in(trio) == {"a": MUSIC / "b.mp3", "b": MUSIC / "a.mp3", "c": MUSIC / "c.mp3"}


def test_three_tracks_can_pass_their_paths_round_when_set_together(trio: TrackTable) -> None:
    trio.set_paths({"a": MUSIC / "b.mp3", "b": MUSIC / "c.mp3", "c": MUSIC / "a.mp3"})
    assert paths_in(trio) == {"a": MUSIC / "b.mp3", "b": MUSIC / "c.mp3", "c": MUSIC / "a.mp3"}


@pytest.mark.parametrize("order", [["a", "b"], ["b", "a"]], ids=["taker first", "leaver first"])
def test_track_can_take_the_path_another_leaves_when_set_together(
    trio: TrackTable, order: list[str]
) -> None:
    paths = {"a": MUSIC / "b.mp3", "b": MUSIC / "moved.mp3"}
    trio.set_paths({key: paths[key] for key in order})
    assert paths_in(trio) == {"a": MUSIC / "b.mp3", "b": MUSIC / "moved.mp3", "c": MUSIC / "c.mp3"}


def test_tracks_are_found_by_the_paths_they_swapped() -> None:
    table = TrackTable()
    first = table.add("a", MUSIC / "a.mp3")
    second = table.add("b", MUSIC / "b.mp3")
    table.set_paths({"a": MUSIC / "b.mp3", "b": MUSIC / "a.mp3"})
    assert table.by_path(MUSIC / "b.mp3") is first
    assert table.by_path(MUSIC / "a.mp3") is second


def test_setting_paths_together_frees_a_path_that_no_track_has_afterwards(trio: TrackTable) -> None:
    trio.set_paths({"a": MUSIC / "b.mp3", "b": MUSIC / "moved.mp3"})
    assert trio.by_path(MUSIC / "a.mp3") is None
    added = trio.add("d", MUSIC / "a.mp3")
    assert trio.by_path(MUSIC / "a.mp3") is added


def test_setting_paths_together_keeps_the_tracks_in_their_positions(trio: TrackTable) -> None:
    trio.set_paths({"c": MUSIC / "a.mp3", "a": MUSIC / "c.mp3"})
    assert [track.key for track in trio] == ["a", "b", "c"]


def test_setting_paths_together_leaves_the_states_of_the_tracks_alone(trio: TrackTable) -> None:
    trio.by_key("a").state = TrackState.ANALYSED
    trio.set_paths({"a": MUSIC / "b.mp3", "b": MUSIC / "a.mp3"})
    assert [track.state for track in trio] == [
        TrackState.ANALYSED,
        TrackState.PENDING,
        TrackState.PENDING,
    ]


def test_path_a_track_already_has_may_be_among_paths_set_together(trio: TrackTable) -> None:
    kept = trio.by_key("a")
    trio.set_paths({"a": MUSIC / "a.mp3", "b": MUSIC / "moved.mp3"})
    assert kept.path == MUSIC / "a.mp3"
    assert trio.by_path(MUSIC / "a.mp3") is kept


def test_setting_no_paths_together_changes_nothing(trio: TrackTable) -> None:
    before = paths_in(trio)
    trio.set_paths({})
    assert paths_in(trio) == before


def test_path_of_a_track_that_stays_is_a_duplicate_path_when_set_together(trio: TrackTable) -> None:
    with pytest.raises(DuplicatePathError):
        trio.set_paths({"a": MUSIC / "moved.mp3", "b": MUSIC / "c.mp3"})


def test_path_of_a_track_set_to_its_own_path_is_a_duplicate_path_when_set_together(
    trio: TrackTable,
) -> None:
    with pytest.raises(DuplicatePathError):
        trio.set_paths({"a": MUSIC / "b.mp3", "b": MUSIC / "b.mp3"})


def test_same_path_for_two_tracks_is_a_duplicate_path_when_set_together(trio: TrackTable) -> None:
    with pytest.raises(DuplicatePathError):
        trio.set_paths({"a": MUSIC / "moved.mp3", "b": MUSIC / "moved.mp3"})


def test_same_path_for_two_tracks_is_a_duplicate_path_even_if_its_holder_leaves(
    trio: TrackTable,
) -> None:
    with pytest.raises(DuplicatePathError):
        trio.set_paths({"a": MUSIC / "c.mp3", "b": MUSIC / "c.mp3", "c": MUSIC / "moved.mp3"})


def test_absent_key_among_paths_set_together_raises_key_error(trio: TrackTable) -> None:
    with pytest.raises(KeyError):
        trio.set_paths({"a": MUSIC / "moved.mp3", "d": MUSIC / "d.mp3"})


@pytest.mark.parametrize(
    ("paths", "error"),
    [
        ({"a": MUSIC / "moved.mp3", "b": MUSIC / "c.mp3"}, DuplicatePathError),
        ({"a": MUSIC / "moved.mp3", "b": MUSIC / "moved.mp3"}, DuplicatePathError),
        ({"a": MUSIC / "moved.mp3", "d": MUSIC / "d.mp3"}, KeyError),
    ],
    ids=["path of a track that stays", "same path twice", "absent key"],
)
def test_rejected_paths_set_together_leave_the_table_unchanged(
    trio: TrackTable, paths: dict[str | int, Path], error: type[Exception]
) -> None:
    before = paths_in(trio)
    holders = {path: trio.by_path(path) for path in before.values()}
    with pytest.raises(error):
        trio.set_paths(paths)
    assert paths_in(trio) == before
    assert {path: trio.by_path(path) for path in before.values()} == holders
    assert trio.by_path(MUSIC / "moved.mp3") is None
    assert trio.by_path(MUSIC / "d.mp3") is None

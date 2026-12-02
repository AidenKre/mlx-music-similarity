"""Track bookkeeping: the keys and paths that are accepted, and the table that holds the tracks."""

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


def test_relative_path_is_made_absolute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert normalise_path("a.mp3") == tmp_path.resolve() / "a.mp3"


def test_home_folder_shorthand_is_expanded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    assert normalise_path("~/a.mp3") == tmp_path.resolve() / "a.mp3"


def test_parent_folder_step_is_removed(tmp_path: Path) -> None:
    resolved = tmp_path.resolve()
    assert normalise_path(resolved / "albums" / ".." / "a.mp3") == resolved / "a.mp3"


def test_symlink_is_resolved(tmp_path: Path) -> None:
    target = tmp_path.resolve() / "a.mp3"
    target.touch()
    link = tmp_path / "link.mp3"
    link.symlink_to(target)
    assert normalise_path(link) == target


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

"""The table that holds the tracks."""

from pathlib import Path

import pytest

from mlx_music_similarity.errors import DuplicateKeyError, DuplicatePathError
from mlx_music_similarity.library._helpers import normalise_path
from mlx_music_similarity.library._tracks import TrackState, TrackTable

MUSIC = Path("/music")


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


def test_track_added_later_has_a_higher_place() -> None:
    table = TrackTable()
    places = [table.add(key, MUSIC / f"{key}.mp3").place for key in ["b", "a", "c"]]
    assert places[0] < places[1] < places[2]


def test_track_added_after_a_removal_is_placed_after_every_track_that_stayed() -> None:
    table = TrackTable()
    for key in ["a", "b", "c"]:
        table.add(key, MUSIC / f"{key}.mp3")
    table.remove("a")
    added = table.add("d", MUSIC / "d.mp3")
    assert added.place > table.by_key("c").place


def test_new_track_has_no_row() -> None:
    table = TrackTable()
    assert table.add("a", MUSIC / "a.mp3").row is None


def test_row_set_for_a_track_is_kept_on_the_track() -> None:
    table = TrackTable()
    added = table.add("a", MUSIC / "a.mp3")
    table.set_row("a", 3)
    assert added.row == 3


def test_track_is_found_by_its_row() -> None:
    table = TrackTable()
    first = table.add("a", MUSIC / "a.mp3")
    second = table.add("b", MUSIC / "b.mp3")
    table.set_row("b", 0)
    table.set_row("a", 1)
    assert table.by_row(0) is second
    assert table.by_row(1) is first


def test_looking_up_a_row_that_no_track_has_raises_key_error() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    table.set_row("a", 0)
    with pytest.raises(KeyError):
        table.by_row(1)


def test_setting_a_row_leaves_the_state_of_the_track_alone() -> None:
    table = TrackTable()
    added = table.add("a", MUSIC / "a.mp3")
    table.set_row("a", 0)
    assert added.state is TrackState.PENDING


def test_setting_the_row_of_an_absent_key_raises_key_error() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    with pytest.raises(KeyError):
        table.set_row("b", 0)


def test_setting_a_second_row_for_a_track_raises_value_error() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    table.set_row("a", 0)
    with pytest.raises(ValueError, match="row"):
        table.set_row("a", 1)


def test_rejected_second_row_leaves_the_table_unchanged() -> None:
    table = TrackTable()
    added = table.add("a", MUSIC / "a.mp3")
    table.set_row("a", 0)
    with pytest.raises(ValueError, match="row"):
        table.set_row("a", 1)
    assert added.row == 0
    assert table.by_row(0) is added
    with pytest.raises(KeyError):
        table.by_row(1)


def test_removing_a_track_frees_its_row() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    table.set_row("a", 0)
    table.remove("a")
    with pytest.raises(KeyError):
        table.by_row(0)


def test_clearing_a_row_leaves_the_track_without_one() -> None:
    table = TrackTable()
    added = table.add("a", MUSIC / "a.mp3")
    table.set_row("a", 3)
    table.clear_row("a")
    assert added.row is None


def test_clearing_a_row_returns_the_row_the_track_had() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    table.set_row("a", 3)
    assert table.clear_row("a") == 3


def test_cleared_row_no_longer_finds_the_track() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    table.set_row("a", 3)
    table.clear_row("a")
    with pytest.raises(KeyError):
        table.by_row(3)


def test_clearing_a_row_leaves_the_rows_of_the_other_tracks_alone() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    other = table.add("b", MUSIC / "b.mp3")
    table.set_row("a", 0)
    table.set_row("b", 1)
    table.clear_row("a")
    assert other.row == 1
    assert table.by_row(1) is other


def test_clearing_the_row_of_a_track_without_one_returns_none() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    assert table.clear_row("a") is None


def test_clearing_a_row_leaves_the_state_of_the_track_alone() -> None:
    table = TrackTable()
    added = table.add("a", MUSIC / "a.mp3")
    table.set_row("a", 0)
    added.state = TrackState.ANALYSED
    table.clear_row("a")
    assert added.state is TrackState.ANALYSED


def test_clearing_the_row_of_an_absent_key_raises_key_error() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    with pytest.raises(KeyError):
        table.clear_row("b")


def test_track_whose_row_was_cleared_can_be_given_a_row_again() -> None:
    table = TrackTable()
    added = table.add("a", MUSIC / "a.mp3")
    table.set_row("a", 0)
    table.clear_row("a")
    table.set_row("a", 5)
    assert added.row == 5
    assert table.by_row(5) is added


@pytest.fixture
def rowed() -> TrackTable:
    """A table with the tracks "a", "b", "c" and "d", in that order.

    The rows were given against that order: "c" has row 0, "a" row 1 and "d" row 2. The
    track "b" has none.
    """
    table = TrackTable()
    for key in ["a", "b", "c", "d"]:
        table.add(key, MUSIC / f"{key}.mp3")
    for row, key in enumerate(["c", "a", "d"]):
        table.set_row(key, row)
    return table


def rows_in(table: TrackTable) -> dict[str | int, int | None]:
    """Return the row of each track, under its key."""
    return {track.key: track.row for track in table}


def test_rows_are_listed_in_the_order_of_their_tracks(rowed: TrackTable) -> None:
    assert rowed.rows() == [1, 0, 2]


def test_table_without_rows_lists_none() -> None:
    table = TrackTable()
    table.add("a", MUSIC / "a.mp3")
    assert table.rows() == []


def test_cleared_row_is_no_longer_listed(rowed: TrackTable) -> None:
    rowed.clear_row("c")
    assert rowed.rows() == [1, 2]


def test_row_of_a_removed_track_is_no_longer_listed(rowed: TrackTable) -> None:
    rowed.remove("a")
    assert rowed.rows() == [0, 2]


def renumber(table: TrackTable, new_rows: dict[int, int]) -> None:
    """Renumber the rows of `table` in the two steps it has for that: plan, then apply."""
    table.apply_rows(table.plan_rows(new_rows))


def test_renumbering_gives_each_track_its_new_row(rowed: TrackTable) -> None:
    renumber(rowed, {1: 0, 0: 1, 2: 7})
    assert rows_in(rowed) == {"a": 0, "b": None, "c": 1, "d": 7}


def test_tracks_are_found_by_their_new_rows_after_renumbering(rowed: TrackTable) -> None:
    renumber(rowed, {1: 0, 0: 1, 2: 7})
    assert rowed.by_row(0) is rowed.by_key("a")
    assert rowed.by_row(1) is rowed.by_key("c")
    assert rowed.by_row(7) is rowed.by_key("d")


def test_row_that_was_renumbered_away_finds_no_track(rowed: TrackTable) -> None:
    renumber(rowed, {1: 0, 0: 1, 2: 7})
    with pytest.raises(KeyError):
        rowed.by_row(2)


def test_plan_for_new_rows_holds_the_track_that_is_to_have_each_row(rowed: TrackTable) -> None:
    plan = rowed.plan_rows({1: 0, 0: 1, 2: 7})
    assert {row: track.key for row, track in plan.items()} == {0: "a", 1: "c", 7: "d"}


def test_planning_new_rows_changes_nothing(rowed: TrackTable) -> None:
    rowed.plan_rows({1: 0, 0: 1, 2: 7})
    assert rows_in(rowed) == {"a": 1, "b": None, "c": 0, "d": 2}
    assert [rowed.by_row(row).key for row in [0, 1, 2]] == ["c", "a", "d"]
    assert rowed.rows() == [1, 0, 2]
    with pytest.raises(KeyError):
        rowed.by_row(7)


def test_applying_a_plan_for_new_rows_again_leaves_the_table_as_the_first_time_did(
    rowed: TrackTable,
) -> None:
    plan = rowed.plan_rows({1: 0, 0: 1, 2: 7})
    rowed.apply_rows(plan)
    rowed.apply_rows(plan)
    assert rows_in(rowed) == {"a": 0, "b": None, "c": 1, "d": 7}
    assert [rowed.by_row(row).key for row in [0, 1, 7]] == ["a", "c", "d"]
    assert rowed.rows() == [0, 1, 7]


def test_applying_a_plan_for_new_rows_puts_right_what_an_interrupted_apply_left(
    rowed: TrackTable,
) -> None:
    plan = rowed.plan_rows({1: 0, 0: 1, 2: 7})
    # What an apply leaves that was interrupted after its first track: "c" has its new row,
    # which "a" still has as its old one, and tracks are still found by their old rows.
    rowed.by_key("c").row = 1
    rowed.apply_rows(plan)
    assert rows_in(rowed) == {"a": 0, "b": None, "c": 1, "d": 7}
    assert [rowed.by_row(row).key for row in [0, 1, 7]] == ["a", "c", "d"]
    assert rowed.rows() == [0, 1, 7]


def test_renumbering_without_a_new_row_for_a_track_raises_key_error(rowed: TrackTable) -> None:
    with pytest.raises(KeyError):
        rowed.plan_rows({1: 0, 0: 1})


def test_renumbering_two_tracks_to_the_same_row_raises_value_error(rowed: TrackTable) -> None:
    with pytest.raises(ValueError, match="row"):
        rowed.plan_rows({1: 0, 0: 0, 2: 1})


@pytest.mark.parametrize(
    ("new_rows", "error"),
    [({1: 5, 0: 6}, KeyError), ({1: 5, 0: 5, 2: 6}, ValueError)],
    ids=["a track without a new row", "two tracks to the same row"],
)
def test_rejected_renumbering_leaves_the_table_unchanged(
    rowed: TrackTable, new_rows: dict[int, int], error: type[Exception]
) -> None:
    with pytest.raises(error):
        rowed.plan_rows(new_rows)
    assert rows_in(rowed) == {"a": 1, "b": None, "c": 0, "d": 2}
    assert [rowed.by_row(row).key for row in [0, 1, 2]] == ["c", "a", "d"]
    with pytest.raises(KeyError):
        rowed.by_row(5)

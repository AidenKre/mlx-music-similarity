"""The tracks of a library, and the table that holds them."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from mlx_music_similarity.errors import DuplicateKeyError, DuplicatePathError


class TrackState(Enum):
    """Whether a track has been analysed yet."""

    PENDING = "pending"
    ANALYSED = "analysed"


@dataclass(slots=True)
class Track:
    """One track of a library: its key, the path stored for it, and its state.

    The table finds a track through its key, its path and its row, so none of them is to be
    reassigned here: a path or a row is set through the table. Nor is the place. The state
    may be.

    Attributes:
        key: The key of the track.
        path: The path stored for it.
        place: Where the track stands in the order the tracks were added in: of two tracks,
            the one added later has the higher place. A place says nothing else. Places do
            not count the tracks, and the place of a removed track is not used again.
        state: Whether the track has been analysed.
        row: The row its vector has in the vector store, or `None` while it has no vector.
    """

    key: str | int
    path: Path
    place: int
    state: TrackState = TrackState.PENDING
    row: int | None = None


def _path_taken(path: Path, holder: Track) -> DuplicatePathError:
    """Build the error for a path that the track `holder` already has."""
    return DuplicatePathError(f"{path} is already in the library, under the key {holder.key!r}")


class TrackTable:
    """The tracks of a library, in the order they were added.

    No two tracks share a key or a path. Adding, looking up and removing a track each take
    time that does not grow with the number of tracks. Keys and paths are taken as given:
    the caller has already checked the key and normalised the path.
    """

    def __init__(self) -> None:
        """Start with no tracks."""
        # A dict keeps insertion order, so the key index is also the order of the tracks.
        self._by_key: dict[str | int, Track] = {}
        self._by_path: dict[Path, Track] = {}
        self._by_row: dict[int, Track] = {}
        # The place of the next track. It only goes up, so no place is given out twice.
        self._next_place = 0

    def __iter__(self) -> Iterator[Track]:
        """Go through the tracks, first added first."""
        return iter(self._by_key.values())

    def __len__(self) -> int:
        """Count the tracks."""
        return len(self._by_key)

    def __contains__(self, key: str | int) -> bool:
        """Say whether a track here has this key."""
        return key in self._by_key

    def add(self, key: str | int, path: Path) -> Track:
        """Add a pending track after the ones already here, and return it.

        Args:
            key: The key of the new track.
            path: Its path, already normalised.

        Raises:
            DuplicateKeyError: If a track here has this key.
            DuplicatePathError: If a track with another key has this path.
        """
        self.check_free(key, path)
        track = Track(key, path, self._next_place)
        self._next_place += 1
        self._by_key[key] = track
        self._by_path[path] = track
        return track

    def check_free(self, key: str | int, path: Path) -> None:
        """Check that a track with this key and this normalised path could be added.

        Raises:
            DuplicateKeyError: If a track here has this key.
            DuplicatePathError: If a track with another key has this path.
        """
        if key in self._by_key:
            raise DuplicateKeyError(f"the key {key!r} is already in the library")
        holder = self._by_path.get(path)
        if holder is not None:
            raise _path_taken(path, holder)

    def by_key(self, key: str | int) -> Track:
        """Return the track with this key.

        Raises:
            KeyError: If no track here has this key.
        """
        return self._by_key[key]

    def by_path(self, path: Path) -> Track | None:
        """Return the track with this normalised path, or `None` if there is none."""
        return self._by_path.get(path)

    def by_row(self, row: int) -> Track:
        """Return the track whose vector is in this row of the vector store.

        Raises:
            KeyError: If no track here has this row.
        """
        return self._by_row[row]

    def set_row(self, key: str | int, row: int) -> None:
        """Record the row that the vector of the track with this key has in the vector store.

        The state of the track is not touched. A track that has a row is not given another
        here.

        Args:
            key: The key of the track.
            row: The row of its vector.

        Raises:
            KeyError: If no track here has this key.
            ValueError: If the track already has a row. Nothing has been changed then.
        """
        track = self._by_key[key]
        if track.row is not None:
            raise ValueError(f"the track {key!r} already has the row {track.row}")
        track.row = row
        self._by_row[row] = track

    def clear_row(self, key: str | int) -> int | None:
        """Leave the track with this key without a row, and return the row it had.

        The state of the track is not touched. For a track that has no row, nothing is
        changed and `None` is returned.

        Raises:
            KeyError: If no track here has this key.
        """
        track = self._by_key[key]
        row = track.row
        if row is not None:
            del self._by_row[row]
            track.row = None
        return row

    def rows(self) -> list[int]:
        """Return the rows of the tracks that have one, in the order of the tracks.

        The work grows with the number of tracks that have a row, not with the number of
        tracks here.
        """
        by_place = sorted((track.place, row) for row, track in self._by_row.items())
        return [row for _, row in by_place]

    def plan_rows(self, new_rows: Mapping[int, int]) -> dict[int, Track]:
        """Work out which track will have which row once every row has been renumbered.

        Nothing is changed here: the tracks keep their rows until what this returns is
        handed to `apply_rows`. A row may pass from one track to another. A track without
        a row is not in the plan.

        Args:
            new_rows: The new row of each track that has one, under the row it has now.
                What is listed under a row that no track has is not used.

        Returns:
            The track that is to have each new row, under that row.

        Raises:
            KeyError: If a track has a row that is not in `new_rows`.
            ValueError: If two tracks would have the same row afterwards.
        """
        plan = {new_rows[row]: track for row, track in self._by_row.items()}
        if len(plan) != len(self._by_row):
            raise ValueError("two tracks cannot be given the same row")
        return plan

    def apply_rows(self, plan: dict[int, Track]) -> None:
        """Give every track that has a row the row that `plan` holds for it.

        This only assigns what the plan holds, so it raises no error of its own, and
        doing it again leaves the table as doing it once does. When it is interrupted
        part-way, some tracks have their new rows and the others do not, and doing it
        once more to the end puts that right.

        Args:
            plan: What `plan_rows` returned, with no row set, cleared or removed in this
                table since. The table keeps the dict, so it is not to be changed
                afterwards.
        """
        for row, track in plan.items():
            track.row = row
        self._by_row = plan

    def set_path(self, key: str | int, path: Path) -> Track:
        """Give the track with this key another path, and return the track.

        The track stays where it is in the order, and its state is not touched. The path it
        had can be used again. Giving a track the path it already has changes nothing.

        Args:
            key: The key of the track.
            path: Its new path, already normalised.

        Raises:
            KeyError: If no track here has this key.
            DuplicatePathError: If a track with another key has this path.
        """
        self.check_path_change(key, path)
        track = self._by_key[key]
        del self._by_path[track.path]
        track.path = path
        self._by_path[path] = track
        return track

    def check_path_change(self, key: str | int, path: Path) -> None:
        """Check that the track with this key could be given this normalised path.

        Raises:
            KeyError: If no track here has this key.
            DuplicatePathError: If a track with another key has this path.
        """
        track = self._by_key[key]
        holder = self._by_path.get(path)
        if holder is not None and holder is not track:
            raise _path_taken(path, holder)

    def set_paths(self, paths: Mapping[str | int, Path]) -> None:
        """Give several tracks other paths in one step, so that a path can pass between them.

        Only the paths as they are after the whole step have to differ from one another. So
        one track may take the path that another leaves in the same step, and two tracks
        may swap theirs. Each track stays where it is in the order, and its state is not
        touched. A track may be given the path it already has. When an error is raised,
        nothing has been changed. The work grows with the number of paths given, not with
        the number of tracks here.

        Args:
            paths: The new path of each track, already normalised, under the key of the
                track.

        Raises:
            KeyError: If no track here has one of the keys.
            DuplicatePathError: If two tracks would have the same path afterwards: two of
                those named in `paths`, or one of them and a track that is not named.
        """
        tracks = [self._by_key[key] for key in paths]
        takers: dict[Path, str | int] = {}
        for key, path in paths.items():
            holder = self._by_path.get(path)
            if holder is not None and holder.key not in paths:
                raise _path_taken(path, holder)
            # A holder named in `paths` is this track or leaves, unless two tracks aim here.
            taker = takers.setdefault(path, key)
            if taker != key:
                raise DuplicatePathError(f"{path} cannot be the path of both {taker!r} and {key!r}")
        # Every old path is let go of before any new one is taken, whatever the order.
        for track in tracks:
            del self._by_path[track.path]
        for track, path in zip(tracks, paths.values(), strict=True):
            track.path = path
            self._by_path[path] = track

    def remove(self, key: str | int) -> None:
        """Take the track with this key out, so that its key and its path can be used again.

        If it had a row, no track has that row afterwards.

        Raises:
            KeyError: If no track here has this key.
        """
        track = self._by_key.pop(key)
        del self._by_path[track.path]
        if track.row is not None:
            del self._by_row[track.row]

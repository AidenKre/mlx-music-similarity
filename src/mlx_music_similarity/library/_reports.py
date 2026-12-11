"""What a library hands back: a report on a batch of tracks, and the matches of a search."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AddReport:
    """What came of adding a batch of tracks. Its attributes cannot be set again or deleted.

    Attributes:
        added: The keys of the tracks that were added, in the order they were given.
        failed: The tracks that were turned away. Each is under the key it was to get,
            with the error that `Library.add_track` raises for it.
    """

    added: list[str | int]
    failed: dict[str | int, Exception]


@dataclass(frozen=True)
class SetPathsReport:
    """What came of a batch of path changes. Its attributes cannot be set again or deleted.

    Attributes:
        updated: The keys of the tracks whose change was made, in the order they were given.
        failed: The changes that were not made. Each is under the key it was given for,
            with the error that stopped it.
    """

    updated: list[str | int]
    failed: dict[str | int, Exception]


@dataclass(frozen=True)
class AnalyzeReport:
    """What came of analysing tracks. Its attributes cannot be set again or deleted.

    Attributes:
        analyzed: The keys of the tracks that the call analysed, in the order the tracks
            were added to the library.
        failed: The tracks that could not be analysed, which are still pending. Each is
            under its key, with the error that stopped it.
    """

    analyzed: list[str | int]
    failed: dict[str | int, Exception]


@dataclass(frozen=True)
class Match:
    """One track found by `Library.similar`. Its attributes cannot be set again or deleted.

    A match is not a tuple: what it holds is read by name only.

    Attributes:
        key: The key of the track that was found.
        score: How alike that track and the query track are. It is a finite number, and
            among the matches of one call a higher score means a closer match. Nothing
            else about it is fixed: not the range it lies in, not what any one value
            means, and not that scores from different methods, or from different versions
            of this package, can be set side by side.
    """

    key: str | int
    score: float

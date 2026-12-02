"""The reports a library hands back after working through a batch of tracks."""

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

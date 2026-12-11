"""The form a track's audio is asked for in."""

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True, slots=True)
class AudioSpec:
    """The form of the decoded audio that something needs.

    Attributes:
        sample_rate: The number of samples in a second, for each channel.
        channels: The number of channels: 1 for mono, 2 for stereo.
    """

    sample_rate: int
    channels: int

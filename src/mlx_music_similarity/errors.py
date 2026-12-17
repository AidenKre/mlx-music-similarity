"""Exception types raised by this package."""


class LibraryError(Exception):
    """Base class for every problem that is specific to this package."""


class DuplicateKeyError(LibraryError):
    """A track with this key is already in the library."""


class DuplicatePathError(LibraryError):
    """Another key in the library already refers to this file."""


class AudioDecodeError(LibraryError):
    """A file was found, but it could not be decoded as audio."""


class AnalysisError(LibraryError):
    """Audio was decoded, but it did not give a usable vector.

    Either the audio was too short or silent, or the vector worked out from it held a value
    that is not finite, or nothing but zeros.
    """


class MethodMismatchError(LibraryError):
    """The requested analysis method differs from the one the library was analysed with."""


class MissingWeightsError(LibraryError):
    """A method's files are absent from this machine, or they fail the integrity check."""


class MissingDependencyError(LibraryError):
    """An external program that the package relies on is not installed on this machine."""


class NotAnalyzedError(LibraryError):
    """The operation needs the vector of a track that has not been analysed yet."""


class LibraryFormatError(LibraryError):
    """The file handed to `load` is not one that can be read as a library."""

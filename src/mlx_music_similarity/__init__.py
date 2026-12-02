"""Music similarity with Apple's MLX framework."""

from .errors import (
    AnalysisError,
    AudioDecodeError,
    DuplicateKeyError,
    DuplicatePathError,
    LibraryError,
    LibraryFormatError,
    MethodMismatchError,
    MissingDependencyError,
    MissingWeightsError,
    NotAnalyzedError,
)
from .library._library import Library
from .library._reports import AddReport, SetPathsReport

__all__ = [
    "AddReport",
    "AnalysisError",
    "AudioDecodeError",
    "DuplicateKeyError",
    "DuplicatePathError",
    "Library",
    "LibraryError",
    "LibraryFormatError",
    "MethodMismatchError",
    "MissingDependencyError",
    "MissingWeightsError",
    "NotAnalyzedError",
    "SetPathsReport",
]

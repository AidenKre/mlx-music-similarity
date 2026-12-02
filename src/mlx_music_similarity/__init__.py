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

__all__ = [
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
]

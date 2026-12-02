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

__all__ = [
    "AnalysisError",
    "AudioDecodeError",
    "DuplicateKeyError",
    "DuplicatePathError",
    "LibraryError",
    "LibraryFormatError",
    "MethodMismatchError",
    "MissingDependencyError",
    "MissingWeightsError",
    "NotAnalyzedError",
]

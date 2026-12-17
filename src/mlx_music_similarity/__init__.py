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
from .library._reports import AddReport, AnalyzeReport, Match, SetPathsReport
from .methods._assets import download

__all__ = [
    "AddReport",
    "AnalysisError",
    "AnalyzeReport",
    "AudioDecodeError",
    "DuplicateKeyError",
    "DuplicatePathError",
    "Library",
    "LibraryError",
    "LibraryFormatError",
    "Match",
    "MethodMismatchError",
    "MissingDependencyError",
    "MissingWeightsError",
    "NotAnalyzedError",
    "SetPathsReport",
    "download",
]

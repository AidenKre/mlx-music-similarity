"""The error types: one base class, and a subclass of it for each kind of problem."""

import pytest

import mlx_music_similarity
from mlx_music_similarity import errors

SPECIFIC_ERRORS = [
    "DuplicateKeyError",
    "DuplicatePathError",
    "AudioDecodeError",
    "AnalysisError",
    "MethodMismatchError",
    "MissingWeightsError",
    "MissingDependencyError",
    "NotAnalyzedError",
    "LibraryFormatError",
]


def test_library_error_is_an_exception() -> None:
    assert issubclass(errors.LibraryError, Exception)


@pytest.mark.parametrize("name", SPECIFIC_ERRORS)
def test_specific_error_is_a_library_error(name: str) -> None:
    assert issubclass(getattr(errors, name), errors.LibraryError)


@pytest.mark.parametrize("name", ["LibraryError", *SPECIFIC_ERRORS])
def test_error_is_importable_from_the_top_of_the_package(name: str) -> None:
    assert getattr(mlx_music_similarity, name) is getattr(errors, name)

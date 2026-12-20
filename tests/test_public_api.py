"""The public names at the top of the package, pinned so that none is added or lost unnoticed.

A commit that adds or removes a public name changes `PUBLIC_NAMES` in the same commit.
"""

from types import ModuleType

import mlx_music_similarity

PUBLIC_NAMES = [
    "Library",
    "AddReport",
    "AnalyzeReport",
    "SetPathsReport",
    "Match",
    "download",
    "LibraryError",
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


def names_bound_at_the_top() -> set[str]:
    """Return the names without a leading underscore that the package's namespace holds.

    The package's own submodules are left out when they sit under their own names. Python
    binds each one there as soon as anything imports it, so which of them are present
    depends on what has been imported so far in the process, not on what `__init__.py`
    says. Everything else counts: a class or function, a module from outside the package,
    and one of the package's modules under another name.
    """
    return {
        name
        for name, value in vars(mlx_music_similarity).items()
        if not name.startswith("_") and not _is_own_submodule(name, value)
    }


def _is_own_submodule(name: str, value: object) -> bool:
    """Say whether `value` is the package's submodule called `name`."""
    return (
        isinstance(value, ModuleType)
        and value.__name__ == f"{mlx_music_similarity.__name__}.{name}"
    )


def test_public_names_are_exactly_the_pinned_ones() -> None:
    # What the package declares, which is also what `import *` gives.
    assert sorted(mlx_music_similarity.__all__) == sorted(PUBLIC_NAMES)
    # What is really there, so that nothing is importable without being declared.
    assert names_bound_at_the_top() == set(PUBLIC_NAMES)

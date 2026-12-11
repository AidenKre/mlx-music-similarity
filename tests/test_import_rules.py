"""The parts of the package import each other in one direction only.

CONTRIBUTING.md states the principle under "Imports go one way". The tables here are the
detail: a part is a folder or a module at the top of the package, and each one is either
a folder with a list of what it may use, a shared module, or an entry point.
"""

import ast
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

import pytest

PACKAGE = "mlx_music_similarity"
PACKAGE_DIR = Path(__file__).parent.parent / "src" / PACKAGE

# The folders each folder may use, besides itself and the shared modules. A folder may
# import nothing else from the package, and a part that is in none of these tables is
# treated as a folder that may use no other.
MAY_USE: dict[str, frozenset[str]] = {
    "library": frozenset({"index", "pipeline", "assets", "methods"}),
    "pipeline": frozenset({"audio", "methods"}),
    "methods": frozenset({"nn", "assets", "audio"}),
    "nn": frozenset(),
    "audio": frozenset(),
    "index": frozenset(),
    "assets": frozenset(),
}
# The modules at the bottom: every part may use them, and they import nothing from the package.
SHARED = frozenset({"errors", "_mlx", "_files"})
# The parts on top: they may import anything in the package, and no folder or shared
# module may import them.
ENTRY_POINTS = frozenset({"__init__", "__main__", "cli"})
EVERY_FOLDER = ["library", "index", "audio", "pipeline", "methods", "nn", "assets", "cli"]


def forbidden_imports(source: str, path: str) -> list[str]:
    """Return the full names imported by `source` that the rules forbid.

    `path` is the source file's path relative to the package: `nn/_layers.py`,
    `methods/tagger/_method.py`, or `errors.py` for a module at the top of the package.
    """
    location = PurePosixPath(path)
    part = location.with_suffix("").parts[0]
    if part in ENTRY_POINTS:
        return []
    allowed = {part}
    if part not in SHARED:
        allowed |= MAY_USE.get(part, frozenset()) | SHARED
    return [
        ".".join(name)
        for name in _imported_names(ast.parse(source), (PACKAGE, *location.parent.parts))
        if name[0] == PACKAGE and (len(name) == 1 or name[1] not in allowed)
    ]


def _imported_names(tree: ast.AST, package: tuple[str, ...]) -> Iterator[tuple[str, ...]]:
    """Yield the full name, split at the dots, of everything `tree` imports.

    `package` is the package holding the importing module, which relative imports start from.
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield tuple(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom) and node.level <= len(package):
            # One dot is `package` itself; each further dot goes up one level.
            base = package[: len(package) - node.level + 1] if node.level else ()
            module = node.module.split(".") if node.module else []
            for alias in node.names:
                yield (*base, *module, alias.name)


@pytest.mark.parametrize(
    ("folder", "used"),
    [
        ("library", "index"),
        ("library", "pipeline"),
        ("library", "assets"),
        ("library", "methods"),
        ("pipeline", "audio"),
        ("pipeline", "methods"),
        ("methods", "nn"),
        ("methods", "assets"),
        ("methods", "audio"),
    ],
)
def test_allowed_direction_passes(folder: str, used: str) -> None:
    source = f"from mlx_music_similarity.{used} import thing\n"
    assert forbidden_imports(source, f"{folder}/_module.py") == []


def test_nn_importing_library_fails() -> None:
    source = "from mlx_music_similarity.library import Library\n"
    assert forbidden_imports(source, "nn/_module.py") == ["mlx_music_similarity.library.Library"]


def test_methods_importing_pipeline_fails() -> None:
    source = "from mlx_music_similarity.pipeline import analyse\n"
    assert forbidden_imports(source, "methods/_module.py") == [
        "mlx_music_similarity.pipeline.analyse"
    ]


def test_index_importing_audio_fails() -> None:
    source = "from mlx_music_similarity.audio import decode\n"
    assert forbidden_imports(source, "index/_module.py") == ["mlx_music_similarity.audio.decode"]


def test_importing_a_folder_missing_from_the_importers_list_fails() -> None:
    source = "from mlx_music_similarity.audio import decode\n"
    assert forbidden_imports(source, "library/_module.py") == ["mlx_music_similarity.audio.decode"]


def test_folder_importing_the_command_line_fails() -> None:
    source = "from mlx_music_similarity.cli import main\n"
    assert forbidden_imports(source, "library/_module.py") == ["mlx_music_similarity.cli.main"]


def test_folder_importing_a_name_from_the_top_of_the_package_fails() -> None:
    source = "from mlx_music_similarity import Library\n"
    assert forbidden_imports(source, "nn/_module.py") == ["mlx_music_similarity.Library"]


def test_folder_importing_the_package_itself_fails() -> None:
    source = "import mlx_music_similarity\n"
    assert forbidden_imports(source, "nn/_module.py") == ["mlx_music_similarity"]


def test_folder_importing_a_part_the_rules_do_not_place_fails() -> None:
    source = "from mlx_music_similarity.training import loop\n"
    assert forbidden_imports(source, "nn/_module.py") == ["mlx_music_similarity.training.loop"]


def test_import_statement_is_checked() -> None:
    source = "import mlx_music_similarity.library.tracks\n"
    assert forbidden_imports(source, "nn/_module.py") == ["mlx_music_similarity.library.tracks"]


def test_import_of_a_folder_from_the_package_is_checked() -> None:
    source = "from mlx_music_similarity import library\n"
    assert forbidden_imports(source, "nn/_module.py") == ["mlx_music_similarity.library"]


def test_import_from_a_module_inside_a_folder_is_checked() -> None:
    source = "from mlx_music_similarity.library.tracks import Track\n"
    assert forbidden_imports(source, "nn/_module.py") == [
        "mlx_music_similarity.library.tracks.Track"
    ]


def test_relative_import_from_a_folder_is_checked() -> None:
    source = "from ..library import Library\n"
    assert forbidden_imports(source, "nn/_module.py") == ["mlx_music_similarity.library.Library"]


def test_relative_import_of_a_folder_is_checked() -> None:
    source = "from .. import library\n"
    assert forbidden_imports(source, "nn/_module.py") == ["mlx_music_similarity.library"]


def test_relative_import_is_resolved_from_a_nested_folder() -> None:
    source = "from ...pipeline import analyse\n"
    assert forbidden_imports(source, "methods/tagger/_module.py") == [
        "mlx_music_similarity.pipeline.analyse"
    ]


def test_relative_import_of_a_sibling_inside_the_same_folder_passes() -> None:
    source = "from ..pipeline import analyse\n"
    assert forbidden_imports(source, "methods/tagger/_module.py") == []


def test_relative_import_above_the_package_is_ignored() -> None:
    source = "from ....library import Library\n"
    assert forbidden_imports(source, "nn/_module.py") == []


def test_import_inside_a_function_is_checked() -> None:
    source = "def load() -> None:\n    from ..library import Library\n"
    assert forbidden_imports(source, "nn/_module.py") == ["mlx_music_similarity.library.Library"]


def test_every_forbidden_import_in_a_file_is_returned() -> None:
    source = "from ..library import Library\nfrom ..audio import decode\n"
    assert forbidden_imports(source, "nn/_module.py") == [
        "mlx_music_similarity.library.Library",
        "mlx_music_similarity.audio.decode",
    ]


def test_import_within_the_same_folder_passes() -> None:
    source = "from mlx_music_similarity.nn.layers import Dense\nfrom .layers import Conv\n"
    assert forbidden_imports(source, "nn/_module.py") == []


def test_imports_from_outside_the_package_pass() -> None:
    source = "import os\nfrom pathlib import Path\nimport mlx.nn\nfrom mlx import nn\n"
    assert forbidden_imports(source, "audio/_module.py") == []


@pytest.mark.parametrize("folder", EVERY_FOLDER)
def test_errors_may_be_imported_from_anywhere(folder: str) -> None:
    source = "from mlx_music_similarity.errors import Problem\nfrom .. import errors\n"
    assert forbidden_imports(source, f"{folder}/_module.py") == []


@pytest.mark.parametrize("folder", EVERY_FOLDER)
def test_mlx_module_may_be_imported_from_anywhere(folder: str) -> None:
    source = "from mlx_music_similarity._mlx import mx\nfrom .. import _mlx\n"
    assert forbidden_imports(source, f"{folder}/_module.py") == []


@pytest.mark.parametrize("folder", EVERY_FOLDER)
def test_files_module_may_be_imported_from_anywhere(folder: str) -> None:
    source = "from mlx_music_similarity._files import check_file\nfrom .. import _files\n"
    assert forbidden_imports(source, f"{folder}/_module.py") == []


@pytest.mark.parametrize("path", ["__init__.py", "__main__.py", "cli/_module.py"])
def test_entry_point_may_import_any_part(path: str) -> None:
    source = "from mlx_music_similarity.library import Library\n"
    assert forbidden_imports(source, path) == []


@pytest.mark.parametrize("module", ["errors.py", "_mlx.py", "_files.py"])
def test_shared_module_importing_a_folder_fails(module: str) -> None:
    source = "from .library import Library\n"
    assert forbidden_imports(source, module) == ["mlx_music_similarity.library.Library"]


def test_shared_module_importing_the_other_shared_module_fails() -> None:
    source = "from .errors import Problem\n"
    assert forbidden_imports(source, "_mlx.py") == ["mlx_music_similarity.errors.Problem"]


def test_part_the_rules_do_not_place_importing_a_folder_fails() -> None:
    source = "from ..nn import layer\n"
    assert forbidden_imports(source, "training/_module.py") == ["mlx_music_similarity.nn.layer"]


def test_package_follows_the_import_rules() -> None:
    sources = sorted(PACKAGE_DIR.rglob("*.py"))
    assert sources, f"no source files found under {PACKAGE_DIR}"
    violations = {}
    for source in sources:
        path = source.relative_to(PACKAGE_DIR).as_posix()
        if forbidden := forbidden_imports(source.read_text(encoding="utf-8"), path):
            violations[path] = forbidden
    assert violations == {}

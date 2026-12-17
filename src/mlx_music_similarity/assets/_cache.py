"""Where the files that methods depend on are kept on this machine."""

import os
import sys
from collections.abc import Mapping
from pathlib import Path

# The name of the package's own folder inside the folder where a user's caches go.
_FOLDER = "mlx-music-similarity"

# The environment variable that names the cache folder outright, wherever caches usually go.
_OVERRIDE = "MLX_MUSIC_SIMILARITY_CACHE"


def cache_folder(
    *,
    platform: str = sys.platform,
    environ: Mapping[str, str] = os.environ,
    home: Path | None = None,
) -> Path:
    """Return the folder that holds the files of every method, without creating it.

    The override variable names the folder itself on every platform, and a relative path in
    it starts from the working directory. Without it the folder is the package's own, among
    the caches of the user: in `Library/Caches` of the home folder on macOS, and elsewhere
    in `XDG_CACHE_HOME`, or in `.cache` of the home folder when that names no folder. A
    variable that is empty counts as unset, and so does an `XDG_CACHE_HOME` that is not an
    absolute path.

    Args:
        platform: The name of the platform, as `sys.platform` gives it.
        environ: The environment variables to read.
        home: The home folder of the user. If None, it is asked for when it is needed.
    """
    if override := environ.get(_OVERRIDE):
        return Path(override).absolute()
    if home is None:
        home = Path.home()
    if platform == "darwin":
        return home / "Library" / "Caches" / _FOLDER
    caches = Path(environ.get("XDG_CACHE_HOME", ""))
    return (caches if caches.is_absolute() else home / ".cache") / _FOLDER


def method_folder(
    name: str,
    version: int,
    *,
    platform: str = sys.platform,
    environ: Mapping[str, str] = os.environ,
    home: Path | None = None,
) -> Path:
    """Return the folder that holds the files of one version of one method, without creating it.

    It is inside the cache folder, which the last three arguments decide as they do for
    `cache_folder`. A version of a method has a folder to itself, so what two installs of
    the package fetched for different versions of the method is kept apart.

    Args:
        name: The name of the method.
        version: The version of the method.
        platform: The name of the platform, as `sys.platform` gives it.
        environ: The environment variables to read.
        home: The home folder of the user. If None, it is asked for when it is needed.
    """
    return cache_folder(platform=platform, environ=environ, home=home) / name / str(version)

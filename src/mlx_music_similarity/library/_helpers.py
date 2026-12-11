"""Helpers of the library: the checks and the forms of the keys and paths it is given."""

import errno
import os
from pathlib import Path


def validate_key(key: object) -> None:
    """Check that `key` can be used as a track key.

    Raises:
        TypeError: If `key` is not a `str` or an `int`. A `bool` counts as neither here.
    """
    if isinstance(key, bool) or not isinstance(key, str | int):
        raise TypeError(f"a key must be a str or an int, not {type(key).__name__}")


def normalise_path(path: str | os.PathLike[str]) -> Path:
    """Return the form of `path` that a library stores: absolute, with symlinks followed.

    The path is read as `pathlib.Path` reads it, which drops a leading `./`. A first part
    `~` or `~user` then stands for a home folder. A `~name` that names no user is left as
    it is, so a file whose own name starts with `~` can be given by that name.

    Raises:
        TypeError: If `path` is not a `str` or an `os.PathLike`, or is an `os.PathLike`
            that does not give its path as a `str`.
        OSError: If `pathlib` refuses to follow the path to its end: with `errno.EINVAL`
            when it has a character in it that no path can have, such as a null character,
            and with `errno.ELOOP` when its symlinks lead round in a circle. Python 3.12
            refuses such a circle. Later versions do not: there nothing is raised, and the
            path comes back with the circle still in it.
    """
    if not isinstance(path, str | os.PathLike):
        raise TypeError(f"a path must be a str or an os.PathLike, not {type(path).__name__}")
    text = os.fspath(path)
    if not isinstance(text, str):
        raise TypeError(f"an os.PathLike must give its path as a str, not {type(text).__name__}")
    # pathlib does not report these two as an `OSError`, which is what a caller of the
    # library looks out for when a file cannot be used.
    try:
        # The tilde is looked for in what `Path` makes of the text, as `Path.expanduser`
        # does, and not in the text itself. Unlike that method, an unknown user is no error.
        return Path(os.path.expanduser(str(Path(text)))).resolve()
    except RuntimeError as error:
        raise OSError(
            errno.ELOOP, "the symlinks on the path lead round in a circle", text
        ) from error
    except ValueError as error:
        raise OSError(
            errno.EINVAL, "the path has a character that no path can have", text
        ) from error


def default_key(path: str | os.PathLike[str]) -> str:
    """Return the key of a track that is added without one: the text of `path`, unchanged."""
    return str(path)

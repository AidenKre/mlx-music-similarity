"""The files of a method on this machine: which folder is theirs, and how they get there.

Also whether they are there, which is asked before the method is used.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

from mlx_music_similarity.assets._cache import method_folder
from mlx_music_similarity.assets._download import Fetcher, fetch_assets, missing_assets
from mlx_music_similarity.assets._fetcher import fetch_file
from mlx_music_similarity.errors import MissingWeightsError
from mlx_music_similarity.methods._base import Method, current_version_of, find_method

# What fetches the files. It has a name of its own here, read at every call, so that a test
# can put a stand-in under it and reach nothing outside itself.
_fetch: Fetcher = fetch_file


def download(method: Method | str) -> Path:
    """Fetch the files that a method needs onto this machine, unless they are here already.

    The files are those of the version of the method that this package has, whatever version
    `method` is at, and they are kept in a folder of the cache that belongs to that version.
    The settings of a method change neither the files nor the folder.

    A file that is in the folder with the contents pinned for it is left alone, however it
    got there. When every file is, or the method needs none, nothing is fetched, nothing is
    written anywhere and no folder is made, so the folder of a method that needs no files
    may not be on disk. Otherwise the licence notice of the method is written to standard
    error, and then each file that is missing or wrong is fetched and checked. A file takes
    its place in the folder only once it has passed the check.

    Args:
        method: A method, or the name of one.

    Returns:
        The folder that holds the files of the method.

    Raises:
        TypeError: If `method` is neither a method nor a string.
        ValueError: If `method` is a string that is not the name of a method.
        MissingWeightsError: If a file that was fetched does not have the contents pinned
            for it. Nothing of it is kept.
        OSError: If a file cannot be fetched, for one because the network cannot be reached,
            or if the folder cannot be made or written to.
    """
    current = current_version_of(find_method(method))
    fetch_files(current)
    return files_folder(current)


def files_folder(method: Method) -> Path:
    """Return the folder of the cache that holds the files of `method`, without creating it.

    It is the folder of the method at the version it is at here, so a caller who wants the
    files that this package works with hands over the method at the version the package has.
    """
    return method_folder(method.name, method.version)


def missing_files(method: Method) -> list[Path]:
    """Return where each file of `method` belongs that is not there holding what it should.

    A file counts as in place on the same terms as for `download`: it is in the folder of
    the method, under its name, with the contents pinned for it, however it got there. Each
    file is read once, to its end. Nothing is fetched and nothing is written, and for a
    method that needs no file nothing is looked at.

    Args:
        method: The method, at the version whose files are meant.

    Returns:
        The path of each file that is not there, cannot be read, or holds other contents
        than the ones pinned for it, in the order the method declares its files in. It is
        empty when every file is in place.
    """
    return _missing_in(method, files_folder(method))


def _missing_in(method: Method, folder: Path) -> list[Path]:
    """Return where each file of `method` belongs in `folder` that is not there as it should be.

    This is `missing_files` for a folder that the caller has found already.
    """
    return [folder / asset.name for asset in missing_assets(method.assets, folder)]


def fetch_files(method: Method, *, agree: Callable[[], None] | None = None) -> bool:
    """Fetch each file of `method` that is not in place into the folder of the method.

    This is what `download` does once it knows which method is meant. A caller that has the
    user to ask gives `agree`, which is called after the licence notice of the method was
    written to standard error and before anything is fetched.

    Args:
        method: The method, at the version whose files are meant.
        agree: What the user is asked, once. It is called only when a file needs fetching,
            and whatever it raises comes through as it is, with nothing fetched.

    Returns:
        Whether any file was fetched: False when every file was in place already, in which
        case nothing was written either, and `agree` was not called.

    Raises:
        MissingWeightsError: If a file that was fetched does not have the contents pinned
            for it. Nothing of it is kept.
        OSError: If a file cannot be fetched, or if the folder cannot be made or written to.
    """
    return fetch_assets(
        method.assets, files_folder(method), method.licence_notice, _fetch, agree=agree
    )


def check_files(method: Method) -> Path:
    """Make sure that every file `method` needs is on this machine, holding what it should.

    The files are looked for in the folder of the cache that belongs to the method at the
    version it is at here, so a caller hands over the method as it is about to be used. A
    file passes on the same terms as for `download`: it is in that folder, under its name,
    with the contents pinned for it, however it got there. Each file is read once, to its
    end. Nothing is fetched and nothing is written, and a method that needs no file passes
    with nothing looked at.

    The folder is found once, at the call. Where it is can change afterwards, with the
    working folder or the environment, so a caller that goes on to use the files uses the
    folder returned, which is the one that was checked.

    Args:
        method: The method that is about to be used.

    Returns:
        The folder the files were looked for in.

    Raises:
        MissingWeightsError: If a file is not there, cannot be read, or holds other contents
            than the ones pinned for it. The message gives the path of each such file, and
            how the files are fetched.
    """
    folder = files_folder(method)
    wanting = _missing_in(method, folder)
    if wanting:
        raise not_in_place(method.name, wanting)
    return folder


def not_in_place(name: str, paths: Sequence[Path]) -> MissingWeightsError:
    """Return the error for files of a method that are not in place, which says how to fetch them.

    Args:
        name: The name of the method.
        paths: Where each file belongs that is not there, cannot be read, or holds other
            contents than the ones pinned for it.
    """
    # One answer covers a file that is not there and one that is damaged, so the message
    # does not say which of the two it is.
    listed = "".join(f"\n    {path}" for path in paths)
    return MissingWeightsError(
        f"the method {name!r} cannot be used until its files are in place. "
        f"Missing, or not holding the contents expected:{listed}\n"
        f"The command `mlx-music-similarity download {name}` fetches what is "
        f'listed, and so does `mlx_music_similarity.download("{name}")` in Python'
    )

"""The files that methods depend on: describing one, checking a copy, fetching what is missing."""

import hashlib
import os
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from secrets import token_hex
from urllib.parse import urlsplit

from mlx_music_similarity._files import check_file
from mlx_music_similarity.errors import MissingWeightsError

# A SHA-256 hash as text: 64 hexadecimal digits, with the letters in either case.
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")


@dataclass(frozen=True, kw_only=True, slots=True)
class Asset:
    """One file that a method depends on: what it is called, where it comes from, what it holds.

    An asset that could be made is one that can be used: making it checks all three values,
    so a slip in one of them shows where the asset is written down and not when the file is
    fetched.

    Attributes:
        name: The name of the file in the folder of its method. It is the name of a file
            and nothing more, so the file cannot end up in any other folder.
        url: The `https` address the file is fetched from.
        sha256: The SHA-256 hash of the bytes of the file, as 64 hexadecimal digits. The
            letters may be in either case, and are kept as they were given.

    Raises:
        ValueError: If `name` is empty, is `.` or `..`, or has a path separator in it, if
            `url` is not an `https` address with a host, or if `sha256` is not 64
            hexadecimal digits.
    """

    name: str
    url: str
    sha256: str

    def __post_init__(self) -> None:
        """Turn away a value that could not describe a file to fetch and check."""
        if self.name in {"", ".", ".."} or "/" in self.name or "\\" in self.name:
            raise ValueError(
                f"the file name of an asset must name one file with no folder, not {self.name!r}"
            )
        address = urlsplit(self.url)
        if address.scheme != "https" or not address.netloc:
            raise ValueError(
                f"the address of {self.name} must be an https address, not {self.url!r}"
            )
        if not _SHA256.fullmatch(self.sha256):
            raise ValueError(
                f"the hash of {self.name} must be 64 hexadecimal digits, not {self.sha256!r}"
            )


def has_hash(path: Path, sha256: str) -> bool:
    """Say whether there is a file at `path` whose bytes have the SHA-256 hash `sha256`.

    The answer is False, and nothing is raised, whenever the file cannot be read to the end:
    when there is nothing at `path`, when a folder is there, when the current user may not
    read the file, or when reading it fails part of the way. The file is read a piece at a
    time, so a large one is never held in memory whole.

    Args:
        path: Where the file is expected.
        sha256: The expected hash, as hexadecimal digits with the letters in either case.
    """
    try:
        check_file(path)
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256")
    except OSError:
        return False
    return digest.hexdigest() == sha256.lower()


# What fetches a file: it is called with an address and the path of a file to write, and
# writes the bytes found at the address into that file.
type Fetcher = Callable[[str, Path], None]


def missing_assets(assets: Sequence[Asset], folder: Path) -> list[Asset]:
    """Return the assets whose file is not in `folder` holding the bytes pinned for it.

    They come in the order they were given in. Each file is read once, to its end, and
    nothing is written.

    Args:
        assets: The files that belong in the folder.
        folder: The folder they belong in. It need not be there.
    """
    return [asset for asset in assets if not has_hash(folder / asset.name, asset.sha256)]


def fetch_assets(
    assets: Sequence[Asset],
    folder: Path,
    notice: str,
    fetch: Fetcher,
    *,
    agree: Callable[[], None] | None = None,
) -> bool:
    """Make sure that the file of every asset is in `folder`, holding the bytes pinned for it.

    A file that is there and intact is left alone. If every file is, nothing is fetched,
    nothing is written anywhere and the folder is not made. Otherwise the notice is written
    to standard error, `agree` is called if there is one, the folder is made if need be, and
    each file that is missing or not intact is fetched, in the order of the assets.

    A file is fetched under another name in the same folder and checked there. It is given
    the name of its asset, in one step, only once it has passed, and what was fetched is
    removed however the fetch ends. So a file under the name of an asset is never one that
    is half there, and a file that was there under that name, intact or not, stays as it was
    until an intact one takes its place.

    Args:
        assets: The files to have in the folder.
        folder: The folder they belong in. It need not be there yet.
        notice: What to tell the user before anything is fetched, on a line of its own.
            Nothing is written for an empty one.
        fetch: What fetches a file from its address.
        agree: What the user is asked, once, after the notice and before anything is fetched
            or written. It is called only when a file is to be fetched. Whatever it raises
            comes through as it is, with nothing fetched and the folder not made.

    Returns:
        Whether any file was fetched: False when every file was there and intact already.

    Raises:
        MissingWeightsError: If what was fetched for an asset does not have the hash pinned
            for it. Nothing of it is kept.
        OSError: If the folder cannot be made or written to.
        Exception: Whatever `fetch` raises, which comes through as it is.
    """
    wanted = missing_assets(assets, folder)
    if not wanted:
        return False
    if notice:
        print(notice, file=sys.stderr)
    if agree is not None:
        agree()
    folder.mkdir(parents=True, exist_ok=True)
    for asset in wanted:
        _fetch_into_place(asset, folder, fetch)
    return True


def _fetch_into_place(asset: Asset, folder: Path, fetch: Fetcher) -> None:
    """Fetch the file of one asset into `folder`, where nothing of it stays unless it is intact."""
    # Longer than the name of the asset, so never that name, and in the same folder, because
    # a file can only be moved onto another name in one step within a file system.
    temporary = folder / f".{asset.name}.{token_hex(8)}.part"
    try:
        fetch(asset.url, temporary)
        if not has_hash(temporary, asset.sha256):
            raise MissingWeightsError(
                f"the contents of {asset.name}, fetched from {asset.url}, are not the ones "
                f"expected: their SHA-256 hash is not {asset.sha256}. The file was not kept "
                f"in {folder}"
            )
        os.replace(temporary, folder / asset.name)
    finally:
        temporary.unlink(missing_ok=True)

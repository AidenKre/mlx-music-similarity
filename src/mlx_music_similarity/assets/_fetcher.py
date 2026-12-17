"""Fetching one file from its address over the network."""

from http.client import HTTPException
from pathlib import Path
from shutil import copyfileobj
from ssl import SSLCertVerificationError
from urllib.error import URLError
from urllib.request import urlopen

# How long one wait for the server may take, in seconds: the wait for the connection to be
# made, and each wait for more of the answer after that. It is not a limit on a whole fetch,
# so a large file that keeps coming over a slow connection is not cut off.
_TIMEOUT = 30.0

# What a fetch that failed because the certificate of the server could not be checked adds
# to its message. The usual cause is a Python that has no certificates to check against.
_CERTIFICATES_HINT = (
    "Python could not check the server's certificate. Python installed from python.org on "
    "macOS has no certificates until you run 'Install Certificates.command' once, from its "
    "folder in Applications."
)


def fetch_file(url: str, path: Path) -> None:
    """Write the bytes found at the address `url` into the file at `path`.

    The bytes are copied a piece at a time, so a large file is never held in memory whole.
    The file is made, or emptied if it was there, only once the server has answered with
    success. Nothing here checks what came or tidies up after a failure: when a fetch fails
    part of the way, the file holds what had come by then, and removing it is left to the
    caller.

    Args:
        url: The address to fetch from.
        path: The file to write, in a folder that is there.

    Raises:
        OSError: If the file cannot be fetched or cannot be written. That is so when the
            server cannot be reached, keeps the call waiting for longer than the time limit,
            or answers with an error status such as 404 or with something that cannot be
            read as an answer, and when `url` is not an address that can be fetched from.
            When the certificate of the server cannot be checked, the message says so and
            how Python installed from python.org on macOS gets the certificates it needs.
    """
    try:
        with urlopen(url, timeout=_TIMEOUT) as answer, path.open("wb") as file:
            copyfileobj(answer, file)
    except URLError as error:
        # The certificate is checked while the connection is made, and what opens the
        # address raises any error of that step as the reason of a URLError.
        if isinstance(error.reason, SSLCertVerificationError):
            raise OSError(
                f"the file at {url} could not be fetched: {error}. {_CERTIFICATES_HINT}"
            ) from error
        raise
    except (HTTPException, ValueError) as error:
        # The standard library has errors of its own for an answer that breaks the rules of
        # HTTP or is cut off, and for an address it cannot use. Hardly any is an OSError.
        raise OSError(f"the file at {url} could not be fetched: {error!r}") from error

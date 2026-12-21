"""The weights of the Discogs-EffNet network: the file they come in, and loading it.

The weights are not part of this package. They are one file, published by itself under a
licence of its own, which the user fetches once into the cache. What is here describes that
file to the code that fetches and checks it, says what a user is told before it is fetched,
and reads a copy of the file into a network.
"""

from functools import lru_cache
from pathlib import Path

import mlx.core as mx

from mlx_music_similarity._files import check_file
from mlx_music_similarity._mlx import flattened_parameters, load_safetensors
from mlx_music_similarity.assets._download import Asset
from mlx_music_similarity.errors import MissingWeightsError
from mlx_music_similarity.nn._efficientnet import EfficientNetB0

# The name of the file, in the folder of the method and where it is published.
FILE_NAME = "discogs-effnet-bs64-1.safetensors"

# A PLACEHOLDER, and not the hash of any file. The weights are not published yet, so there
# is no hash to pin. It is to be replaced by the SHA-256 hash of the published file when
# there is one. Until then no file can pass the check that is made before an analysis, since
# no file has this hash, and so the method cannot analyse anything outside the tests.
_PLACEHOLDER_SHA256 = "0" * 64

# The file as the code that fetches and checks files is told of it. A method reads this when
# it is made, so whatever is here at that moment is what the method declares.
WEIGHTS = Asset(
    name=FILE_NAME,
    url=f"https://github.com/AidenKre/mlx-discogs-effnet/releases/download/v1/{FILE_NAME}",
    sha256=_PLACEHOLDER_SHA256,
)

# What a user is told before the file is fetched.
LICENCE_NOTICE = (
    "The model is Discogs-EffNet, by the Music Technology Group,\n"
    "Universitat Pompeu Fabra. Its weights are under the licence CC BY-NC-SA 4.0.\n"
    "That means non-commercial use only, with credit, and the same licence on\n"
    "anything derived from them.\n"
    "The full text is at https://creativecommons.org/licenses/by-nc-sa/4.0/"
)

# How many of the things that are wrong with a file an error spells out. A file made for
# another network has something wrong with every array, and the first few tell as much.
_SPELLED_OUT = 3


def declared_assets() -> tuple[Asset, ...]:
    """Return the files the method needs, as they are described here at the time of the call."""
    return (WEIGHTS,)


def load_network(path: Path) -> EfficientNetB0:
    """Return a network with the weights in the file at `path`, read anew at every call.

    The file has to hold the parameters of the network and nothing else: for each parameter
    an array under its full name, of its shape, and no other array. Its hash is not looked
    at, which is for whoever checks the files of the method.

    MLX reads an array from a file only when its values are needed, and an array it has not
    read yet can only be used on the thread that made it. So every parameter is read here,
    before the network is returned, and the network can be used on any thread.

    Args:
        path: Where the file is. It is read as a safetensors file whatever its name.

    Raises:
        FileNotFoundError: If there is nothing at `path`.
        IsADirectoryError: If `path` is a directory.
        PermissionError: If the current user may not read the file.
        MissingWeightsError: If the file cannot be read as a safetensors file, or does not
            hold exactly the parameters of the network. The message says what is wrong.
    """
    check_file(path)
    try:
        arrays, _ = load_safetensors(path)
    except RuntimeError as error:
        raise _unusable(path, f"it cannot be read as a safetensors file ({error})") from error
    network = EfficientNetB0()
    shapes = {name: array.shape for name, array in flattened_parameters(network)}
    wrong = [
        *(f"it has no array called {name!r}" for name in shapes if name not in arrays),
        *(
            f"its array {name!r} has the shape {arrays[name].shape}, not {shape}"
            for name, shape in shapes.items()
            if name in arrays and arrays[name].shape != shape
        ),
        # MLX gives the arrays of a file in no order that can be relied on.
        *(
            f"it has an array called {name!r}, which the network does not have"
            for name in sorted(arrays.keys() - shapes.keys())
        ),
    ]
    if wrong:
        rest = len(wrong) - _SPELLED_OUT
        raise _unusable(
            path, "; ".join(wrong[:_SPELLED_OUT]) + (f"; and {rest} more" if rest > 0 else "")
        )
    network.load_weights(list(arrays.items()))
    mx.eval(network.parameters())
    return network


@lru_cache(maxsize=1)
def kept_network(path: Path) -> EfficientNetB0:
    """Return the network with the weights in the file at `path`, read only if it is not kept.

    One network is kept, with the path it was read from, for as long as the process runs.
    Once it is kept, a call with that path returns it, however many calls there are and
    whatever has become of the file since. Calls with a path that is not kept yet, made at
    the same time on several threads, may each read the file and return the network they
    read. One of those networks is kept, and later calls with the path return that one.
    A call with another path reads that file and keeps its network in place of the one
    before, which is let go. A call that raises keeps nothing, so the next call with its path
    reads again.

    Args:
        path: Where the file is.

    Raises:
        OSError: As `load_network` raises it.
        MissingWeightsError: As `load_network` raises it.
    """
    return load_network(path)


def _unusable(path: Path, reason: str) -> MissingWeightsError:
    """Return the error for a file that is there and is not the weights of this network.

    The message does not say how the files of the method are fetched. Fetching leaves a file
    alone when it has the hash pinned for it, and such a file can still be one that does not
    fit, so that advice could lead nowhere.
    """
    return MissingWeightsError(
        f"{path} is not a file of weights that belongs to the Discogs-EffNet method as this "
        f"version of the package has it: {reason}"
    )

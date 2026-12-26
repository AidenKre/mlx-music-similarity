"""The Discogs-EffNet method: a track's vector from the embeddings of a pretrained network.

The network is an EfficientNet-B0 that was trained to tell the styles of music apart. It
reads a log-mel spectrogram two seconds or so at a time and gives 1280 numbers for each
such patch. A track's vector is those numbers combined over all the patches of the track.
"""

from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx

from mlx_music_similarity.assets._cache import method_folder
from mlx_music_similarity.assets._download import Asset
from mlx_music_similarity.audio._spec import AudioSpec
from mlx_music_similarity.errors import AnalysisError
from mlx_music_similarity.methods._assets import not_in_place
from mlx_music_similarity.methods._base import Method, register_method
from mlx_music_similarity.methods.discogs_effnet._weights import (
    FILE_NAME,
    LICENCE_NOTICE,
    declared_assets,
    kept_network,
)
from mlx_music_similarity.nn._efficientnet import EfficientNetB0
from mlx_music_similarity.nn._melspec import log_mel_spectrogram, mel_filterbank
from mlx_music_similarity.nn._patches import cut_into_patches
from mlx_music_similarity.nn._pooling import RULES, combine_rows

_NAME = "discogs-effnet"
_VERSION = 1

# The spectrogram the network was trained on. The audio is mono at this many samples a
# second, and a frame of `_FRAME` samples starts every `_HOP` samples.
_SAMPLE_RATE = 16_000
_FRAME = 512
_HOP = 256
# Each frame is gathered into this many mel bands, which reach from the lowest of these
# frequencies to the highest, in hertz.
_BANDS = 96
_LOWEST_HZ = 0.0
_HIGHEST_HZ = 8_000.0
# The network takes this many frames at a time, and a new patch starts every `_PATCH_STEP`
# frames, so that each patch shares about half its frames with the one before.
_PATCH_FRAMES = 128
_PATCH_STEP = 62

# A track is silent when none of its samples is as large as this, whatever its sign. Full
# scale is 1, so this is 80 decibels below it.
_SILENCE_PEAK = 0.0001

# How many patches the network is given at once. Sizes from 16 to 1024 were measured with
# the real network: it is fastest at 64 and within a few percent of that up to about 256,
# slower below 64 and at 1024, and the memory it holds grows with the size. So this is the
# smallest size that runs at full speed.
_BATCH_SIZE = 64

# Made once, here, and not for every track. It holds its values from the start, so the
# threads that prepare tracks can all use it.
_FILTERBANK = mel_filterbank(
    bands=_BANDS,
    bins=_FRAME // 2 + 1,
    sample_rate=_SAMPLE_RATE,
    lowest=_LOWEST_HZ,
    highest=_HIGHEST_HZ,
)


@dataclass(frozen=True, kw_only=True)
class DiscogsEffnet(Method):
    """The method that gives a track the combined Discogs-EffNet embeddings of its patches.

    The track is taken whole, in mono at 16 kHz, and its log-mel spectrogram is cut into
    overlapping patches of about two seconds. The network gives an embedding of 1280 values
    for each patch, and `pooling` says how the embeddings of a track become its one vector
    of 1280 values.

    A track fails with `AnalysisError` when it is too short to fill one patch, which takes a
    little over two seconds, and when it is silent: when none of its samples is as large as
    0.0001 of full scale, which is 80 decibels below it.

    The loudness of a track is left as it is, so the same recording at another volume gets
    another vector.

    The network needs its weights, which are one file that is not part of this package:
    `download` fetches it into the cache folder. The weights are under a licence of their
    own, CC BY-NC-SA 4.0, which allows non-commercial use only. They are read from the file
    the first time a batch is computed, and kept for as long as the process runs.

    Making a method only stores its setting: it loads nothing and works nothing out. A
    method cannot be changed once it is made. Two are equal when their versions and their
    settings are equal, and equal ones have the same hash.

    Attributes:
        name: Always "discogs-effnet".
        version: The version of the method. This package makes it at the version it
            implements. It is not given when the method is made.
        pooling: The rule that combines the embeddings of a track, value by value: "mean",
            "max" or "median".

    Raises:
        TypeError: If `pooling` is not a string.
        ValueError: If `pooling` is a string that is not the name of a rule.
    """

    name: str = field(default=_NAME, init=False)
    version: int = field(default=_VERSION, init=False)
    audio: AudioSpec = field(
        default=AudioSpec(sample_rate=_SAMPLE_RATE, channels=1), init=False, compare=False
    )
    batch_size: int = field(default=_BATCH_SIZE, init=False, compare=False)
    # The description of the file is read when a method is made, and not when this class
    # is, so that a method always declares the file as it is described at that moment.
    assets: tuple[Asset, ...] = field(default_factory=declared_assets, init=False, compare=False)
    licence_notice: str = field(default=LICENCE_NOTICE, init=False, compare=False)
    pooling: str = "mean"

    def __post_init__(self) -> None:
        """Turn away a pooling that is not the name of a rule."""
        if not isinstance(self.pooling, str):
            raise TypeError(f"pooling must be a string, not {type(self.pooling).__name__}")
        if self.pooling not in RULES:
            raise ValueError(
                f"pooling must be one of {', '.join(map(repr, RULES))}, not {self.pooling!r}"
            )

    def prepare(self, samples: mx.array) -> mx.array:
        """Turn the samples of one track into the patches of its log-mel spectrogram.

        Whether a track is silent can only be told from its samples. So MLX is asked, once,
        for the patches and for that answer together, on the thread this is called on, and
        the patches hold their values when they are returned. A track that is too short is
        told by its length, and nothing is worked out for it.

        Args:
            samples: The samples of one whole track, in mono at 16 kHz, as a
                one-dimensional float32 array.

        Returns:
            A float32 array of shape (patches, 128, 96): for each patch 128 frames of 96
            bands. There is at least one patch.

        Raises:
            AnalysisError: If the track is too short to fill one patch, or if it is silent.
        """
        patches = cut_into_patches(
            log_mel_spectrogram(samples, filterbank=_FILTERBANK, frame=_FRAME, hop=_HOP),
            size=_PATCH_FRAMES,
            step=_PATCH_STEP,
        )
        if patches.shape[0] == 0:
            raise AnalysisError(
                f"the track is too short to analyse: its {samples.shape[0]} samples do not "
                f"fill one patch of {_PATCH_FRAMES} frames"
            )
        # The threshold is held as a float32 like the samples, so that a sample of exactly
        # that float32 value counts as reaching it.
        audible = mx.abs(samples).max() >= mx.array(_SILENCE_PEAK, dtype=mx.float32)
        mx.eval(patches, audible)
        if audible.item():
            return patches
        # An error carries the variables of the steps it passed through for as long as it
        # is kept, and the error of a track is kept until the run is over. So what was
        # worked out is let go of first.
        del patches, audible
        raise AnalysisError(
            f"the track is silent: none of its samples is as large as {_SILENCE_PEAK}"
        )

    def compute(self, items: mx.array, files: Path | None = None) -> mx.array:
        """Set up the embedding of each patch of a batch.

        The result is not evaluated here: it is worked out when the caller asks for it. The
        first call in a process reads the weights of the network from their file, on the
        thread it is made on, and the calls after it use the network that this one loaded,
        for as long as they look in the same folder.

        Args:
            items: Patches made by `prepare`, as an array of shape (batch, 128, 96).
            files: The folder that holds the file of weights, as the caller checked it. When
                it is None, it is the folder of the method in the cache, as it is found at
                the call.

        Returns:
            An array of shape (batch, 1280): the embedding of each patch, in the order of
            the patches.

        Raises:
            MissingWeightsError: If the file of weights is not in the folder of the method,
                in which case the message says how it is fetched, or if the file there is
                not one this version of the method can use.
        """
        return _network(files)(items)

    def combine(self, results: mx.array) -> mx.array:
        """Set up the vector of a track from the embeddings of its patches, as `pooling` says.

        Nothing is evaluated here: the result is worked out when the caller asks for it.

        Args:
            results: The embedding of every patch of the track, as an array of shape
                (patches, 1280) with at least one patch.

        Returns:
            An array of shape (1280,).
        """
        return combine_rows(results, rule=self.pooling)


def _network(files: Path | None = None) -> EfficientNetB0:
    """Return the network with its weights, which is where `compute` gets it.

    The weights are those in the file of the method in the folder `files`. Left out, that is
    the folder of the cache that belongs to the version of the method this package has, as
    it is found at the call. The file is read at the first call, and the network is kept: a
    later call returns the same one for as long as the folder is the same. The hash of the
    file is not looked at here.

    Raises:
        MissingWeightsError: If the file is not there or may not be read, in which case the
            message says how it is fetched, or if it does not hold the weights of this
            network.
    """
    path = (method_folder(_NAME, _VERSION) if files is None else files) / FILE_NAME
    try:
        return kept_network(path)
    except OSError as error:
        raise not_in_place(_NAME, [path]) from error


register_method(_NAME, DiscogsEffnet)

"""Compare the MLX port of Discogs-EffNet with the programs it was ported from.

This is run by hand, in an environment that has the `verify` dependency group as well as
the package:

    uv run --group verify python tools/discogs_effnet/verify_port.py \
        --weights WEIGHTS.safetensors --onnx MODEL.onnx --original MODEL.pb AUDIO [AUDIO ...]

It prints a report and saves a copy of it as a text file, in the folder given with
`--output` or else in a new temporary folder. The report says what it was made with and
which audio files it used, and then what each check found. The audio is only read: none of
it goes into the report.

Audio files whose names are the same up to a double underscore, such as `jazz__mono.flac`
and `jazz__stereo.mp3`, are taken to be forms of one recording. Where a check looks for
the nearest other recording of a file, it passes over the other forms of the same one.
"""

import argparse
import hashlib
import os
import platform
import subprocess
import sys
import tempfile
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import essentia.standard as es
import mlx.core as mx
import numpy as np
import onnx
import onnxruntime as ort
from _report import (
    Check,
    ErrorGroup,
    FormComparison,
    Header,
    InputFile,
    ModelFile,
    PartComparison,
    RelativeError,
    SampleComparison,
    SpectrogramComparison,
    VectorComparison,
    closest_array,
    compare_bands,
    compare_rankings,
    compare_samples,
    cosine_distances,
    format_bands,
    format_forms,
    format_groups,
    format_number,
    format_parts,
    format_report,
    format_samples,
    format_spectrograms,
    format_vectors,
    group_errors,
    match_arrays,
    nearest_first,
    pairwise_cosine_distances,
    relative_error,
    shared_frames,
    source_of,
    statistics,
    worst_place,
)
from onnx import numpy_helper

from mlx_music_similarity._files import check_file
from mlx_music_similarity._mlx import flattened_parameters, load_safetensors, to_float, to_list
from mlx_music_similarity.assets._cache import _OVERRIDE, method_folder
from mlx_music_similarity.audio._ffmpeg import FfmpegRunner, decode, ffmpeg_command, find_ffmpeg
from mlx_music_similarity.audio._spec import AudioSpec
from mlx_music_similarity.errors import AnalysisError, MissingDependencyError
from mlx_music_similarity.methods import DiscogsEffnet
from mlx_music_similarity.methods.discogs_effnet._method import (
    _FILTERBANK,
    _FRAME,
    _HOP,
    _PATCH_FRAMES,
    _PATCH_STEP,
)
from mlx_music_similarity.methods.discogs_effnet._weights import FILE_NAME, load_network
from mlx_music_similarity.nn._efficientnet import EfficientNetB0
from mlx_music_similarity.nn._melspec import log_mel_spectrogram
from mlx_music_similarity.nn._patches import cut_into_patches
from mlx_music_similarity.pipeline._runner import Decoder, analyze_tracks

# The name of the saved copy of the report, in the output folder.
_REPORT_NAME = "verification-report.txt"

# The libraries whose versions the report gives: the name to print for each, and the name
# it is installed under.
_LIBRARIES = {
    "Essentia": "essentia-tensorflow",
    "ONNX Runtime": "onnxruntime",
    "ONNX": "onnx",
    "NumPy": "numpy",
    "MLX": "mlx",
    "mlx-music-similarity": "mlx-music-similarity",
}

# The shapes of the weight and the bias of the linear layer that makes the probabilities of
# the 400 styles from an embedding. The port stops at the embedding, so the conversion
# leaves these two arrays out.
_STYLE_LAYER_SHAPES = ((400, 1280), (400,))

# What the check of the conversion says first: what it takes for two arrays to be equal.
_EQUALITY = (
    "Arrays are paired by what they hold, whatever their names. Two arrays are equal when\n"
    "they have the same shape and element type and the same bits in every value: the\n"
    "conversion moves values and changes none, so nothing is rounded and no tolerance is\n"
    "allowed. A convolution weight of the ONNX file is put in the order (out, height,\n"
    "width, in) before it is compared, and its shape is given in that order below. Every\n"
    "other array is compared as it is.\n"
)

# The names under which the ONNX file takes its patches and gives its embeddings. These two
# are what the file declares to whoever runs it. Every other value of its graph is found by
# the layers around it.
_ONNX_INPUT = "melspectrogram"
_ONNX_EMBEDDINGS = "embeddings"

# What ONNX Runtime runs the reference on: the processor, so that every value is worked out
# in plain float32 arithmetic.
_PROVIDER = "CPUExecutionProvider"

# The names of the two checks of the network, and what the key number of each measures.
_PARTS_CHECK = "network, part by part"
_PARTS_QUANTITY = "largest relative error of a part by itself, Euclidean"
_WHOLE_CHECK = "network, whole"
_WHOLE_QUANTITY = "relative error of the embeddings, Euclidean"

# The axes of the output of a part after the one of the batch, and that of an embedding.
_GRID_AXES = ("height", "width", "channel")
_EMBEDDING_AXES = ("value",)

# What the check of the parts says about its batch, before it lists the rows.
_BATCH = (
    "Both versions are given the same batch of patches. The package makes the patches of\n"
    "each audio file, by its own decoding and the preparation of the method, and the batch\n"
    "takes the first of them, the middle one and the last, or as many of the three as the\n"
    "file has. Patches are counted from 0.\n"
)

# What it says before the table: where the outputs come from, and what the columns hold.
_PARTS = (
    "A part is the stem, a block or the head of the network. The reference's output of each\n"
    "is a value inside the ONNX graph, which is found by the layers around it and not by its\n"
    "name: the stem ends with the activation of the convolution that takes the patches, a\n"
    "block with the convolution that follows its squeeze-and-excitation, or with the\n"
    "addition of its input when that comes next, and the head with what the last average\n"
    "over the grid takes. The ONNX file has these as (batch, channels, height, width). They\n"
    "are put in the order (batch, height, width, channels) of the port before anything is\n"
    "compared, and the shapes below are in that order.\n"
    "\n"
    "isolated: the part of the port is given what the reference gave the same part, which\n"
    "  is the reference's output of the part before, or the patches for the stem. Nothing\n"
    "  but the part can make its output differ.\n"
    "cumulative: the part is given what the parts of the port before it made of the patches.\n"
    "An error is relative and taken over a whole output at once. Euclidean: the size of the\n"
    "difference over the size of the reference. Maximum: the largest difference at one\n"
    "place over the largest value of the reference. The mean and the spread, which is the\n"
    "standard deviation, are those of the reference's output and of the output of the part\n"
    "of the port by itself.\n"
)

# The name of the check of the spectrogram, and what its key number measures.
_SPECTROGRAM_CHECK = "spectrogram"
_SPECTROGRAM_QUANTITY = "relative error over the frames both versions have, Euclidean"

# The frames Essentia is asked to cut for this model: how many samples each holds, and how
# many lie between the starts of two that follow each other. They are written out here and
# not taken from the method, whose own numbers make the port's side, so that a wrong number
# of the method cannot be on both sides at once.
_REFERENCE_FRAME = 512
_REFERENCE_HOP = 256

# What the check of the spectrogram says first: what each side is, and how they are compared.
_SPECTROGRAM = (
    "Each audio file is decoded once, by the package, into what the method asks for, and\n"
    "both versions are given those same samples. So no difference in decoding can show here.\n"
    "\n"
    "The port: the package's function for a log-mel spectrogram, given the filterbank, the\n"
    "frame size and the hop that the method itself holds. This is the spectrogram of a whole\n"
    "file, before the method cuts it into patches. The method does not hand it out. So for\n"
    "each file the method takes, this spectrogram is cut into patches of the method's size\n"
    "and step, and it is checked that they have the values of the patches the method makes.\n"
    "\n"
    "The reference: Essentia, called one frame at a time. Its frame cutter cuts the samples\n"
    "into frames, and is called until it gives a frame with no samples. Its algorithm for\n"
    "the input of MusiCNN-based models, which Essentia documents its predictor for\n"
    "Discogs-EffNet as using, turns each frame into its log-compressed mel bands. Both are\n"
    "listed below with every parameter as the algorithm itself gives it. Only the frame\n"
    "size and the hop are set here, and the others are left as Essentia has them.\n"
    "\n"
    "Frames are paired by their place, counted from 0: frame k of the port with frame k of\n"
    "the reference. Where one version has more frames than the other, its frames past the\n"
    "last of the other have nothing to be compared with and are left out: they are the\n"
    "frames from the number in the column 'compared' on. A difference is taken between the\n"
    "two values at one place, without its sign. An error is relative and taken over all the\n"
    "values compared at once. Euclidean: the size of the difference over the size of the\n"
    "reference. Maximum: the largest difference at one place over the largest value of the\n"
    "reference. The values are logarithms, so a difference of d between two of them means\n"
    "that 1 + 10000 times the energy of the band differs by a factor of 10 to the power d.\n"
)

# The names of the two checks of the decoding, and what the key number of each measures.
# The second is only in a report when some file has an offset.
_DECODING_CHECK = "decoding and resampling"
_DECODING_QUANTITY = "largest relative error of the samples of a file once aligned, Euclidean"
_OFFSET_CHECK = "decoding offset"
_OFFSET_QUANTITY = "offset furthest from zero, in samples"

# The sample rate Essentia's loader is asked for. It is written out here and not taken from
# the method, whose own description of the audio makes the port's side, so that a wrong
# number of the method cannot be on both sides at once.
_REFERENCE_SAMPLE_RATE = 16000

# The parameter of the loader that sets how well it resamples, and the value every file is
# compared against a second time: the fastest the loader has, and the least exact.
_QUALITY = "resampleQuality"
_FAST_QUALITY = 4

# How the offset between two versions of a file is looked for: the largest shift either
# way, and how many samples it is read from. At 16 kHz these are 64 ms and about 4 s. A
# frame of an MP3 file is 1152 samples at the rate of the file, which is some 400 at 16 kHz,
# and what an MP3 encoder puts before the audio is of that order: a decoder that kept it
# where the other dropped it would be within these shifts twice over.
_MAX_SHIFT = 1024
_STRETCH = 65536

# What stands for the audio file in the command of the port that the report shows.
_ANY_FILE = Path("AUDIO")

# How a parameter of an Essentia algorithm is shown when it is a string with nothing in it.
_EMPTY_STRING = '""'

# What the check of the decoding says first: what each side is, and how they are compared.
_DECODING = (
    "Each audio file is turned into mono samples twice, by the port and by the reference,\n"
    "and the two are compared sample by sample. The two decode and resample with different\n"
    "programs, so they are not expected to agree to rounding. This section measures how far\n"
    "apart they are and what the distance depends on, and judges nothing.\n"
    "\n"
    "The port: the package's own decoding, given the description of the audio that the\n"
    "method holds. It runs the ffmpeg program once for a file, which decodes the file, mixes\n"
    "its channels into one and resamples it. The command is given below.\n"
    "\n"
    "The reference: Essentia's MonoLoader, which Essentia documents as loading the audio of\n"
    "a file, mixing it down to mono, and resampling it when the file has another sample rate\n"
    "than the one asked for. It is given the file and the sample rate, and nothing else.\n"
    f"Essentia documents the {_QUALITY} of the loader as a whole number from 0, which\n"
    "resamples best, to 4, which is fast and approximates linearly. The reference is the\n"
    "loader with this left as the loader has it. Every file is compared a second time,\n"
    f"against the loader with it at {_FAST_QUALITY}: audio for this model may be loaded that way\n"
    "elsewhere, which was not looked into here, and the second comparison shows how much\n"
    "the setting matters. Both loaders are listed below with every parameter as the loader\n"
    "itself gives it, but for the name of the file.\n"
    "\n"
    "The offset. One version may have the audio a few samples later than the other, and\n"
    "every sample would then differ though nothing but the timing did. So the offset is\n"
    "found first. A stretch of the reference's samples about the middle of the file,\n"
    f"{_STRETCH} of them or fewer in a short file, is laid against the port's samples at every\n"
    f"shift of a whole number of samples up to {_MAX_SHIFT} either way, and the offset is the\n"
    "shift at which the two correlate best. It is above zero when the port has the audio\n"
    "later than the reference. Shifts whose correlation is within 0.0001 of the best count\n"
    "as fitting alike, and the one nearest zero is taken. A signal that repeats needs this:\n"
    "a steady tone fits a copy of itself at every whole number of its periods. An offset of\n"
    "a part of a sample is not found. It stays in the samples and shows as an error. The\n"
    "one exception is a steady tone, which a whole number of samples may fit better than\n"
    "zero does, when that number is close to some number of periods of the tone and the\n"
    "part of a sample together. That number is then given as the offset.\n"
    "\n"
    "The port's samples are then moved by the offset, and the two versions are compared\n"
    "over the samples both have, whose number is in the column 'compared'. Under 'samples',\n"
    "'difference' is how many more samples the port has than the reference. An error is\n"
    "relative and taken over all the samples compared at once. Euclidean: the size of the\n"
    "difference over the size of the reference. Maximum: the largest difference at one\n"
    "sample over the largest value of the reference. The largest difference is between the\n"
    "two values of one sample, without its sign, and 'at' is the time of that sample in the\n"
    "reference. A peak is the largest value of a version, without its sign, over all its\n"
    "samples, compared or not. Full scale is 1, so a version that stops at 1 where the\n"
    "other goes beyond has clipped. The last column is 1 less the correlation between the\n"
    "samples compared. Versions that differ by a factor and nothing else, as when one is\n"
    "louder, have 0 there, and their difference shows in the errors and the peaks.\n"
    "\n"
    "Under each table of the files, the files are put into groups by what each step should\n"
    "depend on: the codec for the decoding, the sample rate of the file for the resampling,\n"
    "and the number of channels for the mixing into one. Every file is in one group of each\n"
    "kind. The typical error of a group is the median of the Euclidean errors of its files,\n"
    "and the worst is the largest of them.\n"
)

# The names of the five checks of the vectors, and what the key number of each measures.
_VECTORS_CHECK = "vectors, end to end"
_VECTORS_QUANTITY = (
    "largest ratio of the port's distance from the reference to the distance of the nearest "
    "other recording"
)
_DISTANCE_CHECK = "vectors, distance from the reference"
_DISTANCE_QUANTITY = "largest 1 - cosine between the port's vector of a file and the reference's"
_RANKING_CHECK = "ranking among the files"
_RANKING_QUANTITY = "files with another file nearest under the port than under the reference"
_BATCHES_CHECK = "batch independence"
_BATCHES_QUANTITY = (
    "largest relative error of the embeddings of a file among those of other files, Euclidean"
)
_DETERMINISM_CHECK = "determinism"
_DETERMINISM_QUANTITY = "files whose vectors of two runs differ in any bit"

# The output of the original model that Essentia's predictor is asked for. The description
# published with the model gives this one for the embeddings of 1280 values, and the one
# before it for the probabilities of the 400 styles.
_ORIGINAL_EMBEDDINGS = "PartitionedCall:1"

# How many threads decode at once in a run of the package's pipeline.
_WORKERS = 4

# The rule the reference combines the embeddings of a file with, and every rule the method
# has, each as NumPy has it. They are written out here and not taken from the package, whose
# own rules make the port's side.
_REFERENCE_RULE = "mean"
_NUMPY_RULES: dict[str, Callable[..., np.ndarray]] = {
    "mean": np.mean,
    "max": np.max,
    "median": np.median,
}

# What may set two forms of one recording apart, and how each is read off a file.
_FORM_KINDS: dict[str, Callable[[InputFile], object]] = {
    "codec": lambda file: file.codec,
    "sample rate": lambda file: file.sample_rate,
    "channels": lambda file: file.channels,
}

# What the first check of the vectors says first: what each side is, and what is measured.
_VECTORS = (
    "Each audio file is turned into its vector twice, by the port and by the reference, each\n"
    "by its own means all the way from the file: its own decoding, spectrogram and network,\n"
    "and its own rule for combining the embeddings of the patches. So whatever the checks\n"
    "before this one found between the two versions of one step is in these vectors all at\n"
    "once. This section measures how far apart the vectors are, and judges nothing.\n"
    "\n"
    "The port. The `analyze` of the package's library could not be used: until the weights\n"
    "are published the package pins a placeholder for their hash, so its check of the\n"
    "weights file accepts no file. The vectors are made by what `analyze` hands its tracks\n"
    "to, the package's own run over many tracks, given the method as it is made when nothing\n"
    "is set. That run decodes the files with ffmpeg on threads of their own and has the\n"
    "method prepare the patches of each. It takes the patches through the network in\n"
    "batches that are filled without regard to where one file ends and the next begins, each\n"
    "batch once, and has the method combine the embeddings of each file. The method reads\n"
    "its weights from its folder of the cache. So for as long as these checks run, the\n"
    "environment variable that names the cache folder points at a new temporary folder,\n"
    "which holds nothing but a link to the weights file given to this script, under the\n"
    "name the method looks for. Nothing of the package is changed. The run is handed a\n"
    "decoder of this script, which calls the package's own decoding and keeps the samples\n"
    "it gives, for the checks that need the patches of the files. The second run, in the\n"
    "check of the determinism, is handed none and decodes as the package does by itself.\n"
    "\n"
    "The reference: Essentia's MonoLoader, called as in the check of the decoding, and then\n"
    "Essentia's TensorflowPredictEffnetDiscogs. Essentia documents it as making predictions\n"
    "with models of this kind from mono samples at 16 kHz, with TensorflowInputMusiCNN for\n"
    "the mel-spectrograms, and as giving the values of the output it is asked for. One\n"
    "predictor is made and used for every file. It is given the file of the original model\n"
    f"as its graphFilename and {_ORIGINAL_EMBEDDINGS!r} as its output, which is where the\n"
    "description published with the model has the embeddings. Nothing else is set, and the\n"
    "parameters it gives are listed below. It is called with the samples of a file and\n"
    "gives one row for each patch. The vector of the file is the mean of those rows, taken\n"
    "by NumPy. Every file is compared a second time, against the same made from the loader\n"
    f"with its {_QUALITY} at {_FAST_QUALITY}, as in the check of the decoding.\n"
    "\n"
    "Under 'patches' is how many patches each version made of the file: the rows the\n"
    "predictor gave, and the patches the method makes of the samples the run decoded.\n"
    "\n"
    "A distance between two vectors is 1 less the cosine of the angle between them, which\n"
    "is what the package ranks tracks by: it is 0 for vectors in one direction, whatever\n"
    "their lengths. Under '1 - cosine', 'end to end' is the distance between the port's\n"
    "vector of the file and the reference's. 'same samples' is the distance from the\n"
    "reference's vector of one more vector: what the preparation, the network and the rule\n"
    "of the port make of the samples the reference's loader gave, so that the decoding takes\n"
    "no part in it. The errors are those of the port's vector end to end, relative and taken\n"
    "over the whole vector. Euclidean: the size of the difference over the size of the\n"
    "reference. Maximum: the largest difference at one value over the largest value of the\n"
    "reference.\n"
    "\n"
    "What a distance amounts to depends on how far apart recordings are. So each file is set\n"
    "beside its nearest other recording: among the reference's vectors of the files that are\n"
    "not forms of the same recording, the one nearest to the reference's vector of the file.\n"
    "Files are forms of one recording when their names are the same up to the first double\n"
    "underscore. The ratio is the end-to-end distance over the distance to that nearest\n"
    "recording. Where it is far below 1, the port is too near the reference to change which\n"
    "recordings are nearest to the file.\n"
)

# What the second check of the vectors says first.
_DISTANCE = (
    "The vectors are those of the section before this, where the distances of every file\n"
    "are in the tables. Here they are summed up and set beside other distances, to show\n"
    "what the distance between the port and the reference comes from and what it is next to.\n"
    "A distance is 1 less a cosine throughout. Of some distances, the typical one is their\n"
    "median and the worst the largest.\n"
)

# What it says before the distances are split by where they come from.
_ORIGIN = (
    "Where the distance comes from. The distance from the same samples is what everything\n"
    "but the decoding leaves between the two: the spectrogram, the network and the rule.\n"
    "Where it is far below the end-to-end distance of a file, that distance is the work of\n"
    "the decoding and the resampling.\n"
)

# What it says before the table of the forms.
_FORMS = (
    "Forms of one recording. The reference itself gives one recording another vector for\n"
    "each form its audio comes in. Below is every pair of files that are forms of one\n"
    "recording: what sets the two files apart, going by the table of the inputs, the\n"
    "distance between the reference's two vectors, and beside it the distance of the port\n"
    "from the reference on each of the two files.\n"
)

# What it says before the rules.
_RULES = (
    "The rules for combining. The method has three, and each is tried in two ways on every\n"
    "file. First the rule alone: the rule of the port against the rule of that name of\n"
    "NumPy, both given the same embeddings, which are the port's own of the file. This is a\n"
    "relative error, taken over the whole vector. Then end to end: the rule of the port on\n"
    "the port's embeddings against NumPy's on the reference's. The port's embeddings are\n"
    "those of the patches of the file taken through the network with no patch of another\n"
    "file, as in the check of the batches below.\n"
)

# What the check of the ranking says first.
_RANKING = (
    "Each version puts the files in an order about every file: the other files from the\n"
    "nearest to the furthest, by the distance between its own vectors, the port by the\n"
    "port's and the reference by the reference's. A distance is 1 less the cosine. The\n"
    "other forms of the recording of a file are among the files about it. The orders of the\n"
    "two versions about a file are compared in three ways: whether the nearest file is the\n"
    "same, whether the first three are the same files in the same order, and by the rank\n"
    "correlation over all the other files. That is Kendall's, in the form called tau-a: of\n"
    "all the pairs of other files, the share that both versions have in the same order less\n"
    "the share they have in opposite orders. It is 1 when the two orders are the same.\n"
    "\n"
    "With a couple of dozen files this is a smoke test and not a measurement: it would show\n"
    "a port that orders tracks wrongly, and it says little about how often the nearest\n"
    "tracks would differ in a library of many.\n"
)

# What the check of the batches says first.
_BATCHES = (
    "The network should give a patch the same embedding whatever else is in its batch. The\n"
    "patches are real ones: those the method makes of the samples the package decoded of\n"
    "each file. They are taken through the network of the port twice, in batches of the\n"
    "size the method declares, each batch once.\n"
    "\n"
    "alone: the patches of one file, in their order, with no patch of another file. The\n"
    "  last batch of a file holds what is left of it.\n"
    "among others: the patches of all the files in one row, dealt out in turn: the first\n"
    "  patch of every file, then the second of every file that has one, and so on. So a\n"
    "  batch holds a few patches of each file, and a patch has those of other files on both\n"
    "  sides.\n"
    "An error is that of the embeddings of a file among others against the same alone,\n"
    "relative and taken over all the embeddings of the file at once. Euclidean: the size of\n"
    "the difference over the size of the embeddings alone. Maximum: the largest difference\n"
    "at one value over the largest value alone. The typical error is the median over the\n"
    "files, and the worst the largest.\n"
    "\n"
    "Two things differ between the two ways for a patch: which patches are in its batch, and\n"
    "for some patches how many. A batch that is not full holds another number of patches:\n"
    "the last batch of each file alone, and the last of all among others. So the patches are\n"
    "counted by whether their two batches held as many patches, and in each count by\n"
    "whether the two embeddings of the patch are the same bit for bit.\n"
)

# What the check of the determinism says first.
_DETERMINISM = (
    "The port's vectors of the checks before this come from one run of the package over the\n"
    "files. Here the same run is made a second time, with nothing kept from the first: every\n"
    "file is decoded again, prepared again and taken through the network again. The two\n"
    "vectors of a file are the same when every bit of one is the bit at its place in the\n"
    "other. The threads of a run finish their files in whatever order they do, so the\n"
    "batches of the two runs need not hold the same patches side by side.\n"
)


@dataclass(frozen=True)
class _Batch:
    """The patches both versions are given, and where each of them comes from.

    Attributes:
        patches: The patches, as an array of shape (rows, 128, 96). With no row at all it
            is an array without values.
        sources: For each row, the name of its file and the place of its patch among the
            patches of that file.
        taken: A line for each file that gave patches: its rows, and which patches they are.
        turned_away: A line for each file the method turned away: its name, and why.
    """

    patches: mx.array
    sources: Sequence[tuple[str, int]]
    taken: Sequence[str]
    turned_away: Sequence[str]


@dataclass(frozen=True)
class _Reference:
    """What ONNX Runtime made of a batch of patches with the ONNX file.

    Attributes:
        parts: The output of the stem, of each block and of the head, in that order, each
            in the layout of the port: (batch, height, width, channels).
        embeddings: The embeddings, as an array of shape (batch, 1280).
        providers: The names of the providers ONNX Runtime ran the file with.
    """

    parts: Sequence[mx.array]
    embeddings: mx.array
    providers: Sequence[str]


@dataclass(frozen=True)
class _Spectrograms:
    """The two spectrograms of one audio file, made from the same samples.

    Attributes:
        name: The name of the file, without its folder.
        port: The spectrogram of the port, as an array of shape (frames, bands).
        reference: The spectrogram of the reference, in the same layout. It may have
            another number of frames.
        cut_by_method: Whether the patches the method makes of the samples have the values
            of the port's spectrogram cut into patches, or `None` when the method turned
            the file away and so made no patches.
    """

    name: str
    port: mx.array
    reference: mx.array
    cut_by_method: bool | None


@dataclass(frozen=True)
class _Port:
    """What the port made of the audio files, each thing by the place of its file.

    Attributes:
        vectors: The vector the pipeline of the package made of each file it took, in the
            first of two runs.
        again: The same from the second run, in which nothing of the first was used.
        turned_away: A line for each file the first run made no vector of: its name, and why.
        patches: For each file with a vector, the patches the method makes of the samples
            the first run decoded.
        embeddings: What the network makes of those patches when they are taken through it
            with no patch of another file, as an array of shape (patches, 1280).
    """

    vectors: Mapping[int, mx.array]
    again: Mapping[int, mx.array]
    turned_away: Sequence[str]
    patches: Mapping[int, mx.array]
    embeddings: Mapping[int, mx.array]


@dataclass(frozen=True)
class _Loaded:
    """What came of the audio files loaded by Essentia in one way, by the place of each file.

    Attributes:
        embeddings: What Essentia's predictor gave for each file: an array with a row for
            each patch, which has no rows for a file too short for one patch.
        same_samples: For each file the method takes in this form, the vector the port makes
            of the samples the loader gave: its preparation, its network and its rule.
    """

    embeddings: Mapping[int, np.ndarray]
    same_samples: Mapping[int, mx.array]

    def vectors(self, rule: str) -> dict[int, mx.array]:
        """Give the reference's vector of each file with a patch, by the rule of that name."""
        return {
            place: mx.array(_NUMPY_RULES[rule](made, axis=0))
            for place, made in self.embeddings.items()
            if len(made)
        }


@dataclass(frozen=True)
class _AmongOthers:
    """What the network made of the patches of all the files taken through it side by side.

    Attributes:
        embeddings: The embeddings of each file, by its place, as an array of shape
            (patches, 1280) with the patches of the file in their own order.
        batch_sizes: For each file, by its place, how many patches the batch of each of its
            patches held, in the order of its patches.
    """

    embeddings: Mapping[int, mx.array]
    batch_sizes: Mapping[int, Sequence[int]]


class _KeepingDecoder:
    """A decoder for a run of the pipeline that decodes as the package does, and keeps the samples.

    It does what the decoder of the package does, with one runner of ffmpeg for all the
    threads of the run. What it adds is that the samples of each file stay here, under the
    path of the file, so that a check can look at what the run was given.
    """

    def __init__(self) -> None:
        """Make a decoder that has kept nothing and has not been told to stop."""
        self._run = FfmpegRunner()
        self.samples: dict[Path, mx.array] = {}

    def __call__(self, path: Path, spec: AudioSpec) -> mx.array:
        """Decode the file at `path` as the package does, and keep the samples it gives."""
        samples = decode(path, spec, run=self._run)
        self.samples[path] = samples
        return samples

    def stop(self) -> None:
        """End every ffmpeg process the decoder has running, and let no other start."""
        self._run.stop()


def main(arguments: Sequence[str] | None = None) -> int:
    """Make the report, print it and save it. The result is the exit code of the script."""
    options = _parser().parse_args(arguments)
    problems = _problems(options)
    if problems:
        for problem in problems:
            print(problem, file=sys.stderr)
        return 1

    method = DiscogsEffnet()
    header = Header(
        made_at=datetime.now().astimezone(),
        python=platform.python_version(),
        versions={name: version(installed) for name, installed in _LIBRARIES.items()},
        method_name=method.name,
        method_version=method.version,
        ffmpeg=_ffmpeg_version(),
        files=[
            ModelFile(
                role="MLX weights", name=options.weights.name, sha256=_sha256(options.weights)
            ),
            ModelFile(role="ONNX model", name=options.onnx.name, sha256=_sha256(options.onnx)),
            ModelFile(
                role="original model",
                name=options.original.name,
                sha256=_sha256(options.original),
            ),
        ],
    )
    inputs = [_describe(path) for path in options.audio]
    # The report shows the checks in this order.
    checks = [
        _check_conversion(options.onnx, options.weights),
        *_check_network(options.onnx, options.weights, options.audio, method),
        _check_spectrogram(options.audio, method),
        *_check_decoding(options.audio, inputs, method),
        *_check_vectors(options.original, options.weights, options.audio, inputs, method),
    ]

    report = format_report(header, inputs, checks)
    saved = _output_folder(options.output) / _REPORT_NAME
    saved.write_text(report, encoding="utf-8")
    sys.stdout.write(report)
    print(f"\nThe report was saved to {saved}")
    return 0


def _parser() -> argparse.ArgumentParser:
    """Describe the arguments of the script."""
    parser = argparse.ArgumentParser(
        description="Compare the MLX port of Discogs-EffNet with Essentia and ONNX Runtime."
    )
    parser.add_argument(
        "audio", nargs="+", type=Path, help="an audio file to compare the versions on"
    )
    parser.add_argument(
        "--weights", required=True, type=Path, help="the safetensors file of the MLX weights"
    )
    parser.add_argument("--onnx", required=True, type=Path, help="MTG's ONNX file of the model")
    parser.add_argument(
        "--original",
        required=True,
        type=Path,
        help="MTG's original file of the model, the TensorFlow graph that Essentia runs",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="the folder to save the report in (default: a new temporary folder)",
    )
    return parser


def _problems(options: argparse.Namespace) -> list[str]:
    """Say what is wrong with the files and the folder named in the arguments, if anything."""
    problems = []
    for path in [*options.audio, options.weights, options.onnx, options.original]:
        try:
            check_file(path)
        except OSError as error:
            problems.append(str(error))
    if options.output is not None and options.output.exists() and not options.output.is_dir():
        problems.append(f"{options.output} is not a folder, so the report cannot be saved in it")
    return problems


def _output_folder(given: Path | None) -> Path:
    """Give the folder to save into: the one asked for, made if need be, or a new one."""
    if given is None:
        return Path(tempfile.mkdtemp(prefix="verify-port-"))
    given.mkdir(parents=True, exist_ok=True)
    return given


def _sha256(path: Path) -> str:
    """Give the SHA-256 hash of the bytes of a file, as hexadecimal digits."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _ffmpeg_version() -> str | None:
    """Give the version of the ffmpeg the package would decode with, or `None` without one."""
    try:
        program = find_ffmpeg()
    except MissingDependencyError:
        return None
    said = subprocess.run([program, "-version"], capture_output=True, text=True, check=True)
    # The program starts with a line such as "ffmpeg version 8.0 Copyright ...".
    return said.stdout.removeprefix("ffmpeg version ").split()[0]


def _describe(path: Path) -> InputFile:
    """Read an audio file with Essentia's loader and give what the loader says about it."""
    samples, sample_rate, channels, _md5, _bit_rate, codec = es.AudioLoader(filename=str(path))()
    return InputFile(
        name=path.name,
        sha256=_sha256(path),
        codec=codec,
        sample_rate=round(sample_rate),
        channels=channels,
        # The loader gives one row of samples for each moment, whatever the channels.
        duration=len(samples) / sample_rate,
    )


def _check_conversion(onnx_file: Path, weights_file: Path) -> Check:
    """Check that the weights file holds the arrays of the ONNX file, and the network's.

    Every array of the ONNX file but those of the style layer has to be equal to one array
    of the weights file, and every array of the weights file to one of the ONNX file. The
    weights file also has to hold the parameters of the network of the package and nothing
    else: an array under the name of each, of its shape.
    """
    originals, left_out = _onnx_arrays(onnx_file)
    held, _metadata = load_safetensors(weights_file)
    parameters = dict(flattened_parameters(EfficientNetB0()))
    # MLX gives the arrays of a file in no order that can be relied on, and the pairing of
    # equal arrays goes by order: the parameters first, as the network has them, and then
    # whatever else the file holds, by name.
    copies = {
        name: held[name]
        for name in [
            *(name for name in parameters if name in held),
            *sorted(held.keys() - parameters.keys()),
        ]
    }
    matching = match_arrays(originals, copies)

    absent = [name for name in parameters if name not in held]
    misshapen = [
        name
        for name, parameter in parameters.items()
        if name in held and held[name].shape != parameter.shape
    ]
    foreign = [name for name in copies if name not in parameters]
    paired_copies = set(matching.pairs.values())
    filled = [name for name in parameters if name in paired_copies and name not in misshapen]
    # An array of the weights file and the parameter of its name are one thing here, so one
    # that is wrong in two ways is counted once.
    unaccounted = len(matching.unmatched_originals) + len(
        {*matching.unmatched_copies, *absent, *misshapen, *foreign}
    )

    unmatched_copies = {name: copies[name] for name in matching.unmatched_copies}
    detail = "".join(
        [
            _EQUALITY,
            "\n",
            f"ONNX file: {_sizes(originals | left_out)}\n",
            f"  left out on purpose: {_sizes(left_out)}\n",
            f"  to account for: {_sizes(originals)}\n",
            f"MLX weights file: {_sizes(copies)}\n",
            f"network of the package: {_sizes(parameters)}\n",
            "\n",
            f"pairs of an ONNX array and an equal array of the weights file: "
            f"{len(matching.pairs)}\n",
            f"parameters of the network filled by an array of their name and shape that is in "
            f"a pair: {len(filled)} of {len(parameters)}\n",
            f"arrays not accounted for: {unaccounted}\n",
            "  (the arrays in the listings below, but for the first listing and the last. An\n"
            "  array of the weights file and the parameter of its name are counted as one.)\n",
            "\n",
            _listing(
                "left out on purpose, the weight and the bias of the linear layer that gives "
                "the 400 styles",
                [_named(name, array) for name, array in left_out.items()],
            ),
            _listing(
                "ONNX arrays with no equal in the weights file",
                [
                    f"{_named(name, originals[name])}: "
                    f"{_closest(originals[name], unmatched_copies)}"
                    for name in matching.unmatched_originals
                ],
            ),
            _listing(
                "arrays of the weights file with no equal in the ONNX file",
                [_named(name, array) for name, array in unmatched_copies.items()],
            ),
            _listing(
                "parameters of the network with no array of their name in the weights file",
                [_named(name, parameters[name]) for name in absent],
            ),
            _listing(
                "parameters of the network whose array in the weights file has another shape",
                [
                    f"{_named(name, parameters[name])}: the file has {held[name].shape}"
                    for name in misshapen
                ],
            ),
            _listing(
                "arrays of the weights file that are not parameters of the network",
                [_named(name, copies[name]) for name in foreign],
            ),
            _listing(
                "ties, where equal arrays could be paired in more than one way and were "
                "paired in the order given here",
                [
                    f"ONNX {', '.join(tie.originals)}; weights file {', '.join(tie.copies)}"
                    for tie in matching.ties
                ],
            ),
        ]
    )
    return Check(
        name="weight conversion",
        quantity="arrays not accounted for",
        number=unaccounted,
        detail=detail,
    )


def _onnx_arrays(path: Path) -> tuple[dict[str, mx.array], dict[str, mx.array]]:
    """Read the arrays of an ONNX file: those to account for, and those left out on purpose.

    The arrays are the ones the graph of the file starts with, by their names and in the
    order of the file. What an array is comes from the layer of the graph that takes it,
    and not from its name. The weight of a convolution, which the file has as (out, in,
    height, width), is given as (out, height, width, in). The weight and the bias of a
    linear layer are left out when they have the shapes of the style layer.
    """
    graph = onnx.load(path).graph
    arrays = {tensor.name: mx.array(numpy_helper.to_array(tensor)) for tensor in graph.initializer}
    # A convolution takes its input, its weight and its bias, in that order, and so does a
    # linear layer.
    convolution_weights = {node.input[1] for node in graph.node if node.op_type == "Conv"}
    left_out = {
        name
        for node in graph.node
        if node.op_type == "Gemm"
        for name, shape in zip(node.input[1:], _STYLE_LAYER_SHAPES, strict=False)
        if name in arrays and arrays[name].shape == shape
    }
    return (
        {
            name: array.transpose(0, 2, 3, 1) if name in convolution_weights else array
            for name, array in arrays.items()
            if name not in left_out
        },
        {name: array for name, array in arrays.items() if name in left_out},
    )


def _check_network(
    onnx_file: Path, weights_file: Path, audio: Sequence[Path], method: DiscogsEffnet
) -> list[Check]:
    """Compare the network of the port with the ONNX file, part by part and as a whole.

    Both are given the same patches, a few from each audio file. The result is one check
    for the parts of the network and one for the embeddings the whole network gives.
    """
    batch = _gather_patches(audio, method)
    if not batch.sources:
        detail = _listing(
            "no file gave a patch to compare the versions on. Files the method turned away",
            batch.turned_away,
        )
        return [
            Check(name=_PARTS_CHECK, quantity=_PARTS_QUANTITY, number=None, detail=detail),
            Check(name=_WHOLE_CHECK, quantity=_WHOLE_QUANTITY, number=None, detail=detail),
        ]
    reference = _run_reference(onnx_file, batch.patches)
    network = load_network(weights_file)
    return [
        _check_parts(network, batch, reference),
        _check_embeddings(network(batch.patches), reference.embeddings, batch.sources),
    ]


def _check_parts(network: EfficientNetB0, batch: _Batch, reference: _Reference) -> Check:
    """Compare the output of each part of the network of the port with the reference's.

    A part is tried by itself, on what the reference gave the same part, and in the chain,
    on what the parts of the port before it made of the patches. The key number is the
    Euclidean error of the part that is worst by itself. When a part has no such error,
    because its output has not the shape of the reference's or because the error is
    undefined, there is no saying which part is the worst: the key number is then
    undefined, and what it measures names the first such part.
    """
    parts: dict[str, Callable[[mx.array], mx.array]] = {
        "stem": network.stem,
        **{f"block {place}": block for place, block in enumerate(network.blocks)},
        "head": network.head,
    }
    if len(reference.parts) != len(parts):
        raise ValueError(
            f"the outputs of {len(reference.parts)} parts were found in the ONNX graph, and "
            f"the network of the package has {len(parts)} parts"
        )

    comparisons = []
    furthest = []
    # What the reference gave the part, and what the parts of the port before it made. The
    # stem is given the patches both ways, with the axis for channels the network adds.
    given = chained = mx.expand_dims(batch.patches, -1)
    for (name, part), expected in zip(parts.items(), reference.parts, strict=True):
        alone = part(given)
        chained = part(chained)
        mx.eval(alone, chained)
        comparisons.append(
            PartComparison(
                name=name,
                shape=expected.shape,
                shapes_match=alone.shape == expected.shape,
                isolated=_error(alone, expected),
                cumulative=_error(chained, expected),
                reference=statistics(expected),
                port=statistics(alone),
            )
        )
        furthest.append(f"{name}: {_furthest(alone, expected, batch.sources, _GRID_AXES)}")
        given = expected

    errors = {
        part.name: None if part.isolated is None else part.isolated.euclidean
        for part in comparisons
    }
    defined = {name: error for name, error in errors.items() if error is not None}
    if len(defined) == len(errors):
        worst = max(defined, key=defined.__getitem__)
        number = defined[worst]
        quantity = f"{_PARTS_QUANTITY} ({worst})"
    else:
        number = None
        without = next(name for name in errors if name not in defined)
        quantity = f"{_PARTS_QUANTITY} ({without} has none)"
    detail = "".join(
        [
            _BATCH,
            f"The port is run by MLX on {mx.default_device()}, from the weights file.\n",
            f"The reference is the ONNX file, run by ONNX Runtime on "
            f"{', '.join(reference.providers)}.\n",
            "\n",
            _listing(
                f"rows of the batch (patches: {len(batch.sources)}, each of shape "
                f"{batch.patches.shape[1:]}; files they come from: {len(batch.taken)})",
                batch.taken,
            ),
            _listing("files the method turned away, which give no patch", batch.turned_away),
            "\n",
            _PARTS,
            "\n",
            format_parts(comparisons),
            "\n",
            _listing(
                "where the output of each part by itself is furthest from the reference's",
                furthest,
            ),
        ]
    )
    return Check(name=_PARTS_CHECK, quantity=quantity, number=number, detail=detail)


def _check_embeddings(
    embeddings: mx.array, expected: mx.array, sources: Sequence[tuple[str, int]]
) -> Check:
    """Compare the embeddings the whole network of the port gives with the reference's.

    The key number is their Euclidean error, which is undefined when the two have not the
    same shape. Nothing but the shapes is reported then.
    """
    lines = [
        "The batch is the one of the check before this. The port takes it through the whole\n"
        "network in one call, from the patches to the embeddings, and these are compared with\n"
        f"what the ONNX file gives under the name {_ONNX_EMBEDDINGS!r}.\n",
        "\n",
        f"shape of the reference's embeddings: {expected.shape}\n",
        f"shape of the port's embeddings: {embeddings.shape}\n",
    ]
    error = _error(embeddings, expected)
    if error is None:
        lines.append("The shapes differ, so the embeddings are not compared.\n")
    else:
        ours, theirs = statistics(embeddings), statistics(expected)
        # The package ranks tracks by the cosine of the angle between their vectors, so the
        # report gives that as well: for each patch, between its two embeddings.
        distances = to_list(cosine_distances(embeddings, expected), float)
        row = max(range(len(distances)), key=distances.__getitem__)
        mean = sum(distances) / len(distances)
        lines += [
            f"relative error, Euclidean: {format_number(error.euclidean)}\n",
            f"relative error, maximum: {format_number(error.maximum)}\n",
            f"reference: mean {format_number(theirs.mean)}, "
            f"spread {format_number(theirs.spread)}\n",
            f"port: mean {format_number(ours.mean)}, spread {format_number(ours.spread)}\n",
            f"furthest from the reference: "
            f"{_furthest(embeddings, expected, sources, _EMBEDDING_AXES)}\n",
            "\n",
            _listing(
                "cosine similarity of the two versions' embeddings of a patch, given as what "
                "it is short of 1",
                [
                    f"lowest: 1 - {format_number(distances[row])}, at {_row(row, sources)}",
                    f"mean over the batch: 1 - {format_number(mean)}",
                ],
            ),
        ]
    return Check(
        name=_WHOLE_CHECK,
        quantity=_WHOLE_QUANTITY,
        number=None if error is None else error.euclidean,
        detail="".join(lines),
    )


def _gather_patches(audio: Sequence[Path], method: DiscogsEffnet) -> _Batch:
    """Make the batch: a few patches of each audio file, as the package itself makes them.

    A file is decoded and prepared as an analysis would do it. A file the method turns
    away, for being too short or silent, gives no patch and is noted.
    """
    chosen = []
    sources: list[tuple[str, int]] = []
    taken = []
    turned_away = []
    for path in audio:
        try:
            patches = method.prepare(decode(path, method.audio))
        except AnalysisError as error:
            turned_away.append(f"{path.name}: {error}")
            continue
        places = _chosen_patches(patches.shape[0])
        first, last = len(sources), len(sources) + len(places) - 1
        rows = f"row {first}, patch" if first == last else f"rows {first} to {last}, patches"
        taken.append(f"{path.name}: {rows} {', '.join(map(str, places))} of its {patches.shape[0]}")
        chosen.append(patches[mx.array(places)])
        sources.extend((path.name, place) for place in places)
    batch = mx.concatenate(chosen) if chosen else mx.array([])
    mx.eval(batch)
    return _Batch(patches=batch, sources=sources, taken=taken, turned_away=turned_away)


def _chosen_patches(count: int) -> list[int]:
    """Say which of the `count` patches of a file go into the batch, by their places.

    They are the first, the middle one and the last: three patches, or fewer for a file
    that has fewer than three. Of an even number of patches, the middle one is the last of
    the first half.
    """
    return sorted({0, (count - 1) // 2, count - 1})


def _run_reference(onnx_file: Path, patches: mx.array) -> _Reference:
    """Run the ONNX file on a batch of patches, and read the output of every part as well.

    The outputs of the parts are values inside the graph, which a run does not give. So
    they are added to the outputs the graph declares, in the copy of the model that is in
    memory: nothing is written to a file. ONNX Runtime is given the same numbers as the
    port, as a NumPy array.
    """
    model = onnx.load(onnx_file)
    values = _part_values(model.graph)
    model.graph.output.extend(onnx.helper.make_empty_tensor_value_info(name) for name in values)
    session = ort.InferenceSession(model.SerializeToString(), providers=[_PROVIDER])
    *parts, embeddings = session.run([*values, _ONNX_EMBEDDINGS], {_ONNX_INPUT: np.array(patches)})
    return _Reference(
        parts=[mx.array(part).transpose(0, 2, 3, 1) for part in parts],
        embeddings=mx.array(embeddings),
        providers=session.get_providers(),
    )


def _part_values(graph: onnx.GraphProto) -> list[str]:
    """Find the values of the ONNX graph that are the outputs of the parts of the network.

    The result is the name of the output of the stem, of each block and of the head, in that
    order. A value is found by the kinds of the layers that make it and take it, and its
    name is only read off once it is found:

    - The stem is the convolution that takes the patches, once they have their axis for
      channels, and its activation. An activation is a multiplication of the output of a
      convolution by the sigmoid of that output.
    - Every block has one squeeze-and-excitation, which starts with an average over the
      grid that a convolution takes. What was averaged is multiplied by the numbers made
      from the averages, and the convolution that takes the product is the last of the
      block. Its output is the output of the block, unless the only layer that takes it is
      an addition: then the block adds its input, and the sum is the output. When something
      else takes it too, the addition belongs to the block after.
    - One average over the grid is taken by no convolution: the one that makes the
      embedding of the output of the head.
    """
    takers: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        for name in node.input:
            takers.setdefault(name, []).append(node)

    def taker(value: str, kind: str) -> onnx.NodeProto:
        """Give the one layer of a kind that takes a value."""
        found = [node for node in takers.get(value, []) if node.op_type == kind]
        if len(found) != 1:
            raise ValueError(
                f"the ONNX graph is not laid out as expected: the value {value!r} is taken "
                f"by {len(found)} layers of the kind {kind}, and not by one"
            )
        return found[0]

    def activated(convolution: onnx.NodeProto) -> str:
        """Give the output of the activation that follows a convolution."""
        return taker(convolution.output[0], "Mul").output[0]

    stem = activated(taker(taker(_ONNX_INPUT, "Unsqueeze").output[0], "Conv"))
    blocks = []
    head = []
    # The layers of a graph are kept in an order in which they can be run, so the averages
    # come in the order of the parts they belong to.
    for average in (node for node in graph.node if node.op_type == "GlobalAveragePool"):
        if [node.op_type for node in takers.get(average.output[0], [])] != ["Conv"]:
            head.append(average.input[0])
            continue
        last = taker(taker(average.input[0], "Mul").output[0], "Conv")
        after = takers.get(last.output[0], [])
        adds_input = [node.op_type for node in after] == ["Add"]
        blocks.append(after[0].output[0] if adds_input else last.output[0])
    return [stem, *blocks, *head]


def _check_spectrogram(audio: Sequence[Path], method: DiscogsEffnet) -> Check:
    """Compare the log-mel spectrogram of the port with Essentia's, on the same samples.

    The two are compared over the frames both have, file by file, then over all the files
    at once and band by band. The key number is the Euclidean error over all the files,
    which is undefined when no file has a frame to compare.
    """
    made = [_spectrograms(path, method) for path in audio]
    files = []
    kept = []
    # The first frame of each file among the frames compared of all the files, and its name.
    starts: list[tuple[int, str]] = []
    compared = 0
    for file in made:
        ours, theirs = shared_frames(file.port, file.reference)
        frames = ours.shape[0]
        files.append(
            SpectrogramComparison(
                name=file.name,
                reference_frames=file.reference.shape[0],
                port_frames=file.port.shape[0],
                error=relative_error(ours, theirs) if frames else None,
                largest_difference=to_float(mx.max(mx.abs(ours - theirs))) if frames else None,
            )
        )
        if frames:
            kept.append((ours, theirs))
            starts.append((compared, file.name))
            compared += frames

    taken = [file for file in made if file.cut_by_method is not None]
    lines = [
        _SPECTROGRAM,
        "\n",
        _listing(
            "the algorithms of the reference, with the parameters they give",
            [
                _parameters(_frame_cutter()),
                _parameters(es.TensorflowInputMusiCNN()),
            ],
        ),
        f"The port is run by MLX on {mx.default_device()}.\n",
        "\n",
        f"files whose spectrogram of the port has the values of the method's patches, once "
        f"cut into patches: {sum(file.cut_by_method is True for file in taken)} of the "
        f"{len(taken)} the method takes\n",
        _listing(
            "files whose spectrogram of the port has not those values",
            [file.name for file in taken if not file.cut_by_method],
        ),
        _listing(
            "files the method turned away, which have no patches to tell by",
            [file.name for file in made if file.cut_by_method is None],
        ),
        "\n",
        f"frames of the reference: {sum(file.reference_frames for file in files)}\n",
        f"frames of the port: {sum(file.port_frames for file in files)}\n",
        f"frames compared: {compared}\n",
        f"frames left out: {_left_out(files)}\n",
        "\n",
        format_spectrograms(files),
        "\n",
    ]
    if not kept:
        lines.append("No file has a frame in both versions, so nothing is compared.\n")
        return Check(
            name=_SPECTROGRAM_CHECK,
            quantity=_SPECTROGRAM_QUANTITY,
            number=None,
            detail="".join(lines),
        )

    ours = mx.concatenate([ours for ours, _theirs in kept])
    theirs = mx.concatenate([theirs for _ours, theirs in kept])
    error = relative_error(ours, theirs)
    ours_all, theirs_all = statistics(ours), statistics(theirs)
    row, band = worst_place(ours, theirs)
    start, name = max((start, name) for start, name in starts if start <= row)
    port_value, reference_value = to_float(ours[row, band]), to_float(theirs[row, band])
    lines += [
        f"Over the frames compared of all the files, {ours.shape[0]} frames of "
        f"{ours.shape[1]} bands:\n",
        f"relative error, Euclidean: {format_number(error.euclidean)}\n",
        f"relative error, maximum: {format_number(error.maximum)}\n",
        f"reference: mean {format_number(theirs_all.mean)}, "
        f"spread {format_number(theirs_all.spread)}\n",
        f"port: mean {format_number(ours_all.mean)}, spread {format_number(ours_all.spread)}\n",
        f"largest difference: {format_number(abs(port_value - reference_value))}, in {name}, "
        f"frame {row - start}, band {band}: the port gives {port_value:.9g} and the "
        f"reference {reference_value:.9g}\n",
        "\n",
        "Each band by itself, over the same frames. Bands are counted from 0, the lowest. An\n"
        "error is the relative error of the values of the band, and a mean is the mean of the\n"
        "values of a version in the band.\n",
        "\n",
        format_bands(compare_bands(ours, theirs)),
    ]
    return Check(
        name=_SPECTROGRAM_CHECK,
        quantity=_SPECTROGRAM_QUANTITY,
        number=error.euclidean,
        detail="".join(lines),
    )


def _spectrograms(path: Path, method: DiscogsEffnet) -> _Spectrograms:
    """Decode an audio file as the method wants it, and make both spectrograms of the samples."""
    samples = decode(path, method.audio)
    port = log_mel_spectrogram(samples, filterbank=_FILTERBANK, frame=_FRAME, hop=_HOP)
    try:
        patches = method.prepare(samples)
    except AnalysisError:
        cut_by_method = None
    else:
        cut = cut_into_patches(port, size=_PATCH_FRAMES, step=_PATCH_STEP)
        cut_by_method = cut.shape == patches.shape and bool(mx.array_equal(cut, patches))
    reference = _reference_spectrogram(samples)
    mx.eval(port, reference)
    return _Spectrograms(
        name=path.name, port=port, reference=reference, cut_by_method=cut_by_method
    )


def _reference_spectrogram(samples: mx.array) -> mx.array:
    """Make Essentia's spectrogram of some samples, as an array of shape (frames, bands).

    Essentia is given the very numbers the port has, as a NumPy array. The frame cutter
    keeps its own count of where it is in the samples, so each call gives the next frame,
    and one with no samples when there are no more. A new one is made for every file.
    """
    signal = np.array(samples)
    cutter = _frame_cutter()
    to_bands = es.TensorflowInputMusiCNN()
    rows = []
    while len(frame := cutter(signal)):
        rows.append(to_bands(frame))
    return mx.array(np.array(rows))


def _frame_cutter() -> es.FrameCutter:
    """Make the frame cutter of the reference, with nothing set but the two sizes."""
    return es.FrameCutter(frameSize=_REFERENCE_FRAME, hopSize=_REFERENCE_HOP)


def _check_decoding(
    audio: Sequence[Path], inputs: Sequence[InputFile], method: DiscogsEffnet
) -> list[Check]:
    """Compare the samples the port makes of each audio file with those of Essentia's loader.

    Every file is decoded once by the package and loaded twice by Essentia, as the
    reference and at the fastest resampling the loader has. The port's samples are compared
    with each, after the offset between the two is found and taken out. The result is one
    check, whose key number is the largest Euclidean error of a file against the reference,
    and a second check when some file has an offset other than zero. When a file has no
    error against the reference, because nothing of it was compared or because the error
    is undefined, there is no saying which file is the worst: the key number is then
    undefined, and what it measures names the first such file.
    """
    # What each way of loading is called in the report, and the quality it is asked for,
    # where `None` leaves the quality as the loader has it. The reference comes first.
    left_alone = _loader(audio[0], None).paramValue(_QUALITY)
    ways = {
        f"the reference, MonoLoader with {_QUALITY} left at {left_alone}": None,
        f"MonoLoader with {_QUALITY} at {_FAST_QUALITY}": _FAST_QUALITY,
    }
    compared: dict[str, list[SampleComparison]] = {way: [] for way in ways}
    for path in audio:
        port = decode(path, method.audio)
        for way, quality in ways.items():
            compared[way].append(
                compare_samples(
                    path.name,
                    port,
                    mx.array(_loader(path, quality)()),
                    sample_rate=_REFERENCE_SAMPLE_RATE,
                    max_shift=_MAX_SHIFT,
                    stretch=_STRETCH,
                )
            )

    lines = [
        _DECODING,
        "\n",
        _listing(
            f"the command of the port, where {_ANY_FILE} stands for the file",
            [" ".join(ffmpeg_command(_ANY_FILE, method.audio))],
        ),
        _listing(
            "the loaders of Essentia, with the parameters they give",
            [
                _parameters(_loader(audio[0], quality), without={"filename"})
                for quality in ways.values()
            ],
        ),
    ]
    for way, files in compared.items():
        lines += ["\n", *_decoding_tables(way, files, inputs)]

    reference = next(iter(compared.values()))
    errors = {file.name: None if file.error is None else file.error.euclidean for file in reference}
    known = {name: error for name, error in errors.items() if error is not None}
    number: float | None
    if len(known) == len(errors):
        worst = max(known, key=known.__getitem__)
        number = known[worst]
        quantity = f"{_DECODING_QUANTITY} ({worst})"
    else:
        number = None
        without = next(name for name in errors if name not in known)
        quantity = f"{_DECODING_QUANTITY} ({without} has none)"
    checks = [Check(name=_DECODING_CHECK, quantity=quantity, number=number, detail="".join(lines))]
    offsets = _check_offsets(compared)
    if offsets is not None:
        checks.append(offsets)
    return checks


def _loader(path: Path, quality: int | None) -> es.MonoLoader:
    """Make Essentia's loader of one file as mono at the sample rate of the reference.

    Nothing else is set, unless a quality of resampling is given.
    """
    settings = {} if quality is None else {_QUALITY: quality}
    return es.MonoLoader(filename=str(path), sampleRate=_REFERENCE_SAMPLE_RATE, **settings)


def _decoding_tables(
    way: str, files: Sequence[SampleComparison], inputs: Sequence[InputFile]
) -> list[str]:
    """Lay out how the port's samples compare with one way of loading the files.

    The result is the lines of that part of the section: the table of the files, what the
    table shows about lengths and offsets in a few counts, and the table of the groups.
    """
    count = len(files)
    same_length = sum(file.port_samples == file.reference_samples for file in files)
    in_step = sum(file.offset == 0 for file in files)
    return [
        f"Against {way}:\n",
        "\n",
        format_samples(files),
        "\n",
        f"files with as many samples in both versions: {same_length} of {count}\n",
        f"files with an offset of 0: {in_step} of {count}\n",
        _listing(
            "files with another offset",
            [f"{file.name}: {file.offset}" for file in files if file.offset],
        ),
        _listing(
            "files with no offset found, which are compared as they are",
            [file.name for file in files if file.offset is None],
        ),
        _listing(
            f"files whose offset is the largest looked for, {_MAX_SHIFT} either way, and may "
            f"stand for a larger one",
            [file.name for file in files if file.offset in (_MAX_SHIFT, -_MAX_SHIFT)],
        ),
        "\n",
        format_groups(_groups(files, inputs)),
    ]


def _groups(files: Sequence[SampleComparison], inputs: Sequence[InputFile]) -> list[ErrorGroup]:
    """Put the files into groups of one codec, one sample rate and one number of channels.

    The groups of a kind are in the order in which the files first show them. The error
    of a file is its Euclidean one, and a file without one is counted in its groups.
    """
    kinds: dict[str, Callable[[InputFile], str]] = {
        "codec": lambda file: file.codec,
        "sample rate of the file": lambda file: f"{file.sample_rate} Hz",
        "channels of the file": lambda file: str(file.channels),
    }
    errors = [None if file.error is None else file.error.euclidean for file in files]
    return [
        group_errors(
            f"{kind} {value}",
            {
                described.name: error
                for described, error in zip(inputs, errors, strict=True)
                if of(described) == value
            },
        )
        for kind, of in kinds.items()
        for value in dict.fromkeys(map(of, inputs))
    ]


def _check_offsets(compared: Mapping[str, Sequence[SampleComparison]]) -> Check | None:
    """Make the check that says some file has an offset, or `None` when no file has one.

    Its key number is the offset furthest from zero, with its sign, of any file against any
    way of loading it, and its section lists every offset that is not zero.
    """
    found = [
        (file.offset, file.name, way)
        for way, files in compared.items()
        for file in files
        if file.offset
    ]
    if not found:
        return None
    furthest, name, way = max(found, key=lambda offset: abs(offset[0]))
    detail = (
        "An offset is by how many samples the port has the audio later than the other\n"
        "version, and is below zero when it has it earlier. How it is found, and what it\n"
        "means for a steady tone, is in the section before this.\n"
        "\n"
    ) + _listing(
        "offsets other than 0",
        [f"{file}, against {against}: {offset}" for offset, file, against in found],
    )
    return Check(
        name=_OFFSET_CHECK,
        quantity=f"{_OFFSET_QUANTITY} ({name}, against {way})",
        number=furthest,
        detail=detail,
    )


def _check_vectors(
    original: Path,
    weights_file: Path,
    audio: Sequence[Path],
    inputs: Sequence[InputFile],
    method: DiscogsEffnet,
) -> list[Check]:
    """Compare the vector the port makes of each audio file with the reference's, end to end.

    Every file goes through the pipeline of the package twice and through Essentia twice,
    once for each way of loading it, and what they make is used by all five checks that
    come of this: the vectors set against the distance between recordings, the distance of
    the port from the reference by itself, the ranking of the files, whether a batch
    changes an embedding, and whether a second run gives the same vectors.
    """
    names = [path.name for path in audio]
    left_alone = _loader(audio[0], None).paramValue(_QUALITY)
    # What each way of loading is called, and the quality it is asked for, as in the check
    # of the decoding. The reference comes first.
    ways = {
        f"the reference, MonoLoader with {_QUALITY} left at {left_alone}": None,
        f"MonoLoader with {_QUALITY} at {_FAST_QUALITY}": _FAST_QUALITY,
    }
    predictor = _predictor(original)
    with _weights_in_place(weights_file, method):
        port = _run_port(audio, method)
        loaded = {
            way: _load_reference(audio, quality, predictor, method) for way, quality in ways.items()
        }
        among_others = _embed_among_others(port.patches, method)
    compared = {way: _compare_vectors(names, port, made) for way, made in loaded.items()}
    reference = next(iter(loaded.values()))
    return [
        _check_ratios(names, port, loaded, compared, predictor, method),
        _check_distances(inputs, port, loaded, compared),
        _check_ranking(names, port, reference.vectors(_REFERENCE_RULE)),
        _check_batches(names, port, among_others, method),
        _check_determinism(names, port),
    ]


@contextmanager
def _weights_in_place(weights_file: Path, method: DiscogsEffnet) -> Iterator[None]:
    """Have the method find a weights file where it looks for its own, until this is left.

    The method reads its weights from its folder of the cache, under one name. So the
    variable that names the cache folder is set to a new temporary folder, and a link to
    the file is put in there under that name. On the way out the variable is put back as
    it was and the folder is removed. The network the method read stays in memory, as the
    package keeps it.
    """
    before = os.environ.get(_OVERRIDE)
    with tempfile.TemporaryDirectory(prefix="verify-port-cache-") as cache:
        os.environ[_OVERRIDE] = cache
        try:
            place = method_folder(method.name, method.version) / FILE_NAME
            place.parent.mkdir(parents=True)
            place.symlink_to(weights_file.resolve())
            yield
        finally:
            if before is None:
                del os.environ[_OVERRIDE]
            else:
                os.environ[_OVERRIDE] = before


def _run_port(audio: Sequence[Path], method: DiscogsEffnet) -> _Port:
    """Make the port's vector of every audio file, twice, and what the checks need besides.

    The first run keeps the samples it decoded. The patches of each file are made of those,
    so that no file is decoded for them again, and are taken through the network file by
    file. The second run starts from the files again.
    """
    decoder = _KeepingDecoder()
    vectors, failed = _analyze(audio, method, decoder)
    again, _failed_again = _analyze(audio, method, None)
    # A file that has a vector was prepared from these very samples, so it is not turned
    # away here.
    patches = {place: method.prepare(decoder.samples[audio[place]]) for place in sorted(vectors)}
    return _Port(
        vectors=vectors,
        again=again,
        turned_away=[f"{audio[place].name}: {error}" for place, error in sorted(failed.items())],
        patches=patches,
        embeddings={place: _embed(method, made) for place, made in patches.items()},
    )


def _analyze(
    audio: Sequence[Path], method: DiscogsEffnet, decoder: Decoder | None
) -> tuple[dict[int, mx.array], dict[int, Exception]]:
    """Run the pipeline of the package over the audio files, each known by its place.

    The result is the vector of each file that got one, and the error of each that did
    not. Without a decoder the run decodes as the package does when it is given none.
    """
    vectors: dict[int, mx.array] = {}
    failed = analyze_tracks(
        list(enumerate(audio)), method, _WORKERS, vectors.__setitem__, decode=decoder
    )
    return vectors, dict(failed)


def _embed(method: DiscogsEffnet, patches: mx.array) -> mx.array:
    """Take patches through the network of the method, in batches of the size it declares.

    The batches are cut from the patches in their order, and each is worked out by itself
    before the next, as the pipeline does it. The last one holds what is left.
    """
    parts = []
    for start in range(0, patches.shape[0], method.batch_size):
        part = method.compute(patches[start : start + method.batch_size])
        mx.eval(part)
        parts.append(part)
    embeddings = mx.concatenate(parts)
    mx.eval(embeddings)
    return embeddings


def _embed_among_others(patches: Mapping[int, mx.array], method: DiscogsEffnet) -> _AmongOthers:
    """Take the patches of all the files through the network together, dealt out in turn.

    The patches are put in one row: the first of every file, then the second of every file
    that has one, and so on. Each file gets its embeddings back with its patches in their
    own order, and with how many patches the batch of each of them held.
    """
    if not patches:
        return _AmongOthers(embeddings={}, batch_sizes={})
    longest = max(made.shape[0] for made in patches.values())
    dealt = [
        (place, patch)
        for patch in range(longest)
        for place, made in patches.items()
        if patch < made.shape[0]
    ]
    # Where the patches of each file start in all the patches laid end to end.
    starts: dict[int, int] = {}
    count = 0
    for place, made in patches.items():
        starts[place] = count
        count += made.shape[0]
    rows = mx.array([starts[place] + patch for place, patch in dealt])
    embeddings = _embed(method, mx.concatenate(list(patches.values()))[rows])
    # The rows of the patches of each file among the patches as they were dealt.
    found: dict[int, list[int]] = {place: [] for place in patches}
    for row, (place, _patch) in enumerate(dealt):
        found[place].append(row)
    sizes = _batch_sizes(len(dealt), method.batch_size)
    return _AmongOthers(
        embeddings={place: embeddings[mx.array(rows_of)] for place, rows_of in found.items()},
        batch_sizes={place: [sizes[row] for row in rows_of] for place, rows_of in found.items()},
    )


def _batch_sizes(count: int, size: int) -> list[int]:
    """Give, for each of `count` rows cut into batches of `size`, how many rows its batch holds.

    Every batch is full but the last, which holds what is left.
    """
    return [min(size, count - row // size * size) for row in range(count)]


def _predictor(original: Path) -> es.TensorflowPredictEffnetDiscogs:
    """Make Essentia's predictor for the original model, set to give the embeddings.

    Nothing is set but the file of the model and the output to give.
    """
    return es.TensorflowPredictEffnetDiscogs(
        graphFilename=str(original), output=_ORIGINAL_EMBEDDINGS
    )


def _load_reference(
    audio: Sequence[Path],
    quality: int | None,
    predictor: es.TensorflowPredictEffnetDiscogs,
    method: DiscogsEffnet,
) -> _Loaded:
    """Load every audio file with Essentia in one way, and make of its samples what is compared.

    A file is loaded once. The predictor gives the embeddings of the reference, and the
    port is given the very same samples, to make its vector of them.
    """
    embeddings: dict[int, np.ndarray] = {}
    same_samples: dict[int, mx.array] = {}
    for place, path in enumerate(audio):
        samples = _loader(path, quality)()
        embeddings[place] = _reference_embeddings(predictor, samples)
        try:
            patches = method.prepare(mx.array(samples))
        except AnalysisError:
            continue
        vector = method.combine(_embed(method, patches))
        mx.eval(vector)
        same_samples[place] = vector
    return _Loaded(embeddings=embeddings, same_samples=same_samples)


def _reference_embeddings(
    predictor: es.TensorflowPredictEffnetDiscogs, samples: np.ndarray
) -> np.ndarray:
    """Give what Essentia's predictor makes of some samples, as an array with a row for each patch.

    For samples too few to fill one patch the predictor gives an empty list, and for no
    samples at all it raises. Either way the result here is an array with no rows.
    """
    if not len(samples):
        return np.zeros((0, 0), dtype=np.float32)
    return np.asarray(predictor(samples), dtype=np.float32)


def _compare_vectors(
    names: Sequence[str], port: _Port, loaded: _Loaded
) -> dict[int, VectorComparison]:
    """Compare the port's vector of each file with the reference's, for one way of loading.

    The result has the files that both versions made a vector of, by their places and in
    the order of the places. The nearest other recording of a file is looked for among
    those files.
    """
    reference = loaded.vectors(_REFERENCE_RULE)
    places = sorted(port.vectors.keys() & reference.keys())
    if not places:
        return {}
    ours = mx.stack([port.vectors[place] for place in places])
    theirs = mx.stack([reference[place] for place in places])
    distances = to_list(cosine_distances(ours, theirs), float)
    between = _nested(pairwise_cosine_distances(theirs))
    sources = [source_of(names[place]) for place in places]
    compared = {}
    for row, place in enumerate(places):
        others = [other for other, source in enumerate(sources) if source != sources[row]]
        nearest = nearest_first(between[row], others)[:1]
        same_samples = loaded.same_samples.get(place)
        compared[place] = VectorComparison(
            name=names[place],
            reference_patches=loaded.embeddings[place].shape[0],
            port_patches=port.patches[place].shape[0],
            distance=distances[row],
            same_samples_distance=None
            if same_samples is None
            else _distance(same_samples, reference[place]),
            error=relative_error(port.vectors[place], reference[place]),
            nearest=names[places[nearest[0]]] if nearest else None,
            nearest_distance=between[row][nearest[0]] if nearest else None,
        )
    return compared


def _check_ratios(
    names: Sequence[str],
    port: _Port,
    loaded: Mapping[str, _Loaded],
    compared: Mapping[str, Mapping[int, VectorComparison]],
    predictor: es.TensorflowPredictEffnetDiscogs,
    method: DiscogsEffnet,
) -> Check:
    """Set the distance of each port's vector from the reference's against that between recordings.

    The key number is the largest ratio of a file against the reference, which is the
    first of the ways of loading. It is undefined when no file has a ratio, as when all the
    files are forms of one recording.
    """
    reference = next(iter(loaded.values()))
    lines = [
        _VECTORS,
        "\n",
        f"The run of the port has {_WORKERS} threads that decode and batches of "
        f"{method.batch_size} patches, and MLX runs it on {mx.default_device()}.\n",
        _listing(
            "the predictor of the reference, with the parameters it gives",
            [_parameters(predictor, without={"graphFilename"})],
        ),
        _listing(
            "what the predictor gave for each file from the loader of the reference, as the "
            "element type and the shape of an array",
            [
                f"{names[place]}: {made.dtype} {made.shape}"
                for place, made in reference.embeddings.items()
            ],
        ),
        _listing("files the port made no vector of, which are not compared", port.turned_away),
    ]
    for way, files in compared.items():
        without = [names[place] for place, made in loaded[way].embeddings.items() if not len(made)]
        same_count = sum(file.port_patches == file.reference_patches for file in files.values())
        lines += [
            "\n",
            f"Against {way}:\n",
            "\n",
            format_vectors(list(files.values())),
            "\n",
            f"files compared: {len(files)} of {len(names)}\n",
            f"files with as many patches in both versions: {same_count} of {len(files)}\n",
            _listing("files the reference made no patch of, which are not compared", without),
            f"largest ratio: {_largest(_ratios(files))}\n",
        ]
    ratios = _ratios(next(iter(compared.values())))
    known = {name: ratio for name, ratio in ratios.items() if ratio is not None}
    if known:
        worst = max(known, key=known.__getitem__)
        number: float | None = known[worst]
        quantity = f"{_VECTORS_QUANTITY} ({worst})"
    else:
        number = None
        quantity = f"{_VECTORS_QUANTITY} (no file has one)"
    return Check(name=_VECTORS_CHECK, quantity=quantity, number=number, detail="".join(lines))


def _check_distances(
    inputs: Sequence[InputFile],
    port: _Port,
    loaded: Mapping[str, _Loaded],
    compared: Mapping[str, Mapping[int, VectorComparison]],
) -> Check:
    """Sum up the distance of the port's vectors from the reference's, and what it is made of.

    The distances are set beside those from the same samples, beside the distance between
    the two ways of loading, beside the distances between the reference's own vectors of
    the forms of one recording, and they are taken under each of the three rules. The key
    number is the largest end-to-end distance of a file against the reference, which is
    undefined when no file was compared.
    """
    names = [file.name for file in inputs]
    (reference_way, reference), *others = loaded.items()
    lines = [_DISTANCE, "\n", _ORIGIN]
    for way, files in compared.items():
        end_to_end = {file.name: file.distance for file in files.values()}
        same_samples = {file.name: file.same_samples_distance for file in files.values()}
        lines.append(
            _listing(
                f"against {way}",
                [
                    _summed_up(group_errors("end to end", end_to_end)),
                    _summed_up(group_errors("same samples", same_samples)),
                ],
            )
        )
    theirs = reference.vectors(_REFERENCE_RULE)
    for way, other in others:
        apart = {
            names[place]: _distance(vector, theirs[place])
            for place, vector in other.vectors(_REFERENCE_RULE).items()
            if place in theirs
        }
        lines += [
            "\n",
            "The two ways of loading. The distance between the reference's own two vectors of a\n"
            "file, one from each way of loading it:\n",
            f"  {_summed_up(group_errors(f'{way}, against {reference_way}', apart))}\n",
        ]

    files = compared[reference_way]
    forms = _compare_forms(inputs, files, theirs)
    lines += ["\n", _FORMS, "\n"]
    if forms:
        kinds = dict.fromkeys(pair.differ_in for pair in forms)
        lines += [
            format_forms(forms),
            "\n",
            _listing(
                "the distance between the reference's two vectors, over the pairs that differ "
                "in the same things",
                [
                    _summed_up(
                        group_errors(
                            kind,
                            {
                                f"{pair.first} and {pair.second}": pair.reference_distance
                                for pair in forms
                                if pair.differ_in == kind
                            },
                        ),
                        of="pairs",
                    )
                    for kind in kinds
                ],
            ),
            _listing(
                "the distance of the port from the reference, over the files of those pairs",
                [
                    _summed_up(
                        group_errors(
                            "end to end",
                            {
                                file.name: file.distance
                                for file in files.values()
                                if any(file.name in (pair.first, pair.second) for pair in forms)
                            },
                        )
                    )
                ],
            ),
        ]
    else:
        lines.append("No two of the files compared are forms of one recording.\n")

    lines += ["\n", _RULES, "\n", *_rule_lines(names, port, reference)]

    distances = {file.name: file.distance for file in files.values()}
    if distances:
        worst = max(distances, key=distances.__getitem__)
        number: float | None = distances[worst]
        quantity = f"{_DISTANCE_QUANTITY} ({worst})"
    else:
        number = None
        quantity = f"{_DISTANCE_QUANTITY} (no file was compared)"
    return Check(name=_DISTANCE_CHECK, quantity=quantity, number=number, detail="".join(lines))


def _compare_forms(
    inputs: Sequence[InputFile],
    compared: Mapping[int, VectorComparison],
    reference: Mapping[int, mx.array],
) -> list[FormComparison]:
    """Pair the files compared that are forms of one recording, in the order of the files."""
    return [
        FormComparison(
            first=inputs[first].name,
            second=inputs[second].name,
            differ_in=", ".join(
                kind for kind, of in _FORM_KINDS.items() if of(inputs[first]) != of(inputs[second])
            )
            or "nothing the table of the inputs shows",
            reference_distance=_distance(reference[first], reference[second]),
            first_distance=compared[first].distance,
            second_distance=compared[second].distance,
        )
        for first, second in combinations(compared, 2)
        if source_of(inputs[first].name) == source_of(inputs[second].name)
    ]


def _rule_lines(names: Sequence[str], port: _Port, reference: _Loaded) -> list[str]:
    """Try each rule of the method against NumPy's, alone and end to end, and say what came of it.

    The result is the lines of that part of the section: for each rule, the error of the
    rule of the port against NumPy's on the port's own embeddings, and the distance between
    the port's vector and the reference's under the rule, each summed up over the files.
    """
    alone = []
    end_to_end = []
    for rule, numpy_rule in _NUMPY_RULES.items():
        ruled = DiscogsEffnet(pooling=rule)
        theirs = reference.vectors(rule)
        errors: dict[str, float | None] = {}
        distances: dict[str, float | None] = {}
        for place, embeddings in port.embeddings.items():
            ours = ruled.combine(embeddings)
            by_numpy = mx.array(numpy_rule(np.array(embeddings), axis=0))
            errors[names[place]] = relative_error(ours, by_numpy).euclidean
            if place in theirs:
                distances[names[place]] = _distance(ours, theirs[place])
        alone.append(_summed_up(group_errors(rule, errors)))
        end_to_end.append(_summed_up(group_errors(rule, distances)))
    return [
        _listing(
            "the rule of the port against NumPy's, on the same embeddings (relative error, "
            "Euclidean)",
            alone,
        ),
        _listing(
            "the port's vector against the reference's under each rule, end to end (1 - cosine)",
            end_to_end,
        ),
    ]


def _check_ranking(names: Sequence[str], port: _Port, reference: Mapping[int, mx.array]) -> Check:
    """Compare the order of the other files about each file under the port and the reference.

    The files are those both versions made a vector of. The key number is how many of them
    have another file nearest under the port than under the reference, which is undefined
    when no file was compared.
    """
    places = sorted(port.vectors.keys() & reference.keys())
    if not places:
        return Check(
            name=_RANKING_CHECK,
            quantity=_RANKING_QUANTITY,
            number=None,
            detail=_RANKING + "\nNo file has a vector in both versions, so nothing is ranked.\n",
        )
    ours = _nested(pairwise_cosine_distances(mx.stack([port.vectors[place] for place in places])))
    theirs = _nested(pairwise_cosine_distances(mx.stack([reference[place] for place in places])))
    files = [names[place] for place in places]
    rankings = [compare_rankings(ours[row], theirs[row], place=row) for row in range(len(files))]

    def order(distances: Sequence[Sequence[float]], row: int) -> list[int]:
        """Put the other files in order about one file, from the nearest."""
        return nearest_first(distances[row], [other for other in range(len(files)) if other != row])

    def first_three(distances: Sequence[Sequence[float]], row: int) -> str:
        """Name the first three of the other files about one file."""
        return ", ".join(files[other] for other in order(distances, row)[:3])

    other_nearest = []
    for row, file in enumerate(files):
        if rankings[row].same_nearest:
            continue
        of_reference, of_port = order(theirs, row)[0], order(ours, row)[0]
        other_nearest.append(
            f"{file}: the reference has {files[of_reference]} nearest, at "
            f"{format_number(theirs[row][of_reference])}, and the port {files[of_port]}, "
            f"which the reference has at {format_number(theirs[row][of_port])}"
        )
    correlations = {
        file: ranking.correlation
        for file, ranking in zip(files, rankings, strict=True)
        if ranking.correlation is not None
    }
    lines = [
        _RANKING,
        "\n",
        f"files ranked about, each among the {len(files) - 1} others: {len(files)}\n",
        f"files with the same nearest file in both versions: "
        f"{sum(ranking.same_nearest for ranking in rankings)} of {len(files)}\n",
        _listing("files with another nearest file", other_nearest),
        f"files with the same first three in the same order in both versions: "
        f"{sum(ranking.same_first_three for ranking in rankings)} of {len(files)}\n",
        _listing(
            "files with other first three",
            [
                f"{file}: the reference has {first_three(theirs, row)}, and the port "
                f"{first_three(ours, row)}"
                for row, file in enumerate(files)
                if not rankings[row].same_first_three
            ],
        ),
        f"files whose whole order is the same in both versions, which is a rank correlation "
        f"of 1: {sum(value == 1 for value in correlations.values())} of {len(files)}\n",
    ]
    if correlations:
        lowest = min(correlations, key=correlations.__getitem__)
        typical = group_errors("rank correlation", correlations).typical
        lines += [
            f"lowest rank correlation: {correlations[lowest]:.6f} ({lowest})\n",
            f"typical rank correlation, the median over the files: {typical:.6f}\n",
        ]
    return Check(
        name=_RANKING_CHECK,
        quantity=f"{_RANKING_QUANTITY}, of {len(files)}",
        number=sum(not ranking.same_nearest for ranking in rankings),
        detail="".join(lines),
    )


def _check_batches(
    names: Sequence[str],
    port: _Port,
    among_others: _AmongOthers,
    method: DiscogsEffnet,
) -> Check:
    """Compare the embeddings of each file's patches among those of other files with the same alone.

    The key number is the largest Euclidean error of a file. It is undefined when no file
    has patches, and when the error of some file is undefined.
    """
    errors = {
        place: relative_error(among_others.embeddings[place], alone)
        for place, alone in port.embeddings.items()
    }
    # For every patch of every file: whether its two batches held as many patches, and
    # whether its two embeddings have the same bits.
    patches = [
        (alone_size == among_size, same)
        for place, alone in port.embeddings.items()
        for alone_size, among_size, same in zip(
            _batch_sizes(alone.shape[0], method.batch_size),
            among_others.batch_sizes[place],
            _same_rows(among_others.embeddings[place], alone),
            strict=True,
        )
    ]
    same_files = sum(
        _same_bits(among_others.embeddings[place], alone)
        for place, alone in port.embeddings.items()
    )
    lines = [
        _BATCHES,
        "\n",
        f"files: {len(errors)}, with {len(patches)} patches between them, in batches of "
        f"{method.batch_size}\n",
        f"files whose embeddings are the same bit for bit both ways: {same_files} of "
        f"{len(errors)}\n",
        f"patches whose two batches held as many patches: "
        f"{sum(same_size for same_size, _same in patches)}, of which the same bit for bit both "
        f"ways: {sum(same for same_size, same in patches if same_size)}\n",
        f"patches whose two batches held different numbers of patches: "
        f"{sum(not same_size for same_size, _same in patches)}, of which the same bit for bit "
        f"both ways: {sum(same for same_size, same in patches if not same_size)}\n",
        _listing(
            "the error of the embeddings of a file among others",
            [
                _summed_up(
                    group_errors(norm, {names[place]: of(error) for place, error in errors.items()})
                )
                for norm, of in (
                    ("Euclidean", lambda error: error.euclidean),
                    ("maximum", lambda error: error.maximum),
                )
            ],
        ),
    ]
    known = {
        place: error.euclidean for place, error in errors.items() if error.euclidean is not None
    }
    if known and len(known) == len(errors):
        worst = max(known, key=known.__getitem__)
        lines.append(
            f"furthest apart in {names[worst]}: "
            f"{_furthest_embedding(among_others.embeddings[worst], port.embeddings[worst])}\n"
        )
        number: float | None = known[worst]
        quantity = f"{_BATCHES_QUANTITY} ({names[worst]})"
    else:
        number = None
        quantity = f"{_BATCHES_QUANTITY} (not every file has one)"

    lines += ["\n", *_pipeline_lines(names, port, among_others.embeddings, method)]
    return Check(name=_BATCHES_CHECK, quantity=quantity, number=number, detail="".join(lines))


def _pipeline_lines(
    names: Sequence[str],
    port: _Port,
    among_others: Mapping[int, mx.array],
    method: DiscogsEffnet,
) -> list[str]:
    """Set the vectors the pipeline made beside the rule applied to the embeddings of this check.

    The pipeline fills its batches from the files as its threads finish them, which is a
    third way of putting patches side by side. The result is the lines that say how its
    vectors compare with those made of the embeddings of each of the two ways here.
    """
    lines = [
        "The vectors of the pipeline, which are the port's in the checks before this, come\n"
        "from batches filled in a third way: with the patches of the files one file after\n"
        "another, in the order its threads finished them. Each is set here beside the rule of\n"
        "the method applied to the embeddings of the file from each of the two ways above.\n"
    ]
    for way, embeddings in (("alone", port.embeddings), ("among others", among_others)):
        made = {place: method.combine(rows) for place, rows in embeddings.items()}
        same = sum(_same_bits(port.vectors[place], vector) for place, vector in made.items())
        errors = {
            names[place]: relative_error(port.vectors[place], vector).euclidean
            for place, vector in made.items()
        }
        lines.append(
            _listing(
                f"the vector of the pipeline against that of the embeddings {way}",
                [
                    f"the same bit for bit: {same} of {len(made)} files",
                    _summed_up(group_errors("relative error, Euclidean", errors)),
                ],
            )
        )
    return lines


def _check_determinism(names: Sequence[str], port: _Port) -> Check:
    """Compare the vectors of two runs of the pipeline over the same files, bit for bit.

    The key number is how many files have not the same vector from both runs. A file that
    only one of the runs made a vector of is among them.
    """
    both = sorted(port.vectors.keys() & port.again.keys())
    one_only = sorted(port.vectors.keys() ^ port.again.keys())
    differing = [place for place in both if not _same_bits(port.vectors[place], port.again[place])]
    lines = [
        _DETERMINISM,
        "\n",
        f"Each run has {_WORKERS} threads that decode.\n",
        f"files with a vector from both runs: {len(both)}\n",
        f"files whose two vectors are the same bit for bit: {len(both) - len(differing)} of "
        f"{len(both)}\n",
        _listing(
            "files whose two vectors differ, with the relative error of the second against "
            "the first, Euclidean, and 1 less the cosine between the two",
            [
                f"{names[place]}: "
                f"{format_number(relative_error(port.again[place], port.vectors[place]).euclidean)}"
                f", 1 - {format_number(_distance(port.again[place], port.vectors[place]))}"
                for place in differing
            ],
        ),
        _listing(
            "files with a vector from one of the runs only",
            [names[place] for place in one_only],
        ),
    ]
    return Check(
        name=_DETERMINISM_CHECK,
        quantity=f"{_DETERMINISM_QUANTITY}, of {len(both) + len(one_only)}",
        number=len(differing) + len(one_only),
        detail="".join(lines),
    )


def _ratios(files: Mapping[int, VectorComparison]) -> dict[str, float | None]:
    """Give the ratio of each file compared, by the name of the file."""
    return {file.name: file.ratio for file in files.values()}


def _largest(numbers: Mapping[str, float | None]) -> str:
    """Say which of the numbers that are known is the largest, and what it belongs to."""
    known = {name: number for name, number in numbers.items() if number is not None}
    if not known:
        return format_number(None)
    name = max(known, key=known.__getitem__)
    return f"{format_number(known[name])} ({name})"


def _summed_up(group: ErrorGroup, of: str = "files") -> str:
    """Give the typical and the worst of some numbers as one line, under the name of the group."""
    if group.worst is None:
        return f"{group.name}: no number over {group.files} {of}"
    return (
        f"{group.name}: typical {format_number(group.typical)}, worst "
        f"{format_number(group.worst)} ({group.worst_file}), over {group.files} {of}"
    )


def _distance(values: mx.array, reference: mx.array) -> float:
    """Give 1 less the cosine of the angle between two vectors."""
    rows = cosine_distances(mx.expand_dims(values, 0), mx.expand_dims(reference, 0))
    return to_float(rows[0])


def _nested(table: mx.array) -> list[list[float]]:
    """Give a two-dimensional array as a list of its rows, each a list of numbers."""
    return [to_list(row, float) for row in table]


def _same_bits(first: mx.array, second: mx.array) -> bool:
    """Say whether two arrays have the same shape and the same bits in every value."""
    return first.shape == second.shape and bytes(memoryview(first)) == bytes(memoryview(second))


def _same_rows(first: mx.array, second: mx.array) -> list[bool]:
    """Say of each row of two arrays of one shape whether it has the same bits in both."""
    ours, theirs = bytes(memoryview(first)), bytes(memoryview(second))
    width = len(ours) // first.shape[0]
    return [
        ours[start : start + width] == theirs[start : start + width]
        for start in range(0, len(ours), width)
    ]


def _furthest_embedding(values: mx.array, reference: mx.array) -> str:
    """Say where the embeddings of a file differ most between two ways of making them."""
    patch, value = worst_place(values, reference)
    ours, theirs = to_float(values[patch, value]), to_float(reference[patch, value])
    return (
        f"patch {patch}, value {value}: among others it is {ours:.9g} and alone {theirs:.9g}, "
        f"which are {format_number(abs(ours - theirs))} apart"
    )


def _parameters(
    algorithm: es.FrameCutter
    | es.TensorflowInputMusiCNN
    | es.MonoLoader
    | es.TensorflowPredictEffnetDiscogs,
    without: Collection[str] = (),
) -> str:
    """Name an Essentia algorithm and give each of its parameters as it reports them itself.

    The parameters named in `without` are left out. A parameter that is a string with
    nothing in it is shown as two quotation marks.
    """
    names = [name for name in algorithm.parameterNames() if name not in without]
    if not names:
        return f"{algorithm.name()}: it has no parameters"
    values = {name: algorithm.paramValue(name) for name in names}
    return f"{algorithm.name()}: " + ", ".join(
        f"{name} {_EMPTY_STRING if value == '' else value}" for name, value in values.items()
    )


def _left_out(files: Sequence[SpectrogramComparison]) -> str:
    """Say how many frames of each version were left out, and in how many of the files."""
    beyond = {
        "the reference": [file.reference_frames - file.port_frames for file in files],
        "the port": [file.port_frames - file.reference_frames for file in files],
    }
    said = [
        f"{sum(more)} of {version}, in {len(more)} of the files"
        for version, counts in beyond.items()
        if (more := [count for count in counts if count > 0])
    ]
    return "; ".join(said) if said else "none"


def _error(values: mx.array, reference: mx.array) -> RelativeError | None:
    """Measure the error of an output, or give `None` when it has not the reference's shape."""
    if values.shape != reference.shape:
        return None
    return relative_error(values, reference)


def _furthest(
    values: mx.array,
    reference: mx.array,
    sources: Sequence[tuple[str, int]],
    axes: Sequence[str],
) -> str:
    """Say where an output of the port is furthest from the reference's, and by how much.

    The first axis of both is the batch, so the place is in one row, which is one patch of
    one file. `axes` names the axes after the first.
    """
    if values.shape != reference.shape:
        return f"not compared, since the output of the port has the shape {values.shape}"
    row, *within = place = worst_place(values, reference)
    position = ", ".join(f"{axis} {at}" for axis, at in zip(axes, within, strict=True))
    ours, theirs = to_float(values[place]), to_float(reference[place])
    return (
        f"{_row(row, sources)}, {position}: the port gives {ours:.9g} and the reference "
        f"{theirs:.9g}, which are {format_number(abs(ours - theirs))} apart"
    )


def _row(row: int, sources: Sequence[tuple[str, int]]) -> str:
    """Name a row of the batch: its number, and the file and the patch it holds."""
    name, patch = sources[row]
    return f"row {row} ({name}, patch {patch})"


def _sizes(arrays: Mapping[str, mx.array]) -> str:
    """Say how many arrays there are and how many values they hold between them."""
    return f"{len(arrays)} arrays, {sum(array.size for array in arrays.values())} values"


def _named(name: str, array: mx.array) -> str:
    """Give an array as a listing shows it: its name and its shape."""
    return f"{name} {array.shape}"


def _closest(array: mx.array, candidates: Mapping[str, mx.array]) -> str:
    """Say which of the candidates comes closest to an array that has no equal."""
    closest = closest_array(array, candidates)
    if closest is None:
        return "no array of the weights file without an equal has its shape"
    return (
        f"the closest array of its shape in the weights file without an equal is "
        f"{closest.name}, and the largest difference between the two is "
        f"{format_number(closest.largest_difference)}"
    )


def _listing(heading: str, lines: Sequence[str]) -> str:
    """Put a heading over lines set in from it, or the word "none" after it without any."""
    if not lines:
        return f"{heading}: none\n"
    return f"{heading}:\n" + "".join(f"  {line}\n" for line in lines)


if __name__ == "__main__":
    sys.exit(main())

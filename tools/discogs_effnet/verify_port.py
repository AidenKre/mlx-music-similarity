"""Compare the MLX port of Discogs-EffNet with the programs it was ported from.

This is run by hand, in an environment that has the `verify` dependency group as well as
the package:

    uv run --group verify python tools/discogs_effnet/verify_port.py \
        --weights WEIGHTS.safetensors --onnx MODEL.onnx AUDIO [AUDIO ...]

It prints a report and saves a copy of it as a text file, in the folder given with
`--output` or else in a new temporary folder. The report says what it was made with and
which audio files it used, and then what each check found. The audio is only read: none of
it goes into the report.
"""

import argparse
import hashlib
import platform
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import essentia.standard as es
import mlx.core as mx
import onnx
from _report import (
    Check,
    Header,
    InputFile,
    ModelFile,
    closest_array,
    format_number,
    format_report,
    match_arrays,
)
from onnx import numpy_helper

from mlx_music_similarity._files import check_file
from mlx_music_similarity._mlx import flattened_parameters, load_safetensors
from mlx_music_similarity.audio._ffmpeg import find_ffmpeg
from mlx_music_similarity.errors import MissingDependencyError
from mlx_music_similarity.methods import DiscogsEffnet
from mlx_music_similarity.nn._efficientnet import EfficientNetB0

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
        ],
    )
    inputs = [_describe(path) for path in options.audio]
    # The report shows the checks in this order.
    checks = [_check_conversion(options.onnx, options.weights)]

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
        "--output",
        type=Path,
        help="the folder to save the report in (default: a new temporary folder)",
    )
    return parser


def _problems(options: argparse.Namespace) -> list[str]:
    """Say what is wrong with the files and the folder named in the arguments, if anything."""
    problems = []
    for path in [*options.audio, options.weights, options.onnx]:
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

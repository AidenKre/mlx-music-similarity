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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import essentia.standard as es
import mlx.core as mx
import numpy as np
import onnx
import onnxruntime as ort
from _report import (
    Check,
    Header,
    InputFile,
    ModelFile,
    PartComparison,
    RelativeError,
    closest_array,
    cosine_distances,
    format_number,
    format_parts,
    format_report,
    match_arrays,
    relative_error,
    statistics,
    worst_place,
)
from onnx import numpy_helper

from mlx_music_similarity._files import check_file
from mlx_music_similarity._mlx import flattened_parameters, load_safetensors, to_float, to_list
from mlx_music_similarity.audio._ffmpeg import decode, find_ffmpeg
from mlx_music_similarity.errors import AnalysisError, MissingDependencyError
from mlx_music_similarity.methods import DiscogsEffnet
from mlx_music_similarity.methods.discogs_effnet._weights import load_network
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
    checks = [
        _check_conversion(options.onnx, options.weights),
        *_check_network(options.onnx, options.weights, options.audio, method),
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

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
from collections.abc import Sequence
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import essentia.standard as es
from _report import Check, Header, InputFile, ModelFile, format_report

from mlx_music_similarity._files import check_file
from mlx_music_similarity.audio._ffmpeg import find_ffmpeg
from mlx_music_similarity.errors import MissingDependencyError
from mlx_music_similarity.methods import DiscogsEffnet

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
    # Each check adds itself here as it is made, and the report shows them in that order.
    checks: list[Check] = []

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


if __name__ == "__main__":
    sys.exit(main())

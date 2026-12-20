"""What the verification script measures a difference with, and how it lays out its report.

Nothing here needs the programs the port is compared with. The script gathers the values,
and these functions turn them into numbers and text, so they can be tested where only MLX is
installed. Every piece of text they give ends with a newline.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

import mlx.core as mx

from mlx_music_similarity._mlx import to_float

_TITLE = "Verification of the Discogs-EffNet port"

# How a number is printed when there is none to give.
_UNDEFINED = "undefined"

# What keeps one column of a table from the next.
_GAP = "  "


@dataclass(frozen=True)
class RelativeError:
    """How far an array is from a reference, as a share of the reference, in two norms.

    Both are `None` when they are undefined, which is when the reference is all zeros and
    the array is not: there is then nothing to take a share of.

    Attributes:
        euclidean: The size of the difference over the size of the reference, where the
            size of an array is the square root of the sum of the squares of its values.
            Every value takes part in it.
        maximum: The largest difference at any one place over the largest value of the
            reference, both without their signs. It shows the worst single value.
    """

    euclidean: float | None
    maximum: float | None


@dataclass(frozen=True)
class ModelFile:
    """A file of a model that the versions compared were run from.

    Attributes:
        role: What the file is to the script, such as "MLX weights".
        name: The name of the file, without its folder.
        sha256: The SHA-256 hash of the bytes of the file, as hexadecimal digits.
    """

    role: str
    name: str
    sha256: str


@dataclass(frozen=True)
class Header:
    """What a report was made with, so that the run can be made again.

    Attributes:
        made_at: When the report was made.
        python: The version of Python the script ran on.
        versions: The version of each library that took part, under the name to print for
            it. They are printed in the order they are given in.
        method_name: The name of the analysis method that was verified.
        method_version: The version of that method.
        ffmpeg: The version of the ffmpeg program on the system path, or `None` when there
            is none.
        files: The files of the models, in the order to print them in.
    """

    made_at: datetime
    python: str
    versions: Mapping[str, str]
    method_name: str
    method_version: int
    ffmpeg: str | None
    files: Sequence[ModelFile]


@dataclass(frozen=True)
class InputFile:
    """An audio file the versions were compared on.

    Attributes:
        name: The name of the file, without its folder.
        sha256: The SHA-256 hash of the bytes of the file, as hexadecimal digits.
        codec: How the audio is encoded in the file.
        sample_rate: How many samples a second the file holds for each channel.
        channels: How many channels the file has.
        duration: How long the audio is, in seconds.
    """

    name: str
    sha256: str
    codec: str
    sample_rate: int
    channels: int
    duration: float


@dataclass(frozen=True)
class Check:
    """One thing the script checked, as the report shows it.

    Attributes:
        name: The name of the check, which heads its section.
        quantity: What the key number measures, such as "relative error, Euclidean".
        number: The key number, the one that tells the most about how the check went: a
            whole number for a count and a fraction for anything else, or `None` when it is
            undefined.
        detail: The text of the section of the check, with a newline at its end.
    """

    name: str
    quantity: str
    number: float | int | None
    detail: str


def relative_error(values: mx.array, reference: mx.array) -> RelativeError:
    """Measure how far `values` is from `reference`, over all their values at once.

    Arrays that agree at every place have an error of 0, even when both are all zeros. When
    only the reference is all zeros, the error is undefined. This evaluates the arrays.

    Args:
        values: The floating-point array to judge.
        reference: The floating-point array it should be equal to, of the same shape.

    Raises:
        ValueError: If the two arrays have different shapes, or if they have no values.
    """
    if values.shape != reference.shape:
        raise ValueError(
            f"arrays of different shapes cannot be compared: the values have shape "
            f"{values.shape} and the reference has shape {reference.shape}"
        )
    if reference.size == 0:
        raise ValueError(
            f"arrays with no values cannot be compared: both have shape {values.shape}"
        )
    difference = values - reference
    largest_difference = to_float(mx.max(mx.abs(difference)))
    if largest_difference == 0.0:
        return RelativeError(euclidean=0.0, maximum=0.0)
    largest_reference = to_float(mx.max(mx.abs(reference)))
    if largest_reference == 0.0:
        return RelativeError(euclidean=None, maximum=None)
    maximum = largest_difference / largest_reference
    # Each array is brought to a largest value of 1 before its values are squared, so that
    # the squares of very small or very large values stay within float32.
    sizes = _size(difference / largest_difference) / _size(reference / largest_reference)
    return RelativeError(euclidean=maximum * to_float(sizes), maximum=maximum)


def format_number(number: float | int | None) -> str:
    """Give a key number as the report prints it.

    A whole number is printed as it is and a fraction with four significant digits and its
    power of ten. `None` is printed as the word "undefined".
    """
    if number is None:
        return _UNDEFINED
    if isinstance(number, int):
        return str(number)
    return f"{number:.3e}"


def format_header(header: Header) -> str:
    """Lay out what a report was made with, one line for each thing."""
    return _table(
        [
            ("made at", header.made_at.isoformat(sep=" ", timespec="seconds")),
            ("Python", header.python),
            *header.versions.items(),
            ("method", f"{header.method_name}, version {header.method_version}"),
            ("ffmpeg", "none found on the path" if header.ffmpeg is None else header.ffmpeg),
            *((file.role, f"{file.name}, SHA-256 {file.sha256}") for file in header.files),
        ]
    )


def format_inputs(inputs: Sequence[InputFile]) -> str:
    """Lay out the audio files as a table, one row for each under a row of headings."""
    return _table(
        [
            ("name", "SHA-256", "codec", "sample rate", "channels", "duration"),
            *(
                (
                    file.name,
                    file.sha256,
                    file.codec,
                    f"{file.sample_rate} Hz",
                    str(file.channels),
                    f"{file.duration:.3f} s",
                )
                for file in inputs
            ),
        ]
    )


def format_summary(checks: Sequence[Check]) -> str:
    """Give one line for each check: its name, what its key number measures, and the number.

    The lines are in the order of `checks`. When there is no check, one line says so.
    """
    if not checks:
        return "no check was recorded\n"
    return _table([(check.name, check.quantity, format_number(check.number)) for check in checks])


def format_report(header: Header, inputs: Sequence[InputFile], checks: Sequence[Check]) -> str:
    """Put a whole report together.

    Under its title the report has the header, the table of the inputs, the summary of the
    checks, and then the detail of each check in a section of its own, in the order of
    `checks`.
    """
    sections = [
        _section(_TITLE, "=", format_header(header)),
        _section("Inputs", "-", format_inputs(inputs)),
        _section("Summary", "-", format_summary(checks)),
        *(_section(check.name, "-", check.detail) for check in checks),
    ]
    return "\n".join(sections)


def _size(array: mx.array) -> mx.array:
    """Give the square root of the sum of the squares of every value of `array`."""
    return mx.sqrt(mx.sum(mx.square(array)))


def _table(rows: Sequence[Sequence[str]]) -> str:
    """Lay out rows of cells as lines, with every column as wide as its widest cell."""
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    return "".join(
        _GAP.join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        + "\n"
        for row in rows
    )


def _section(heading: str, rule: str, body: str) -> str:
    """Put a heading over `body`, underlined along its length with the character `rule`."""
    return f"{heading}\n{rule * len(heading)}\n{body}"

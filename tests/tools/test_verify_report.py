"""The parts of the script that verifies the Discogs-EffNet port which need no reference.

The script compares the port with other programs, which are not installed where the tests
run. What it measures a difference with, and how it lays out its report, need none of them:
the error between two arrays is worked out here for arrays small enough to check by hand,
and every piece of the report is made from values the test states, with no clock, no
installed library and no file.
"""

import re
from datetime import datetime, timedelta, timezone

import mlx.core as mx
import pytest

from tools.discogs_effnet._report import (
    Check,
    Header,
    InputFile,
    ModelFile,
    format_header,
    format_inputs,
    format_number,
    format_report,
    format_summary,
    relative_error,
)

# The errors are worked out in float32, whose rounding is finer than this for ratios of
# small whole numbers.
TOLERANCE = 1e-6

# A reference whose size is 5 and whose largest value, whatever its sign, is 4.
REFERENCE = [3.0, -4.0]
# It differs from the reference by [3, 0]: a difference of size 3, and of 3 at its largest.
# Value by value the worst error would be 3 / 3 = 1, which neither norm gives.
VALUES = [6.0, -4.0]

HEADER = Header(
    made_at=datetime(2026, 12, 1, 9, 30, 5, tzinfo=timezone(timedelta(hours=1))),
    python="3.14.1",
    versions={
        "Essentia": "2.1b6",
        "ONNX Runtime": "1.30.0",
        "ONNX": "1.20.0",
        "NumPy": "2.4.0",
        "MLX": "0.32.5",
        "mlx-music-similarity": "0.1.0",
    },
    method_name="discogs-effnet",
    method_version=1,
    ffmpeg="8.0",
    files=[
        ModelFile(role="MLX weights", name="weights.safetensors", sha256="ab" * 32),
        ModelFile(role="ONNX model", name="model.onnx", sha256="cd" * 32),
    ],
)

INPUTS = [
    InputFile(
        name="first.flac",
        sha256="12" * 32,
        codec="flac",
        sample_rate=44100,
        channels=2,
        duration=3.0,
    ),
    InputFile(
        name="the second one.mp3",
        sha256="34" * 32,
        codec="mp3float",
        sample_rate=48000,
        channels=1,
        duration=181.4567,
    ),
]

CHECKS = [
    Check(
        name="decoding",
        quantity="relative error, Euclidean",
        number=1.5e-05,
        detail="what the first check found\non two lines\n",
    ),
    Check(
        name="weight conversion",
        quantity="arrays left unused",
        number=0,
        detail="what the second check found\n",
    ),
    Check(
        name="front end",
        quantity="relative error, Euclidean",
        number=None,
        detail="what the third check found\n",
    ),
]


def cells(text: str) -> list[list[str]]:
    """Split each line of a table into its cells, which two spaces or more keep apart."""
    return [re.split(r" {2,}", line) for line in text.splitlines()]


# The error between two arrays.


def test_euclidean_error_is_the_size_of_the_difference_over_the_size_of_the_reference() -> None:
    error = relative_error(mx.array(VALUES), mx.array(REFERENCE))

    assert error.euclidean == pytest.approx(3 / 5, abs=TOLERANCE)


def test_maximum_error_is_the_largest_difference_over_the_largest_reference_value() -> None:
    error = relative_error(mx.array(VALUES), mx.array(REFERENCE))

    assert error.maximum == pytest.approx(3 / 4, abs=TOLERANCE)


def test_error_is_taken_over_every_axis_at_once() -> None:
    # The reference has size 5, since 1 + 4 + 4 + 16 = 25. The difference is 4 in one place.
    reference = mx.array([[1.0, 2.0], [2.0, 4.0]])
    values = mx.array([[1.0, 2.0], [2.0, 0.0]])

    error = relative_error(values, reference)

    assert error.euclidean == pytest.approx(4 / 5, abs=TOLERANCE)
    assert error.maximum == pytest.approx(4 / 4, abs=TOLERANCE)


def test_arrays_that_agree_have_no_error() -> None:
    error = relative_error(mx.array(REFERENCE), mx.array(REFERENCE))

    assert error.euclidean == 0.0
    assert error.maximum == 0.0


def test_values_too_small_to_square_in_float32_are_not_taken_for_zeros() -> None:
    # The squares of these are below the smallest float32. The reference has size 5e-30 and
    # the difference is 4e-30 in one place.
    reference = mx.array([3e-30, 4e-30])
    values = mx.array([3e-30, 0.0])

    error = relative_error(values, reference)

    assert error.euclidean == pytest.approx(4 / 5, abs=TOLERANCE)
    assert error.maximum == pytest.approx(4 / 4, abs=TOLERANCE)


def test_error_against_a_reference_of_zeros_is_undefined() -> None:
    error = relative_error(mx.array([1.0, -2.0]), mx.zeros((2,)))

    assert error.euclidean is None
    assert error.maximum is None


def test_zeros_against_a_reference_of_zeros_have_no_error() -> None:
    error = relative_error(mx.zeros((2, 3)), mx.zeros((2, 3)))

    assert error.euclidean == 0.0
    assert error.maximum == 0.0


def test_arrays_of_different_shapes_are_refused() -> None:
    # MLX would stretch the second to fit the first, and compare what neither version gave.
    with pytest.raises(ValueError, match=r"\(2, 3\).*\(3,\)"):
        relative_error(mx.zeros((2, 3)), mx.ones((3,)))


def test_arrays_with_no_values_are_refused() -> None:
    with pytest.raises(ValueError, match="no values"):
        relative_error(mx.zeros((0, 4)), mx.zeros((0, 4)))


# Numbers as the report prints them.


def test_fraction_is_printed_with_four_significant_digits_and_its_power_of_ten() -> None:
    assert format_number(0.000123456) == "1.235e-04"


def test_whole_number_is_printed_as_it_is() -> None:
    assert format_number(12) == "12"


def test_undefined_number_is_printed_as_the_word() -> None:
    assert format_number(None) == "undefined"


# The header.


def test_header_gives_what_the_report_was_made_with_one_line_each() -> None:
    assert format_header(HEADER) == (
        "made at               2026-12-01 09:30:05+01:00\n"
        "Python                3.14.1\n"
        "Essentia              2.1b6\n"
        "ONNX Runtime          1.30.0\n"
        "ONNX                  1.20.0\n"
        "NumPy                 2.4.0\n"
        "MLX                   0.32.5\n"
        "mlx-music-similarity  0.1.0\n"
        "method                discogs-effnet, version 1\n"
        "ffmpeg                8.0\n"
        f"MLX weights           weights.safetensors, SHA-256 {'ab' * 32}\n"
        f"ONNX model            model.onnx, SHA-256 {'cd' * 32}\n"
    )


def test_header_says_so_when_no_ffmpeg_was_found() -> None:
    header = Header(
        made_at=HEADER.made_at,
        python=HEADER.python,
        versions=HEADER.versions,
        method_name=HEADER.method_name,
        method_version=HEADER.method_version,
        ffmpeg=None,
        files=HEADER.files,
    )

    assert "ffmpeg                none found on the path\n" in format_header(header)


# The table of inputs.


def test_inputs_table_has_a_row_for_each_file_under_a_row_of_headings() -> None:
    assert cells(format_inputs(INPUTS)) == [
        ["name", "SHA-256", "codec", "sample rate", "channels", "duration"],
        ["first.flac", "12" * 32, "flac", "44100 Hz", "2", "3.000 s"],
        ["the second one.mp3", "34" * 32, "mp3float", "48000 Hz", "1", "181.457 s"],
    ]


def test_inputs_table_starts_each_column_at_the_same_place_in_every_row() -> None:
    headings, first, second = format_inputs(INPUTS).splitlines()

    assert headings.index("SHA-256") == first.index("12" * 32) == second.index("34" * 32)
    assert headings.index("duration") == first.index("3.000 s") == second.index("181.457 s")


# The summary.


def test_summary_has_a_line_for_each_check_with_its_name_and_its_key_number() -> None:
    assert format_summary(CHECKS) == (
        "decoding           relative error, Euclidean  1.500e-05\n"
        "weight conversion  arrays left unused         0\n"
        "front end          relative error, Euclidean  undefined\n"
    )


def test_summary_says_so_when_no_check_was_recorded() -> None:
    assert format_summary([]) == "no check was recorded\n"


# The whole report.


def test_report_starts_with_its_title_over_the_header() -> None:
    report = format_report(HEADER, INPUTS, CHECKS)

    assert report.startswith(
        "Verification of the Discogs-EffNet port\n"
        "=======================================\n" + format_header(HEADER)
    )


def test_report_has_the_header_then_the_inputs_then_the_summary() -> None:
    report = format_report(HEADER, INPUTS, CHECKS)

    header = report.index(format_header(HEADER))
    inputs = report.index("Inputs\n------\n" + format_inputs(INPUTS))
    summary = report.index("Summary\n-------\n" + format_summary(CHECKS))
    assert header < inputs < summary


def test_report_ends_with_the_detail_of_each_check_in_the_order_recorded() -> None:
    report = format_report(HEADER, INPUTS, CHECKS)

    assert report.endswith(
        format_summary(CHECKS) + "\n"
        "decoding\n"
        "--------\n"
        "what the first check found\n"
        "on two lines\n"
        "\n"
        "weight conversion\n"
        "-----------------\n"
        "what the second check found\n"
        "\n"
        "front end\n"
        "---------\n"
        "what the third check found\n"
    )


def test_report_with_no_check_ends_with_its_summary() -> None:
    report = format_report(HEADER, INPUTS, [])

    assert report.endswith("Summary\n-------\nno check was recorded\n")

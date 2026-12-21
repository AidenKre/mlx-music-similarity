"""The parts of the script that verifies the Discogs-EffNet port which need no reference.

The script compares the port with other programs, which are not installed where the tests
run. What it measures a difference with, how it pairs the arrays of two files, and how it
lays out its report, need none of them: the error between two arrays is worked out here for
arrays small enough to check by hand, arrays are paired that the test writes out, and every
piece of the report is made from values the test states, with no clock, no installed library
and no file.
"""

import math
import re
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import mlx.core as mx
import pytest

from tools.discogs_effnet._report import (
    BandComparison,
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
    Statistics,
    Tie,
    VectorComparison,
    Verdict,
    align_samples,
    closest_array,
    compare_bands,
    compare_rankings,
    compare_samples,
    cosine_distances,
    detect_offset,
    format_bands,
    format_forms,
    format_groups,
    format_header,
    format_inputs,
    format_number,
    format_parts,
    format_report,
    format_result,
    format_samples,
    format_spectrograms,
    format_summary,
    format_vectors,
    group_errors,
    match_arrays,
    nearest_first,
    nearest_recording,
    pairwise_cosine_distances,
    rank_correlation,
    relative_error,
    report_passes,
    shared_frames,
    source_of,
    statistics,
    worst_of,
    worst_place,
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

PARTS = [
    PartComparison(
        name="stem",
        shape=(2, 64, 48, 32),
        shapes_match=True,
        isolated=RelativeError(euclidean=1e-07, maximum=2e-07),
        cumulative=RelativeError(euclidean=3e-07, maximum=4e-07),
        reference=Statistics(mean=0.5, spread=1.5),
        port=Statistics(mean=-0.25, spread=2.5),
    ),
    PartComparison(
        name="block 0",
        shape=(2, 64, 48, 16),
        shapes_match=True,
        isolated=RelativeError(euclidean=5e-07, maximum=6e-07),
        cumulative=RelativeError(euclidean=7e-07, maximum=8e-07),
        reference=Statistics(mean=0.125, spread=3.5),
        port=Statistics(mean=0.375, spread=4.5),
    ),
]

# Two frames of two bands. In the first band the reference has size 5 and a largest value
# of 4, and in the second a size of the square root of 5 and a largest value of 2.
SPECTROGRAM_REFERENCE = [[3.0, 1.0], [-4.0, 2.0]]
# It differs from the reference by 3 in one frame of the first band and by 2 in one frame
# of the second.
SPECTROGRAM = [[6.0, 1.0], [-4.0, 0.0]]

BANDS = [
    BandComparison(
        band=0,
        error=RelativeError(euclidean=1e-07, maximum=2e-07),
        reference_mean=0.5,
        port_mean=0.25,
    ),
    BandComparison(
        band=1,
        error=RelativeError(euclidean=3e-07, maximum=4e-07),
        reference_mean=1.5,
        port_mean=2.5,
    ),
]

SPECTROGRAMS = [
    SpectrogramComparison(
        name="first.flac",
        reference_frames=189,
        port_frames=188,
        error=RelativeError(euclidean=1e-07, maximum=2e-07),
        largest_difference=5e-06,
    ),
    SpectrogramComparison(
        name="the second one.mp3",
        reference_frames=11340,
        port_frames=11342,
        error=RelativeError(euclidean=3e-07, maximum=4e-07),
        largest_difference=6e-06,
    ),
]

# The samples a reference makes of a file, four to a second. Their squares add up to 70, and
# the largest of them, whatever its sign, is 4. No two stretches of them are alike, so they
# fit a copy of themselves at one shift only.
SAMPLES = [1.0, -2.0, 3.0, -4.0, 2.0, -1.0, 4.0, -3.0, 1.0, -2.0, 2.0, -1.0]
SAMPLE_RATE = 4
# The same with one sample changed: the fourth, which is 2 more.
CHANGED = [1.0, -2.0, 3.0, -2.0, 2.0, -1.0, 4.0, -3.0, 1.0, -2.0, 2.0, -1.0]

SAMPLE_COMPARISONS = [
    SampleComparison(
        name="first.flac",
        reference_samples=48000,
        port_samples=48003,
        offset=3,
        compared=48000,
        error=RelativeError(euclidean=1e-03, maximum=2e-03),
        largest_difference=5e-04,
        largest_difference_at=1.5,
        reference_peak=0.5,
        port_peak=0.25,
        correlation_shortfall=6e-07,
    ),
    SampleComparison(
        name="the second one.mp3",
        reference_samples=2903307,
        port_samples=2903300,
        offset=-12,
        compared=2903295,
        error=RelativeError(euclidean=3e-03, maximum=4e-03),
        largest_difference=7e-04,
        largest_difference_at=181.25,
        reference_peak=1.0,
        port_peak=1.5,
        correlation_shortfall=8e-07,
    ),
]

ERROR_GROUPS = [
    ErrorGroup(name="codec flac", files=3, typical=1e-03, worst=2e-03, worst_file="first.flac"),
    ErrorGroup(
        name="codec mp3", files=12, typical=3e-03, worst=4e-03, worst_file="the second one.mp3"
    ),
]

# The vectors of two files, each with the file of another recording nearest to it. The first
# is 2e-06 from the reference where its neighbour is 0.5 away, which is a ratio of 4e-06, and
# the second 3e-06 where its neighbour is 0.25 away, a ratio of 1.2e-05.
VECTOR_COMPARISONS = [
    VectorComparison(
        name="first.flac",
        reference_patches=89,
        port_patches=89,
        distance=2e-06,
        same_samples_distance=1e-09,
        error=RelativeError(euclidean=1e-03, maximum=2e-03),
        nearest="the second one.mp3",
        nearest_distance=0.5,
    ),
    VectorComparison(
        name="the second one.mp3",
        reference_patches=2925,
        port_patches=2926,
        distance=3e-06,
        same_samples_distance=4e-09,
        error=RelativeError(euclidean=3e-03, maximum=4e-03),
        nearest="first.flac",
        nearest_distance=0.25,
    ),
]

FORM_COMPARISONS = [
    FormComparison(
        first="song__mono.flac",
        second="song__mono.mp3",
        differ_in="codec",
        reference_distance=1e-04,
        first_distance=2e-06,
        second_distance=3e-06,
    ),
    FormComparison(
        first="song__mono.flac",
        second="song__stereo at 48.mp3",
        differ_in="codec, sample rate, channels",
        reference_distance=4e-04,
        first_distance=2e-06,
        second_distance=5e-06,
    ),
]

# A check that is not judged, one that passes and one that fails for want of a number.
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
        limit=0,
    ),
    Check(
        name="front end",
        quantity="relative error, Euclidean",
        number=None,
        detail="what the third check found\n",
        limit=1e-05,
    ),
]

# What a report is told to say about its limits, before the lines of its summary.
ABOUT_LIMITS = "What a limit is,\nin two lines.\n"


def judged(number: float | int | None, limit: float | int | None) -> Check:
    """Give a check with this key number and this limit, or no limit for `None`."""
    return Check(name="a check", quantity="a quantity", number=number, detail="\n", limit=limit)


def cells(text: str) -> list[list[str]]:
    """Split each line of a table into its cells, which two spaces or more keep apart."""
    return [re.split(r" {2,}", line) for line in text.splitlines()]


def noise(count: int, seed: int = 0) -> mx.array:
    """Give `count` samples of noise, the same ones on every run and others for each seed."""
    return mx.random.normal((count,), key=mx.random.key(seed))


def tone(count: int, period: int) -> mx.array:
    """Give `count` samples of a steady tone that comes round again every `period` samples."""
    return mx.sin(mx.arange(count) * (2 * math.pi / period))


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


# Pairing the arrays of two files by what they hold.


def test_arrays_that_hold_the_same_are_paired_whatever_their_names() -> None:
    matching = match_arrays(
        {"a": mx.array([1.0, 2.0]), "b": mx.array([3.0])},
        {"x": mx.array([3.0]), "y": mx.array([1.0, 2.0])},
    )

    assert matching.pairs == {"a": "y", "b": "x"}
    assert matching.unmatched_originals == []
    assert matching.unmatched_copies == []


def test_original_with_no_equal_among_the_copies_is_left_unmatched() -> None:
    matching = match_arrays(
        {"a": mx.array([1.0, 2.0]), "b": mx.array([3.0])}, {"x": mx.array([1.0, 2.0])}
    )

    assert matching.pairs == {"a": "x"}
    assert matching.unmatched_originals == ["b"]


def test_copy_with_no_equal_among_the_originals_is_left_unmatched() -> None:
    matching = match_arrays(
        {"a": mx.array([1.0, 2.0])}, {"x": mx.array([3.0]), "y": mx.array([1.0, 2.0])}
    )

    assert matching.pairs == {"a": "y"}
    assert matching.unmatched_copies == ["x"]


def test_arrays_one_step_of_float32_apart_are_not_equal() -> None:
    # The float32 that comes next after 1 is 1 + 2**-23.
    matching = match_arrays({"a": mx.array([1.0])}, {"x": mx.array([1.0 + 2.0**-23])})

    assert matching.pairs == {}
    assert matching.unmatched_originals == ["a"]
    assert matching.unmatched_copies == ["x"]


def test_arrays_of_the_same_values_in_different_shapes_are_not_equal() -> None:
    matching = match_arrays({"a": mx.zeros((2, 3))}, {"x": mx.zeros((3, 2))})

    assert matching.pairs == {}


def test_arrays_of_the_same_bytes_in_different_element_types_are_not_equal() -> None:
    # A zero is the same four bytes as a 32-bit whole number and as a float32.
    matching = match_arrays(
        {"a": mx.zeros((2,), dtype=mx.int32)}, {"x": mx.zeros((2,), dtype=mx.float32)}
    )

    assert matching.pairs == {}


def test_zero_and_minus_zero_are_not_equal() -> None:
    # They compare as equal numbers, and are different bits.
    matching = match_arrays({"a": mx.array([0.0])}, {"x": mx.array([-0.0])})

    assert matching.pairs == {}


def test_value_that_is_not_a_number_is_equal_to_a_copy_of_itself() -> None:
    # As numbers the two compare as unequal, and they are the same bits.
    matching = match_arrays({"a": mx.array([float("nan")])}, {"x": mx.array([float("nan")])})

    assert matching.pairs == {"a": "x"}


def test_array_reordered_and_not_yet_evaluated_is_compared_in_its_new_order() -> None:
    # Turned over its diagonal, the original holds 1, 3, 2, 4 in that order.
    original = mx.array([[1.0, 2.0], [3.0, 4.0]]).T

    matching = match_arrays(
        {"a": original},
        {
            "as stored": mx.array([[1.0, 2.0], [3.0, 4.0]]),
            "turned": mx.array([[1.0, 3.0], [2.0, 4.0]]),
        },
    )

    assert matching.pairs == {"a": "turned"}


def test_equal_arrays_on_both_sides_are_paired_one_to_one_in_the_order_given() -> None:
    matching = match_arrays(
        {"b": mx.zeros((2,)), "a": mx.zeros((2,))}, {"y": mx.zeros((2,)), "x": mx.zeros((2,))}
    )

    assert matching.pairs == {"b": "y", "a": "x"}


def test_equal_arrays_that_could_be_paired_another_way_are_reported_as_a_tie() -> None:
    matching = match_arrays(
        {"b": mx.zeros((2,)), "a": mx.zeros((2,)), "c": mx.array([1.0])},
        {"y": mx.zeros((2,)), "z": mx.array([1.0]), "x": mx.zeros((2,))},
    )

    assert matching.ties == [Tie(originals=["b", "a"], copies=["y", "x"])]


def test_equal_arrays_beyond_those_of_the_other_side_are_left_unmatched() -> None:
    matching = match_arrays(
        {"a": mx.zeros((2,)), "b": mx.zeros((2,)), "c": mx.zeros((2,))}, {"x": mx.zeros((2,))}
    )

    assert matching.pairs == {"a": "x"}
    assert matching.unmatched_originals == ["b", "c"]
    assert matching.ties == [Tie(originals=["a", "b", "c"], copies=["x"])]


def test_equal_arrays_with_no_equal_on_the_other_side_are_not_a_tie() -> None:
    matching = match_arrays(
        {"a": mx.zeros((2,)), "b": mx.zeros((2,))}, {"x": mx.ones((2,)), "y": mx.ones((2,))}
    )

    assert matching.ties == []
    assert matching.unmatched_originals == ["a", "b"]
    assert matching.unmatched_copies == ["x", "y"]


def test_unmatched_arrays_are_named_in_the_order_given() -> None:
    matching = match_arrays(
        {"c": mx.array([3.0]), "a": mx.array([1.0]), "b": mx.array([2.0])},
        {"z": mx.array([6.0]), "x": mx.array([4.0]), "y": mx.array([5.0])},
    )

    assert matching.unmatched_originals == ["c", "a", "b"]
    assert matching.unmatched_copies == ["z", "x", "y"]


# The array that comes closest to one that has no equal.


def test_closest_array_is_the_candidate_that_differs_least_at_its_worst_place() -> None:
    # The first differs by 2 in one place, and the second by half in every place.
    closest = closest_array(
        mx.array([1.0, 2.0]), {"far": mx.array([1.0, 4.0]), "near": mx.array([1.5, 2.5])}
    )

    assert closest is not None
    assert closest.name == "near"


def test_closest_array_comes_with_its_largest_difference_without_its_sign() -> None:
    closest = closest_array(mx.array([1.0, 2.0, 3.0]), {"only": mx.array([1.5, 0.0, 3.25])})

    assert closest is not None
    assert closest.largest_difference == pytest.approx(2.0, abs=TOLERANCE)


def test_candidate_of_another_shape_is_passed_over_however_close_its_values() -> None:
    closest = closest_array(
        mx.array([[1.0, 2.0]]), {"flat": mx.array([1.0, 2.0]), "shaped": mx.array([[5.0, 6.0]])}
    )

    assert closest is not None
    assert closest.name == "shaped"


def test_there_is_no_closest_array_when_no_candidate_has_the_shape() -> None:
    assert closest_array(mx.array([1.0, 2.0]), {"longer": mx.array([1.0, 2.0, 3.0])}) is None


def test_first_candidate_given_is_the_closest_among_those_equally_close() -> None:
    closest = closest_array(
        mx.array([1.0, 2.0]), {"above": mx.array([1.0, 2.5]), "below": mx.array([1.0, 1.5])}
    )

    assert closest is not None
    assert closest.name == "above"


# The place where two arrays differ most.


def test_worst_place_is_where_the_two_arrays_differ_most() -> None:
    values = mx.array([1.0, 2.5, 3.0, 4.25])
    reference = mx.array([1.0, 2.0, 3.0, 4.0])

    assert worst_place(values, reference) == (1,)


def test_worst_place_has_a_position_along_every_axis() -> None:
    reference = mx.zeros((2, 3, 4))
    # The one value that differs is the last but two of the 24: the second of the first
    # axis, the third of the second and the second of the last, counting each from 1.
    values = (mx.arange(24) == 21).astype(mx.float32).reshape(2, 3, 4)

    assert worst_place(values, reference) == (1, 2, 1)


def test_worst_place_goes_by_the_difference_without_its_sign() -> None:
    values = mx.array([[1.0, 2.0], [-3.0, 0.5]])
    reference = mx.zeros((2, 2))

    assert worst_place(values, reference) == (1, 0)


def test_worst_place_is_the_first_of_the_places_that_differ_equally() -> None:
    # The places are taken a row at a time, so (0, 2) comes before (1, 0).
    values = mx.array([[0.0, 0.0, 2.0], [2.0, 0.0, 2.0]])
    reference = mx.zeros((2, 3))

    assert worst_place(values, reference) == (0, 2)


def test_worst_place_of_arrays_of_different_shapes_is_refused() -> None:
    with pytest.raises(ValueError, match=r"\(2, 3\).*\(3,\)"):
        worst_place(mx.zeros((2, 3)), mx.ones((3,)))


# The mean and the spread of an array.


def test_mean_is_taken_over_every_value_of_the_array() -> None:
    assert statistics(mx.array([[1.0, 2.0], [3.0, 6.0]])).mean == pytest.approx(3.0, abs=TOLERANCE)


def test_spread_is_the_standard_deviation_of_every_value_of_the_array() -> None:
    # The values are 1.5 and 0.5 away from their mean of 2.5, twice each, and the mean of
    # the squares of those is 1.25.
    spread = statistics(mx.array([[1.0, 2.0], [3.0, 4.0]])).spread

    assert spread == pytest.approx(math.sqrt(1.25), abs=TOLERANCE)


def test_values_that_are_all_the_same_have_no_spread() -> None:
    assert statistics(mx.full((2, 3), 7.0)).spread == pytest.approx(0.0, abs=TOLERANCE)


# The frames two spectrograms both have.


def test_frames_the_port_has_beyond_those_of_the_reference_are_left_out() -> None:
    values = mx.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    reference = mx.array([[7.0, 8.0], [9.0, 10.0]])

    kept, kept_reference = shared_frames(values, reference)

    assert kept.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert kept_reference.tolist() == [[7.0, 8.0], [9.0, 10.0]]


def test_frames_the_reference_has_beyond_those_of_the_port_are_left_out() -> None:
    values = mx.array([[1.0, 2.0]])
    reference = mx.array([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])

    kept, kept_reference = shared_frames(values, reference)

    assert kept.tolist() == [[1.0, 2.0]]
    assert kept_reference.tolist() == [[7.0, 8.0]]


def test_spectrograms_of_as_many_frames_are_kept_whole() -> None:
    kept, kept_reference = shared_frames(mx.array(SPECTROGRAM), mx.array(SPECTROGRAM_REFERENCE))

    assert kept.tolist() == SPECTROGRAM
    assert kept_reference.tolist() == SPECTROGRAM_REFERENCE


def test_spectrogram_without_a_frame_leaves_none_to_share() -> None:
    kept, kept_reference = shared_frames(mx.zeros((0, 2)), mx.array(SPECTROGRAM_REFERENCE))

    assert kept.shape == (0, 2)
    assert kept_reference.shape == (0, 2)


def test_spectrograms_of_different_numbers_of_bands_are_refused() -> None:
    with pytest.raises(ValueError, match=r"\(4, 3\).*\(4, 2\)"):
        shared_frames(mx.zeros((4, 3)), mx.zeros((4, 2)))


def test_arrays_that_are_not_frames_of_bands_are_refused() -> None:
    with pytest.raises(ValueError, match=r"\(6,\).*\(6,\)"):
        shared_frames(mx.zeros((6,)), mx.zeros((6,)))


# The bands of a spectrogram, one at a time.


def test_band_has_the_error_of_its_own_values_over_every_frame() -> None:
    first, second = compare_bands(mx.array(SPECTROGRAM), mx.array(SPECTROGRAM_REFERENCE))

    assert first.error.euclidean == pytest.approx(3 / 5, abs=TOLERANCE)
    assert first.error.maximum == pytest.approx(3 / 4, abs=TOLERANCE)
    assert second.error.euclidean == pytest.approx(2 / math.sqrt(5), abs=TOLERANCE)
    assert second.error.maximum == pytest.approx(2 / 2, abs=TOLERANCE)


def test_band_comes_with_the_mean_of_the_reference_in_it() -> None:
    first, second = compare_bands(mx.array(SPECTROGRAM), mx.array(SPECTROGRAM_REFERENCE))

    assert first.reference_mean == pytest.approx(-0.5, abs=TOLERANCE)
    assert second.reference_mean == pytest.approx(1.5, abs=TOLERANCE)


def test_band_comes_with_the_mean_of_the_port_in_it() -> None:
    first, second = compare_bands(mx.array(SPECTROGRAM), mx.array(SPECTROGRAM_REFERENCE))

    assert first.port_mean == pytest.approx(1.0, abs=TOLERANCE)
    assert second.port_mean == pytest.approx(0.5, abs=TOLERANCE)


def test_bands_are_numbered_from_zero_in_their_order() -> None:
    bands = compare_bands(mx.zeros((2, 3)), mx.zeros((2, 3)))

    assert [band.band for band in bands] == [0, 1, 2]


def test_band_the_reference_has_only_zeros_in_has_an_undefined_error_by_itself() -> None:
    # Taken over the whole spectrogram, the error would be defined.
    values = mx.array([[1.0, 5.0], [2.0, 5.0]])
    reference = mx.array([[0.0, 5.0], [0.0, 5.0]])

    silent, sounding = compare_bands(values, reference)

    assert silent.error == RelativeError(euclidean=None, maximum=None)
    assert sounding.error == RelativeError(euclidean=0.0, maximum=0.0)


def test_bands_of_spectrograms_of_different_shapes_are_refused() -> None:
    with pytest.raises(ValueError, match=r"\(3, 2\).*\(2, 2\)"):
        compare_bands(mx.zeros((3, 2)), mx.zeros((2, 2)))


# How far apart the directions of two rows are.


def test_cosine_distance_of_rows_in_the_same_direction_is_zero() -> None:
    distances = cosine_distances(mx.array([[3.0, 4.0]]), mx.array([[6.0, 8.0]]))

    assert distances.tolist() == pytest.approx([0.0], abs=TOLERANCE)


def test_cosine_distance_of_rows_at_right_angles_is_one() -> None:
    distances = cosine_distances(mx.array([[3.0, 4.0]]), mx.array([[-4.0, 3.0]]))

    assert distances.tolist() == pytest.approx([1.0], abs=TOLERANCE)


def test_cosine_distance_of_rows_in_opposite_directions_is_two() -> None:
    distances = cosine_distances(mx.array([[3.0, 4.0]]), mx.array([[-3.0, -4.0]]))

    assert distances.tolist() == pytest.approx([2.0], abs=TOLERANCE)


def test_cosine_distance_is_given_for_each_row_with_its_row_of_the_reference() -> None:
    values = mx.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    reference = mx.array([[2.0, 0.0], [0.0, 2.0], [-2.0, 0.0]])

    distances = cosine_distances(values, reference)

    assert distances.tolist() == pytest.approx([0.0, 1.0, 2.0], abs=TOLERANCE)


def test_cosine_distance_of_rows_that_nearly_agree_is_not_lost_to_rounding() -> None:
    # The cosine of the angle between these is 1 / sqrt(1 + 1e-8), which is 5e-9 below 1.
    # That is less than the step of float32 at 1, so one less the cosine, worked out in
    # float32, would be 0 or a whole step.
    distances = cosine_distances(mx.array([[1.0, 1e-4]]), mx.array([[1.0, 0.0]]))

    assert distances.tolist() == pytest.approx([5e-9], rel=1e-3)


def test_cosine_distance_of_a_row_of_zeros_is_not_a_number() -> None:
    distances = cosine_distances(mx.array([[0.0, 0.0]]), mx.array([[1.0, 0.0]]))

    assert distances.tolist() == pytest.approx([math.nan], nan_ok=True)


def test_cosine_distances_of_arrays_of_different_shapes_are_refused() -> None:
    with pytest.raises(ValueError, match=r"\(2, 3\).*\(3,\)"):
        cosine_distances(mx.zeros((2, 3)), mx.ones((3,)))


# How far apart the directions of every two rows are.


def test_pairwise_cosine_distances_have_a_value_for_every_two_rows() -> None:
    rows = mx.array([[1.0, 0.0], [0.0, 2.0], [-3.0, 0.0]])

    distances = pairwise_cosine_distances(rows)

    assert distances.shape == (3, 3)
    assert distances.flatten().tolist() == pytest.approx(
        [0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0], abs=TOLERANCE
    )


def test_pairwise_cosine_distance_of_rows_that_nearly_agree_is_not_lost_to_rounding() -> None:
    # As for two rows above: the cosine is 5e-9 below 1, less than the step of float32 at 1.
    distances = pairwise_cosine_distances(mx.array([[1.0, 1e-4], [1.0, 0.0]]))

    assert distances[0, 1].item() == pytest.approx(5e-9, rel=1e-3)
    assert distances[1, 0].item() == pytest.approx(5e-9, rel=1e-3)


def test_pairwise_cosine_distances_of_an_array_that_is_not_rows_are_refused() -> None:
    with pytest.raises(ValueError, match=r"\(2, 3, 4\)"):
        pairwise_cosine_distances(mx.zeros((2, 3, 4)))


# The recording a file is a form of.


def test_source_of_a_file_is_its_name_up_to_the_double_underscore() -> None:
    assert source_of("jazz__stereo_48000.mp3") == "jazz"


def test_source_of_a_file_ends_at_the_first_double_underscore_of_its_name() -> None:
    assert source_of("jazz__live__mono.flac") == "jazz"


def test_single_underscore_does_not_end_the_source_of_a_file() -> None:
    assert source_of("slow_jazz__mono_44100.flac") == "slow_jazz"


def test_file_named_without_a_double_underscore_is_its_own_source() -> None:
    assert source_of("jazz_mono.flac") == "jazz_mono.flac"


# Places put in order, the nearest first.


def test_places_are_put_in_order_from_the_nearest_to_the_furthest() -> None:
    assert nearest_first([0.5, 0.1, 0.9, 0.3], [0, 1, 2, 3]) == [1, 3, 0, 2]


def test_only_the_places_asked_for_are_put_in_order() -> None:
    assert nearest_first([0.5, 0.1, 0.9, 0.3], [2, 0, 3]) == [3, 0, 2]


def test_places_that_are_equally_near_stay_in_the_order_they_were_given_in() -> None:
    assert nearest_first([0.5, 0.1, 0.5, 0.5], [3, 0, 1, 2]) == [1, 3, 0, 2]


def test_no_place_asked_for_gives_no_place_in_order() -> None:
    assert nearest_first([0.5, 0.1], []) == []


# How far two lists of numbers put their places in the same order.


def test_rank_correlation_of_lists_in_the_same_order_is_one() -> None:
    assert rank_correlation([0.1, 0.2, 0.9], [10.0, 20.0, 21.0]) == pytest.approx(1.0)


def test_rank_correlation_of_lists_in_opposite_orders_is_minus_one() -> None:
    assert rank_correlation([0.1, 0.2, 0.9], [3.0, 2.0, 1.0]) == pytest.approx(-1.0)


def test_rank_correlation_is_the_pairs_in_the_same_order_less_the_others_over_all_pairs() -> None:
    # Of the three pairs of places, the first and second, and the first and third, are in
    # the same order in both lists, and the second and third are not: (2 - 1) / 3.
    assert rank_correlation([1.0, 2.0, 3.0], [1.0, 3.0, 2.0]) == pytest.approx(1 / 3)


def test_pair_that_is_level_in_one_list_counts_for_neither_side() -> None:
    # The first and second are level in the values. The other two pairs are in the same
    # order in both lists: (2 - 0) / 3.
    assert rank_correlation([1.0, 1.0, 2.0], [1.0, 2.0, 3.0]) == pytest.approx(2 / 3)


def test_rank_correlation_of_fewer_than_two_numbers_is_undefined() -> None:
    assert rank_correlation([1.0], [2.0]) is None
    assert rank_correlation([], []) is None


def test_rank_correlation_of_lists_of_different_lengths_is_refused() -> None:
    with pytest.raises(ValueError, match=r"3.*2"):
        rank_correlation([1.0, 2.0, 3.0], [1.0, 2.0])


# The order of the other files about one file, under two versions.


def test_ranking_has_the_same_nearest_file_when_both_versions_have_one_file_nearest() -> None:
    # About the file at place 0, both versions have the file at place 2 nearest.
    ranking = compare_rankings([0.0, 0.5, 0.2, 0.9], [0.0, 0.3, 0.1, 0.2], place=0)

    assert ranking.same_nearest


def test_ranking_has_another_nearest_file_when_the_versions_have_different_files_nearest() -> None:
    ranking = compare_rankings([0.0, 0.5, 0.2, 0.9], [0.0, 0.1, 0.3, 0.2], place=0)

    assert not ranking.same_nearest


def test_file_itself_takes_no_part_in_the_ranking_about_it() -> None:
    # The file is at place 1. Going by the numbers alone it would be the nearest in one
    # version and the furthest in the other.
    ranking = compare_rankings([0.5, 0.0, 0.2, 0.9], [0.3, 7.0, 0.1, 0.4], place=1)

    assert ranking.same_nearest
    assert ranking.same_first_three
    assert ranking.correlation == pytest.approx(1.0)


def test_first_three_are_the_same_when_they_are_the_same_files_in_the_same_order() -> None:
    # About place 0 the order is 2, 1, 4, 3, 5 in one version and 2, 1, 4, 5, 3 in the
    # other: the versions part ways after the third.
    ranking = compare_rankings(
        [0.0, 0.2, 0.1, 0.9, 0.3, 0.95], [0.0, 0.2, 0.1, 0.95, 0.3, 0.9], place=0
    )

    assert ranking.same_first_three


def test_first_three_are_not_the_same_when_two_of_them_change_places() -> None:
    # The nearest is the file at place 2 in both, and the second and third change places.
    ranking = compare_rankings([0.0, 0.2, 0.1, 0.3], [0.0, 0.3, 0.1, 0.2], place=0)

    assert ranking.same_nearest
    assert not ranking.same_first_three


def test_ranking_comes_with_the_rank_correlation_of_the_other_files() -> None:
    # The other files are at places 1, 2 and 3. One of their three pairs is in another
    # order in the second version.
    ranking = compare_rankings([0.0, 0.1, 0.2, 0.3], [0.0, 0.1, 0.3, 0.2], place=0)

    assert ranking.correlation == pytest.approx(1 / 3)


def test_ranking_about_the_only_file_has_nothing_that_differs_and_no_correlation() -> None:
    ranking = compare_rankings([0.0], [0.0], place=0)

    assert ranking.same_nearest
    assert ranking.same_first_three
    assert ranking.correlation is None


def test_rankings_of_different_numbers_of_files_are_refused() -> None:
    with pytest.raises(ValueError, match=r"3.*2"):
        compare_rankings([0.0, 0.1, 0.2], [0.0, 0.1], place=0)


# The recording nearest to a file.


def test_nearest_recording_is_that_of_the_nearest_file_of_another_recording() -> None:
    names = ["jazz__mono.flac", "piano__mono.flac", "choir__mono.flac"]

    assert nearest_recording([0.0, 0.5, 0.2], names, place=0) == "choir"


def test_other_forms_of_the_recording_of_a_file_are_passed_over_however_near() -> None:
    names = ["jazz__mono.flac", "jazz__stereo.mp3", "piano__mono.flac", "choir__mono.flac"]

    assert nearest_recording([0.0, 0.001, 0.5, 0.2], names, place=0) == "choir"


def test_nearest_recording_is_the_same_whichever_form_of_it_is_nearest() -> None:
    names = ["jazz__mono.flac", "piano__mono.flac", "piano__stereo.mp3", "choir__mono.flac"]

    assert nearest_recording([0.0, 0.2, 0.3, 0.9], names, place=0) == "piano"
    assert nearest_recording([0.0, 0.3, 0.2, 0.9], names, place=0) == "piano"


def test_file_takes_no_part_in_finding_the_recording_nearest_to_it_whatever_its_number() -> None:
    names = ["jazz__mono.flac", "piano__mono.flac", "choir__mono.flac"]

    assert nearest_recording([0.5, 7.0, 0.2], names, place=1) == "choir"


def test_file_with_no_file_of_another_recording_has_no_nearest_recording() -> None:
    names = ["jazz__mono.flac", "jazz__stereo.mp3"]

    assert nearest_recording([0.0, 0.1], names, place=0) is None


def test_nearest_recording_of_as_many_distances_as_names_only() -> None:
    with pytest.raises(ValueError, match=r"3.*2"):
        nearest_recording([0.0, 0.1, 0.2], ["jazz__mono.flac", "piano__mono.flac"], place=0)


# The largest of some numbers, for a check to be judged by.


def test_worst_of_some_numbers_is_the_largest_with_the_name_it_is_under() -> None:
    assert worst_of({"a.flac": 1e-03, "b.flac": 3e-03, "c.flac": 2e-03}) == (3e-03, "b.flac")


def test_first_name_given_has_the_worst_among_equal_numbers() -> None:
    assert worst_of({"a.flac": 0.0, "b.flac": 0.0}) == (0.0, "a.flac")


def test_missing_number_leaves_no_worst_and_is_named() -> None:
    worst = worst_of({"a.flac": 1e-03, "b.flac": None, "c.flac": None})

    assert worst == (None, "b.flac has none")


@pytest.mark.parametrize("place", [0, 1, 2])
def test_number_that_is_not_a_number_leaves_no_worst_wherever_it_stands(place: int) -> None:
    # Taken as it comes, the largest of numbers skips one that is not a number or stops at
    # it, going by where it stands among them.
    numbers = [1e-03, 3e-03, 2e-03]
    numbers[place] = math.nan

    worst = worst_of(dict(zip(["a.flac", "b.flac", "c.flac"], numbers, strict=True)))

    assert worst == (None, f"{'abc'[place]}.flac has none")


def test_no_numbers_have_no_worst() -> None:
    assert worst_of({}) == (None, "there is none")


# The verdict of a check.


def test_check_without_a_limit_is_not_judged() -> None:
    assert judged(1.5e-05, None).verdict is Verdict.NOT_JUDGED


def test_check_without_a_limit_is_not_judged_for_want_of_a_number_either() -> None:
    assert judged(None, None).verdict is Verdict.NOT_JUDGED


def test_check_whose_number_is_below_its_limit_passes() -> None:
    assert judged(6e-07, 1e-05).verdict is Verdict.PASSES


def test_check_whose_number_is_its_limit_passes() -> None:
    assert judged(0, 0).verdict is Verdict.PASSES


def test_check_whose_number_is_above_its_limit_fails() -> None:
    assert judged(1, 0).verdict is Verdict.FAILS
    assert judged(1.1e-05, 1e-05).verdict is Verdict.FAILS


def test_judged_check_without_a_number_fails() -> None:
    assert judged(None, 1e-05).verdict is Verdict.FAILS


def test_judged_check_whose_number_is_not_a_number_fails() -> None:
    assert judged(math.nan, 1e-05).verdict is Verdict.FAILS


# Whether a whole report passes.


def test_report_passes_when_no_judged_check_fails() -> None:
    assert report_passes([judged(6e-07, 1e-05), judged(0, 0), judged(1.5e-01, None)]) is True


def test_report_does_not_pass_when_one_judged_check_fails() -> None:
    assert report_passes([judged(6e-07, 1e-05), judged(1, 0), judged(1.5e-01, None)]) is False


def test_report_does_not_pass_when_a_judged_check_has_no_number() -> None:
    assert report_passes([judged(6e-07, 1e-05), judged(None, 0)]) is False


def test_report_with_no_judged_check_passes() -> None:
    assert report_passes([judged(1.5e-01, None), judged(None, None)]) is True
    assert report_passes([]) is True


# The vectors of one file, set against how far the nearest other recording is.


def test_ratio_is_the_distance_from_the_reference_over_that_to_the_nearest_recording() -> None:
    first, second = VECTOR_COMPARISONS

    assert first.ratio == pytest.approx(2e-06 / 0.5)
    assert second.ratio == pytest.approx(3e-06 / 0.25)


def test_file_with_no_other_recording_has_no_ratio() -> None:
    alone = replace(VECTOR_COMPARISONS[0], nearest=None, nearest_distance=None)

    assert alone.ratio is None


def test_ratio_is_undefined_when_the_nearest_other_recording_is_no_distance_away() -> None:
    on_top = replace(VECTOR_COMPARISONS[0], nearest_distance=0.0)

    assert on_top.ratio is None


# The offset between two copies of a signal.


def test_offset_of_a_copy_that_has_the_signal_later_is_the_shift_as_a_positive_number() -> None:
    signal = noise(20000)

    # Sample n of the reference is sample n + 300 of the values.
    offset = detect_offset(signal, signal[300:], max_shift=512, stretch=4096)

    assert offset == 300


def test_offset_of_a_copy_that_has_the_signal_earlier_is_the_shift_as_a_negative_number() -> None:
    signal = noise(20000)

    # Sample n of the reference is sample n - 300 of the values.
    offset = detect_offset(signal[300:], signal, max_shift=512, stretch=4096)

    assert offset == -300


def test_offset_of_identical_signals_is_zero() -> None:
    signal = noise(20000)

    assert detect_offset(signal, signal, max_shift=512, stretch=4096) == 0


@pytest.mark.parametrize("shift", [512, -512])
def test_offset_as_large_as_the_largest_shift_looked_for_is_found(shift: int) -> None:
    signal = noise(20000)
    values, reference = (signal, signal[shift:]) if shift > 0 else (signal[-shift:], signal)

    assert detect_offset(values, reference, max_shift=512, stretch=4096) == shift


def test_offset_is_found_between_copies_that_differ_by_a_gain_and_a_little_noise() -> None:
    # Two decoders give copies like these: one a little louder, and neither quite the other.
    signal = noise(20000)
    values = 1.05 * signal + 0.05 * noise(20000, seed=1)

    assert detect_offset(values, signal[300:], max_shift=512, stretch=4096) == 300


def test_offset_is_found_in_signals_of_over_a_million_samples() -> None:
    signal = noise(1_200_000)
    values = 0.95 * signal + 0.05 * noise(1_200_000, seed=1)

    assert detect_offset(values[250:], signal, max_shift=1024, stretch=65536) == -250


def test_offset_is_read_from_a_stretch_in_the_middle_and_nothing_outside_it() -> None:
    # A stretch of 1000 samples about the middle is slid 400 samples either way, which keeps
    # it well within the 4000 samples in which the two signals are copies of each other.
    # Outside those they have nothing to do with each other.
    signal = noise(10000)
    inside = (mx.arange(10000) >= 3000) & (mx.arange(10000) < 7000)
    values = mx.where(inside, signal, noise(10000, seed=1))
    reference = mx.where(inside, signal, noise(10000, seed=2))

    assert detect_offset(values[40:], reference, max_shift=400, stretch=1000) == -40


def test_offset_of_signals_of_different_lengths_is_read_from_the_middle_of_the_shorter() -> None:
    signal = noise(20000)

    # The reference stops 8000 samples before the values do.
    offset = detect_offset(signal, signal[300:12300], max_shift=512, stretch=4096)

    assert offset == 300


def test_offset_of_a_signal_that_repeats_is_the_shift_nearest_zero_that_fits() -> None:
    # A tone that comes round every 100 samples fits itself as well 30 samples on as 70
    # samples back, or 130 on, and so on.
    signal = tone(20000, period=100)

    assert detect_offset(signal, signal[30:], max_shift=512, stretch=4096) == 30


def test_offset_of_identical_signals_that_repeat_is_zero() -> None:
    signal = tone(20000, period=100)

    assert detect_offset(signal, signal, max_shift=512, stretch=4096) == 0


def test_offset_between_shifts_that_fit_alike_either_way_is_the_positive_one() -> None:
    # Half a turn on and half a turn back are the same for a tone.
    signal = tone(20000, period=100)

    assert detect_offset(signal, signal[50:], max_shift=512, stretch=4096) == 50


def test_signals_too_short_to_slide_a_stretch_over_have_no_offset() -> None:
    # With 512 samples either side there are 1025 shifts to try, and a stretch has to hold
    # at least as many samples: 2049 samples in all, which is one more than these have.
    signal = noise(2048)

    assert detect_offset(signal, signal, max_shift=512, stretch=4096) is None


def test_shortest_signals_a_stretch_can_be_slid_over_have_an_offset() -> None:
    signal = noise(2049)

    assert detect_offset(signal, signal, max_shift=512, stretch=4096) == 0


def test_silent_reference_has_no_offset() -> None:
    assert detect_offset(noise(20000), mx.zeros((20000,)), max_shift=512, stretch=4096) is None


def test_silent_values_have_no_offset() -> None:
    assert detect_offset(mx.zeros((20000,)), noise(20000), max_shift=512, stretch=4096) is None


def test_values_that_are_silent_at_some_of_the_shifts_are_fitted_at_the_others() -> None:
    # The stretch is the 4001 samples from 7999 on. Laid 2000 samples back, and 1999, it
    # has nothing but the silence the values start with against it.
    signal = noise(20000)
    values = mx.where(mx.arange(20000) < 10001, 0.0, signal)

    assert detect_offset(values, signal, max_shift=2000, stretch=4001) == 0


def test_offset_of_signals_that_are_not_one_dimensional_is_refused() -> None:
    with pytest.raises(ValueError, match=r"\(2, 8\).*\(16,\)"):
        detect_offset(mx.zeros((2, 8)), mx.zeros((16,)), max_shift=1, stretch=4)


def test_stretch_with_fewer_samples_than_there_are_shifts_to_try_is_refused() -> None:
    with pytest.raises(ValueError, match=r"1024.*1025"):
        detect_offset(noise(20000), noise(20000), max_shift=512, stretch=1024)


def test_largest_shift_below_zero_is_refused() -> None:
    with pytest.raises(ValueError, match="-1"):
        detect_offset(noise(20000), noise(20000), max_shift=-1, stretch=4096)


# The samples two versions both have, once one is moved by the offset.


def test_values_that_come_later_lose_their_first_samples_to_the_offset() -> None:
    values = mx.array([9.0, 8.0, 1.0, 2.0, 3.0])
    reference = mx.array([1.0, 2.0, 3.0])

    kept, kept_reference = align_samples(values, reference, 2)

    assert kept.tolist() == [1.0, 2.0, 3.0]
    assert kept_reference.tolist() == [1.0, 2.0, 3.0]


def test_values_that_come_earlier_cost_the_reference_its_first_samples() -> None:
    values = mx.array([3.0, 4.0, 5.0])
    reference = mx.array([1.0, 2.0, 3.0, 4.0, 5.0])

    kept, kept_reference = align_samples(values, reference, -2)

    assert kept.tolist() == [3.0, 4.0, 5.0]
    assert kept_reference.tolist() == [3.0, 4.0, 5.0]


def test_samples_past_the_end_of_the_other_version_are_left_out() -> None:
    values = mx.array([9.0, 1.0, 2.0, 3.0, 4.0])
    reference = mx.array([1.0, 2.0])

    kept, kept_reference = align_samples(values, reference, 1)

    assert kept.tolist() == [1.0, 2.0]
    assert kept_reference.tolist() == [1.0, 2.0]


def test_samples_with_no_offset_are_paired_from_the_first() -> None:
    kept, kept_reference = align_samples(mx.array([1.0, 2.0, 3.0]), mx.array([4.0, 5.0]), 0)

    assert kept.tolist() == [1.0, 2.0]
    assert kept_reference.tolist() == [4.0, 5.0]


def test_offset_past_the_end_of_the_values_leaves_no_sample_to_share() -> None:
    kept, kept_reference = align_samples(mx.array([1.0, 2.0]), mx.array([1.0, 2.0]), 5)

    assert kept.shape == (0,)
    assert kept_reference.shape == (0,)


# The samples of one file, compared.


def test_sample_comparison_gives_how_many_samples_each_version_has() -> None:
    comparison = compare_samples(
        "a.flac",
        mx.array([9.0, *SAMPLES]),
        mx.array(SAMPLES),
        sample_rate=SAMPLE_RATE,
        max_shift=1,
        stretch=8,
    )

    assert comparison.name == "a.flac"
    assert comparison.reference_samples == 12
    assert comparison.port_samples == 13


def test_sample_comparison_gives_the_offset_and_how_many_samples_it_leaves_to_compare() -> None:
    comparison = compare_samples(
        "a.flac",
        mx.array([9.0, *SAMPLES]),
        mx.array(SAMPLES),
        sample_rate=SAMPLE_RATE,
        max_shift=1,
        stretch=8,
    )

    assert comparison.offset == 1
    assert comparison.compared == 12


def test_copy_that_is_only_shifted_has_no_error_once_aligned() -> None:
    comparison = compare_samples(
        "a.flac",
        mx.array(SAMPLES[1:]),
        mx.array(SAMPLES),
        sample_rate=SAMPLE_RATE,
        max_shift=1,
        stretch=8,
    )

    assert comparison.offset == -1
    assert comparison.compared == 11
    assert comparison.error == RelativeError(euclidean=0.0, maximum=0.0)


def test_sample_comparison_gives_the_error_over_the_samples_compared() -> None:
    comparison = compare_samples(
        "a.flac",
        mx.array([9.0, *CHANGED]),
        mx.array(SAMPLES),
        sample_rate=SAMPLE_RATE,
        max_shift=1,
        stretch=8,
    )

    assert comparison.error is not None
    assert comparison.error.euclidean == pytest.approx(2 / math.sqrt(70), abs=TOLERANCE)
    assert comparison.error.maximum == pytest.approx(2 / 4, abs=TOLERANCE)


def test_sample_comparison_gives_the_largest_difference_and_its_time_in_the_reference() -> None:
    # The values lack the first two samples of the reference, so the one that was changed,
    # the fourth of the reference, is the second of the samples compared. Four samples to
    # a second put the fourth sample three quarters of a second in.
    comparison = compare_samples(
        "a.flac",
        mx.array(CHANGED[2:]),
        mx.array(SAMPLES),
        sample_rate=SAMPLE_RATE,
        max_shift=2,
        stretch=5,
    )

    assert comparison.offset == -2
    assert comparison.largest_difference == pytest.approx(2.0, abs=TOLERANCE)
    assert comparison.largest_difference_at == pytest.approx(0.75, abs=TOLERANCE)


def test_time_of_the_largest_difference_is_not_moved_by_an_offset_of_the_values() -> None:
    comparison = compare_samples(
        "a.flac",
        mx.array([9.0, *CHANGED]),
        mx.array(SAMPLES),
        sample_rate=SAMPLE_RATE,
        max_shift=1,
        stretch=8,
    )

    assert comparison.largest_difference_at == pytest.approx(0.75, abs=TOLERANCE)


def test_peak_of_each_version_is_taken_over_all_its_samples_without_their_signs() -> None:
    # The 9 is not among the samples compared, and the 4 of the reference is negative.
    comparison = compare_samples(
        "a.flac",
        mx.array([9.0, *SAMPLES]),
        mx.array(SAMPLES),
        sample_rate=SAMPLE_RATE,
        max_shift=1,
        stretch=8,
    )

    assert comparison.port_peak == pytest.approx(9.0, abs=TOLERANCE)
    assert comparison.reference_peak == pytest.approx(4.0, abs=TOLERANCE)


def test_version_that_is_only_louder_correlates_fully_and_has_an_error() -> None:
    comparison = compare_samples(
        "a.flac",
        2 * mx.array(SAMPLES),
        mx.array(SAMPLES),
        sample_rate=SAMPLE_RATE,
        max_shift=1,
        stretch=8,
    )

    assert comparison.correlation_shortfall == pytest.approx(0.0, abs=TOLERANCE)
    assert comparison.error is not None
    assert comparison.error.euclidean == pytest.approx(1.0, abs=TOLERANCE)


def test_correlation_shortfall_is_one_less_the_correlation_of_the_samples_compared() -> None:
    # Each has a mean of 0, and their products add up to 0, so they do not correlate.
    comparison = compare_samples(
        "a.flac",
        mx.array([1.0, 1.0, -1.0, -1.0]),
        mx.array([1.0, -1.0, 1.0, -1.0]),
        sample_rate=SAMPLE_RATE,
        max_shift=0,
        stretch=4,
    )

    assert comparison.correlation_shortfall == pytest.approx(1.0, abs=TOLERANCE)


def test_correlation_is_taken_about_the_mean_of_each_version() -> None:
    # Without its mean of 10, the first is the second.
    comparison = compare_samples(
        "a.flac",
        mx.array([11.0, 9.0, 11.0, 9.0]),
        mx.array([1.0, -1.0, 1.0, -1.0]),
        sample_rate=SAMPLE_RATE,
        max_shift=0,
        stretch=4,
    )

    assert comparison.correlation_shortfall == pytest.approx(0.0, abs=TOLERANCE)


def test_versions_with_no_offset_to_find_are_compared_as_they_are() -> None:
    # They are too short for a shift of 512 samples to be looked for.
    comparison = compare_samples(
        "a.flac",
        mx.array(CHANGED),
        mx.array(SAMPLES),
        sample_rate=SAMPLE_RATE,
        max_shift=512,
        stretch=4096,
    )

    assert comparison.offset is None
    assert comparison.compared == 12
    assert comparison.error is not None
    assert comparison.error.euclidean == pytest.approx(2 / math.sqrt(70), abs=TOLERANCE)
    assert comparison.largest_difference_at == pytest.approx(0.75, abs=TOLERANCE)


def test_silent_reference_leaves_the_correlation_undefined() -> None:
    comparison = compare_samples(
        "a.flac",
        mx.array(SAMPLES),
        mx.zeros((12,)),
        sample_rate=SAMPLE_RATE,
        max_shift=1,
        stretch=8,
    )

    assert comparison.offset is None
    assert comparison.error == RelativeError(euclidean=None, maximum=None)
    assert comparison.correlation_shortfall is None
    assert comparison.reference_peak == 0.0


def test_version_without_samples_leaves_nothing_to_compare() -> None:
    comparison = compare_samples(
        "a.flac",
        mx.array(SAMPLES),
        mx.zeros((0,)),
        sample_rate=SAMPLE_RATE,
        max_shift=1,
        stretch=8,
    )

    assert comparison == SampleComparison(
        name="a.flac",
        reference_samples=0,
        port_samples=12,
        offset=None,
        compared=0,
        error=None,
        largest_difference=None,
        largest_difference_at=None,
        reference_peak=None,
        port_peak=4.0,
        correlation_shortfall=None,
    )


# The errors of the files of a group.


def test_typical_error_of_a_group_is_the_middle_one_of_its_files() -> None:
    group = group_errors("codec mp3", {"a.mp3": 3e-03, "b.mp3": 1e-03, "c.mp3": 9e-01})

    assert group.typical == pytest.approx(3e-03, abs=TOLERANCE)


def test_typical_error_of_an_even_number_of_files_is_halfway_between_the_middle_two() -> None:
    group = group_errors(
        "codec mp3", {"a.mp3": 3e-03, "b.mp3": 1e-03, "c.mp3": 9e-01, "d.mp3": 5e-03}
    )

    assert group.typical == pytest.approx(4e-03, abs=TOLERANCE)


def test_worst_error_of_a_group_comes_with_the_file_that_has_it() -> None:
    group = group_errors("codec mp3", {"a.mp3": 3e-03, "b.mp3": 9e-01, "c.mp3": 1e-03})

    assert group.worst == pytest.approx(9e-01, abs=TOLERANCE)
    assert group.worst_file == "b.mp3"


def test_first_file_given_is_the_worst_among_those_with_the_same_error() -> None:
    group = group_errors("codec mp3", {"a.mp3": 1e-03, "b.mp3": 3e-03, "c.mp3": 3e-03})

    assert group.worst_file == "b.mp3"


def test_group_has_its_name_and_counts_every_file_given() -> None:
    group = group_errors("codec mp3", {"a.mp3": 3e-03, "b.mp3": None, "c.mp3": 1e-03})

    assert group.name == "codec mp3"
    assert group.files == 3


def test_file_without_an_error_takes_no_part_in_the_errors_of_its_group() -> None:
    group = group_errors("codec mp3", {"a.mp3": 3e-03, "b.mp3": None, "c.mp3": 1e-03})

    assert group.typical == pytest.approx(2e-03, abs=TOLERANCE)
    assert group.worst_file == "a.mp3"


def test_group_whose_files_have_no_error_has_none_itself() -> None:
    group = group_errors("codec mp3", {"a.mp3": None})

    assert group == ErrorGroup(name="codec mp3", files=1, typical=None, worst=None, worst_file=None)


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


# The table of the parts of the network.


def test_parts_table_has_a_row_for_each_part_under_two_rows_of_headings() -> None:
    assert cells(format_parts(PARTS)) == [
        ["part", "shape", "shapes", "isolated", "cumulative", "reference", "port"],
        ["", "match", "Euclidean", "maximum", "Euclidean", "maximum"] + ["mean", "spread"] * 2,
        [
            "stem",
            "(2, 64, 48, 32)",
            "yes",
            "1.000e-07",
            "2.000e-07",
            "3.000e-07",
            "4.000e-07",
            "5.000e-01",
            "1.500e+00",
            "-2.500e-01",
            "2.500e+00",
        ],
        [
            "block 0",
            "(2, 64, 48, 16)",
            "yes",
            "5.000e-07",
            "6.000e-07",
            "7.000e-07",
            "8.000e-07",
            "1.250e-01",
            "3.500e+00",
            "3.750e-01",
            "4.500e+00",
        ],
    ]


def test_parts_table_starts_each_column_at_the_same_place_in_every_row() -> None:
    over, under, stem, block = format_parts(PARTS).splitlines()

    assert over.index("shapes") == under.index("match") == stem.index("yes")
    assert over.index("isolated") == under.index("Euclidean") == block.index("5.000e-07")
    assert over.index("port") == under.rindex("mean") == stem.index("-2.500e-01")


def test_parts_table_says_so_when_a_part_was_not_compared_for_its_shape() -> None:
    part = PartComparison(
        name="head",
        shape=(2, 4, 3, 1280),
        shapes_match=False,
        isolated=None,
        cumulative=None,
        reference=Statistics(mean=0.5, spread=1.5),
        port=Statistics(mean=0.25, spread=2.5),
    )

    assert cells(format_parts([part]))[2][2:7] == ["no", *["not compared"] * 4]


def test_parts_table_prints_an_error_that_is_undefined_as_the_word() -> None:
    part = PartComparison(
        name="head",
        shape=(2, 4, 3, 1280),
        shapes_match=True,
        isolated=RelativeError(euclidean=None, maximum=None),
        cumulative=RelativeError(euclidean=1e-07, maximum=2e-07),
        reference=Statistics(mean=0.0, spread=0.0),
        port=Statistics(mean=0.25, spread=2.5),
    )

    assert cells(format_parts([part]))[2][3:7] == [
        "undefined",
        "undefined",
        "1.000e-07",
        "2.000e-07",
    ]


# The table of the spectrograms of the files.


def test_spectrograms_table_has_a_row_for_each_file_under_two_rows_of_headings() -> None:
    assert cells(format_spectrograms(SPECTROGRAMS)) == [
        ["file", "frames", "relative error", "largest"],
        ["", "reference", "port", "compared", "Euclidean", "maximum", "difference"],
        ["first.flac", "189", "188", "188", "1.000e-07", "2.000e-07", "5.000e-06"],
        ["the second one.mp3", "11340", "11342", "11340", "3.000e-07", "4.000e-07", "6.000e-06"],
    ]


def test_spectrograms_table_starts_each_column_at_the_same_place_in_every_row() -> None:
    over, under, first, second = format_spectrograms(SPECTROGRAMS).splitlines()

    assert over.index("frames") == under.index("reference") == second.index("11340")
    assert over.index("relative error") == under.index("Euclidean") == first.index("1.000e-07")
    assert over.index("largest") == under.index("difference") == second.index("6.000e-06")


def test_spectrograms_table_says_so_when_a_file_has_no_frame_to_compare() -> None:
    file = SpectrogramComparison(
        name="empty.flac",
        reference_frames=1,
        port_frames=0,
        error=None,
        largest_difference=None,
    )

    assert cells(format_spectrograms([file]))[2] == [
        "empty.flac",
        "1",
        "0",
        "0",
        *["not compared"] * 3,
    ]


# The table of the bands.


def test_bands_table_has_a_row_for_each_band_under_two_rows_of_headings() -> None:
    assert cells(format_bands(BANDS)) == [
        ["band", "relative error", "mean"],
        ["", "Euclidean", "maximum", "reference", "port"],
        ["0", "1.000e-07", "2.000e-07", "5.000e-01", "2.500e-01"],
        ["1", "3.000e-07", "4.000e-07", "1.500e+00", "2.500e+00"],
    ]


def test_bands_table_starts_each_column_at_the_same_place_in_every_row() -> None:
    over, under, first, second = format_bands(BANDS).splitlines()

    assert over.index("relative error") == under.index("Euclidean") == first.index("1.000e-07")
    assert over.index("mean") == under.index("reference") == second.index("1.500e+00")


def test_bands_table_prints_an_error_that_is_undefined_as_the_word() -> None:
    band = BandComparison(
        band=7,
        error=RelativeError(euclidean=None, maximum=None),
        reference_mean=0.0,
        port_mean=0.25,
    )

    assert cells(format_bands([band]))[2][:3] == ["7", "undefined", "undefined"]


# The table of the samples of the files.


def test_samples_table_has_a_row_for_each_file_under_two_rows_of_headings() -> None:
    assert cells(format_samples(SAMPLE_COMPARISONS)) == [
        [
            "file",
            "samples",
            "offset",
            "compared",
            "relative error",
            "largest",
            "peak",
            "1 - correlation",
        ],
        [
            "",
            "reference",
            "port",
            "difference",
            "Euclidean",
            "maximum",
            "difference",
            "at",
            "reference",
            "port",
        ],
        [
            "first.flac",
            "48000",
            "48003",
            "3",
            "3",
            "48000",
            "1.000e-03",
            "2.000e-03",
            "5.000e-04",
            "1.500 s",
            "5.000e-01",
            "2.500e-01",
            "6.000e-07",
        ],
        [
            "the second one.mp3",
            "2903307",
            "2903300",
            "-7",
            "-12",
            "2903295",
            "3.000e-03",
            "4.000e-03",
            "7.000e-04",
            "181.250 s",
            "1.000e+00",
            "1.500e+00",
            "8.000e-07",
        ],
    ]


def test_samples_table_starts_each_column_at_the_same_place_in_every_row() -> None:
    over, under, first, second = format_samples(SAMPLE_COMPARISONS).splitlines()

    assert over.index("samples") == under.index("reference") == second.index("2903307")
    assert over.index("offset") == first.index("3 ", over.index("offset")) == second.index("-12")
    assert over.index("relative error") == under.index("Euclidean") == first.index("1.000e-03")
    assert over.index("peak") == under.rindex("reference") == second.index("1.000e+00")
    assert over.index("1 - correlation") == first.index("6.000e-07")


def test_samples_table_says_so_when_no_offset_was_found() -> None:
    file = SampleComparison(
        name="short.flac",
        reference_samples=12,
        port_samples=12,
        offset=None,
        compared=12,
        error=RelativeError(euclidean=1e-03, maximum=2e-03),
        largest_difference=5e-04,
        largest_difference_at=0.75,
        reference_peak=0.5,
        port_peak=0.25,
        correlation_shortfall=6e-07,
    )

    assert cells(format_samples([file]))[2][3:6] == ["0", "not found", "12"]


def test_samples_table_says_so_when_a_file_has_no_sample_to_compare() -> None:
    file = SampleComparison(
        name="empty.flac",
        reference_samples=0,
        port_samples=12,
        offset=None,
        compared=0,
        error=None,
        largest_difference=None,
        largest_difference_at=None,
        reference_peak=None,
        port_peak=0.25,
        correlation_shortfall=None,
    )

    assert cells(format_samples([file]))[2] == [
        "empty.flac",
        "0",
        "12",
        "12",
        "not found",
        "0",
        *["not compared"] * 4,
        "none",
        "2.500e-01",
        "not compared",
    ]


def test_samples_table_prints_a_correlation_that_is_undefined_as_the_word() -> None:
    file = SampleComparison(
        name="silent.flac",
        reference_samples=12,
        port_samples=12,
        offset=None,
        compared=12,
        error=RelativeError(euclidean=None, maximum=None),
        largest_difference=5e-04,
        largest_difference_at=0.75,
        reference_peak=0.0,
        port_peak=0.25,
        correlation_shortfall=None,
    )

    assert cells(format_samples([file]))[2][6:] == [
        "undefined",
        "undefined",
        "5.000e-04",
        "0.750 s",
        "0.000e+00",
        "2.500e-01",
        "undefined",
    ]


# The table of the groups.


def test_groups_table_has_a_row_for_each_group_under_two_rows_of_headings() -> None:
    assert cells(format_groups(ERROR_GROUPS)) == [
        ["group", "files", "relative error, Euclidean"],
        ["", "typical", "worst", "file of the worst"],
        ["codec flac", "3", "1.000e-03", "2.000e-03", "first.flac"],
        ["codec mp3", "12", "3.000e-03", "4.000e-03", "the second one.mp3"],
    ]


def test_groups_table_starts_each_column_at_the_same_place_in_every_row() -> None:
    over, under, first, second = format_groups(ERROR_GROUPS).splitlines()

    assert over.index("files") == first.index("3 ") == second.index("12")
    assert over.index("relative error") == under.index("typical") == first.index("1.000e-03")
    assert under.index("file of the worst") == second.index("the second one.mp3")


def test_groups_table_says_so_when_a_group_has_no_error() -> None:
    group = ErrorGroup(name="codec mp3", files=1, typical=None, worst=None, worst_file=None)

    assert cells(format_groups([group]))[2] == ["codec mp3", "1", *["not compared"] * 3]


# The table of the vectors of the files.


def test_vectors_table_has_a_row_for_each_file_under_two_rows_of_headings() -> None:
    assert cells(format_vectors(VECTOR_COMPARISONS)) == [
        ["file", "patches", "1 - cosine", "relative error", "nearest other recording", "ratio"],
        [
            "",
            "reference",
            "port",
            "end to end",
            "same samples",
            "Euclidean",
            "maximum",
            "file",
            "1 - cosine",
        ],
        [
            "first.flac",
            "89",
            "89",
            "2.000e-06",
            "1.000e-09",
            "1.000e-03",
            "2.000e-03",
            "the second one.mp3",
            "5.000e-01",
            "4.000e-06",
        ],
        [
            "the second one.mp3",
            "2925",
            "2926",
            "3.000e-06",
            "4.000e-09",
            "3.000e-03",
            "4.000e-03",
            "first.flac",
            "2.500e-01",
            "1.200e-05",
        ],
    ]


def test_vectors_table_starts_each_column_at_the_same_place_in_every_row() -> None:
    over, under, first, second = format_vectors(VECTOR_COMPARISONS).splitlines()

    assert over.index("patches") == under.index("reference") == second.index("2925")
    assert over.index("1 - cosine") == under.index("end to end") == first.index("2.000e-06")
    assert over.index("relative error") == under.index("Euclidean") == first.index("1.000e-03")
    assert over.index("nearest other") == under.index("file") == second.index("first.flac")
    assert over.index("ratio") == first.index("4.000e-06") == second.index("1.200e-05")


def test_vectors_table_says_so_when_a_file_has_no_other_recording() -> None:
    alone = replace(VECTOR_COMPARISONS[0], nearest=None, nearest_distance=None)

    assert cells(format_vectors([alone]))[2][-3:] == ["none", "none", "undefined"]


def test_vectors_table_says_so_when_nothing_was_made_of_the_reference_samples() -> None:
    turned_away = replace(VECTOR_COMPARISONS[0], same_samples_distance=None)

    assert cells(format_vectors([turned_away]))[2][3:5] == ["2.000e-06", "not compared"]


# The table of the forms of the recordings.


def test_forms_table_has_a_row_for_each_pair_of_forms_under_two_rows_of_headings() -> None:
    assert cells(format_forms(FORM_COMPARISONS)) == [
        ["first file", "second file", "differ in", "1 - cosine"],
        [
            "",
            "reference, between the two",
            "port from reference, first file",
            "port from reference, second file",
        ],
        ["song__mono.flac", "song__mono.mp3", "codec", "1.000e-04", "2.000e-06", "3.000e-06"],
        [
            "song__mono.flac",
            "song__stereo at 48.mp3",
            "codec, sample rate, channels",
            "4.000e-04",
            "2.000e-06",
            "5.000e-06",
        ],
    ]


def test_forms_table_starts_each_column_at_the_same_place_in_every_row() -> None:
    over, under, first, second = format_forms(FORM_COMPARISONS).splitlines()

    assert over.index("second file") == first.index("song__mono.mp3")
    assert over.index("differ in") == first.index("codec") == second.index("codec, sample")
    assert over.index("1 - cosine") == under.index("reference") == first.index("1.000e-04")
    assert under.index("port from reference, first") == second.index("2.000e-06")
    assert under.index("port from reference, second") == second.index("5.000e-06")


# The summary.


def test_summary_has_a_line_for_each_check_with_its_number_its_limit_and_its_verdict() -> None:
    assert format_summary(CHECKS) == (
        "decoding           relative error, Euclidean  1.500e-05  no limit           not judged\n"
        "weight conversion  arrays left unused         0          at most 0          passes\n"
        "front end          relative error, Euclidean  undefined  at most 1.000e-05  FAILS\n"
    )


def test_summary_starts_each_column_at_the_same_place_in_every_line() -> None:
    first, second, third = format_summary(CHECKS).splitlines()

    assert first.index("1.500e-05") == second.index("0 ") == third.index("undefined")
    assert first.index("no limit") == second.index("at most 0") == third.index("at most 1.000")
    assert first.index("not judged") == second.index("passes") == third.index("FAILS")


def test_summary_marks_a_number_above_its_limit_as_failing() -> None:
    (line,) = cells(format_summary([judged(1.1e-05, 1e-05)]))

    assert line[2:] == ["1.100e-05", "at most 1.000e-05", "FAILS"]


def test_summary_says_so_when_no_check_was_recorded() -> None:
    assert format_summary([]) == "no check was recorded\n"


# The overall result.


def test_result_counts_the_judged_checks_that_pass_and_fail_and_those_not_judged() -> None:
    checks = [judged(0, 0), judged(6e-07, 1e-05), judged(1.5e-01, None), judged(None, 0)]

    assert format_result(checks) == (
        "Result: FAILS. Judged lines that pass: 2, that fail: 1. Lines not judged: 1.\n"
    )


def test_result_says_that_the_report_passes_when_no_judged_check_fails() -> None:
    checks = [judged(0, 0), judged(1.5e-01, None), judged(None, None)]

    assert format_result(checks) == (
        "Result: passes. Judged lines that pass: 1, that fail: 0. Lines not judged: 2.\n"
    )


def test_result_of_no_checks_has_nothing_to_count() -> None:
    assert format_result([]) == (
        "Result: passes. Judged lines that pass: 0, that fail: 0. Lines not judged: 0.\n"
    )


# The whole report.


def test_report_starts_with_its_title_over_the_header() -> None:
    report = format_report(HEADER, INPUTS, CHECKS, about_limits=ABOUT_LIMITS)

    assert report.startswith(
        "Verification of the Discogs-EffNet port\n"
        "=======================================\n" + format_header(HEADER)
    )


def test_report_has_the_header_then_the_inputs_then_the_summary() -> None:
    report = format_report(HEADER, INPUTS, CHECKS, about_limits=ABOUT_LIMITS)

    header = report.index(format_header(HEADER))
    inputs = report.index("Inputs\n------\n" + format_inputs(INPUTS))
    summary = report.index("Summary\n-------\n")
    assert header < inputs < summary


def test_summary_of_the_report_says_what_a_limit_is_before_its_lines() -> None:
    report = format_report(HEADER, INPUTS, CHECKS, about_limits=ABOUT_LIMITS)

    assert "Summary\n-------\n" + ABOUT_LIMITS + "\n" + format_summary(CHECKS) in report


def test_summary_of_the_report_ends_with_the_overall_result() -> None:
    report = format_report(HEADER, INPUTS, CHECKS, about_limits=ABOUT_LIMITS)

    assert format_summary(CHECKS) + "\n" + format_result(CHECKS) + "\ndecoding\n" in report


def test_report_ends_with_the_detail_of_each_check_in_the_order_recorded() -> None:
    report = format_report(HEADER, INPUTS, CHECKS, about_limits=ABOUT_LIMITS)

    assert report.endswith(
        format_result(CHECKS) + "\n"
        "decoding\n"
        "--------\n"
        "what the first check found\n"
        "on two lines\n"
        "\n"
        "weight conversion\n"
        "-----------------\n"
        "The number judged: arrays left unused.\n"
        "It is 0 and may be at most 0: the check passes.\n"
        "\n"
        "what the second check found\n"
        "\n"
        "front end\n"
        "---------\n"
        "The number judged: relative error, Euclidean.\n"
        "It is undefined and may be at most 1.000e-05: the check FAILS.\n"
        "\n"
        "what the third check found\n"
    )


def test_section_of_a_check_that_is_not_judged_has_its_detail_and_nothing_before_it() -> None:
    report = format_report(HEADER, INPUTS, CHECKS[:1], about_limits=ABOUT_LIMITS)

    assert report.endswith("decoding\n--------\nwhat the first check found\non two lines\n")


def test_report_with_no_check_ends_with_its_summary() -> None:
    report = format_report(HEADER, INPUTS, [], about_limits=ABOUT_LIMITS)

    assert report.endswith(
        "Summary\n-------\n" + ABOUT_LIMITS + "\nno check was recorded\n\n" + format_result([])
    )

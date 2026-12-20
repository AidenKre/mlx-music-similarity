"""What the verification script measures a difference with, and how it lays out its report.

Nothing here needs the programs the port is compared with. The script gathers the values,
and these functions turn them into numbers, pairs of arrays and text, so they can be tested
where only MLX is installed. Every piece of text they give ends with a newline.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from statistics import median

import mlx.core as mx

from mlx_music_similarity._mlx import to_float, to_list

_TITLE = "Verification of the Discogs-EffNet port"

# How a number is printed when there is none to give.
_UNDEFINED = "undefined"

# What keeps one column of a table from the next.
_GAP = "  "

# The two rows of headings of the table of the parts of the network. Each of the last four
# headings of the first row stands over two columns.
_PART_HEADINGS = (
    ("part", "shape", "shapes", "isolated", "", "cumulative", "", "reference", "", "port", ""),
    ("", "", "match", *("Euclidean", "maximum") * 2, *("mean", "spread") * 2),
)

# The two rows of headings of the table of the spectrograms of the files, and of the table
# of the bands. A heading of the first row stands over the columns up to the next heading.
_SPECTROGRAM_HEADINGS = (
    ("file", "frames", "", "", "relative error", "", "largest"),
    ("", "reference", "port", "compared", "Euclidean", "maximum", "difference"),
)
_BAND_HEADINGS = (
    ("band", "relative error", "", "mean", ""),
    ("", "Euclidean", "maximum", "reference", "port"),
)

# The two rows of headings of the table of the samples of the files, and of the table of the
# groups of files.
_SAMPLE_HEADINGS = (
    (
        "file",
        "samples",
        "",
        "",
        "offset",
        "compared",
        "relative error",
        "",
        "largest",
        "",
        "peak",
        "",
        "1 - correlation",
    ),
    (
        "",
        "reference",
        "port",
        "difference",
        "",
        "",
        "Euclidean",
        "maximum",
        "difference",
        "at",
        "reference",
        "port",
        "",
    ),
)
_GROUP_HEADINGS = (
    ("group", "files", "relative error, Euclidean", "", ""),
    ("", "", "typical", "worst", "file of the worst"),
)

# What a table has where nothing was compared, where no offset was found, and where a
# version has no samples to have a peak.
_NOT_COMPARED = "not compared"
_NOT_FOUND = "not found"
_NONE = "none"

# How far below the best correlation the correlation at a shift may be for the shift to
# count as fitting as well. Rounding in float32 moves a correlation by about a hundredth of
# this. One sample away from the shift of a copy, the correlation of audio at 16 kHz is
# lower by far more than this, unless next to nothing of it lies above some 40 Hz.
_EQUAL_FIT = 1e-4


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


@dataclass(frozen=True)
class Tie:
    """Arrays that are equal and could have been paired in more than one way.

    There is at least one of them on each side and more than one on a side, so which is
    paired with which, or which is left without a pair, is settled by their order alone.

    Attributes:
        originals: The names of the equal arrays among the originals, in the order given.
        copies: The names of the arrays equal to them among the copies, in the order given.
    """

    originals: Sequence[str]
    copies: Sequence[str]


@dataclass(frozen=True)
class Matching:
    """Which arrays of one collection were found again in another, going by what they hold.

    Attributes:
        pairs: For each original that was paired, by its name, the name of its copy. No
            copy is paired with two originals.
        unmatched_originals: The names of the originals left without a pair, in the order
            given.
        unmatched_copies: The names of the copies left without a pair, in the order given.
        ties: The places where the pairs could have been made in another way, in the order
            in which the originals come to them.
    """

    pairs: Mapping[str, str]
    unmatched_originals: Sequence[str]
    unmatched_copies: Sequence[str]
    ties: Sequence[Tie]


@dataclass(frozen=True)
class Closest:
    """The array, among some candidates, that comes closest to a given one.

    Attributes:
        name: The name of the candidate.
        largest_difference: The largest difference between the two at any one place,
            without its sign.
    """

    name: str
    largest_difference: float


@dataclass(frozen=True)
class Statistics:
    """Two numbers that sum up the values of an array, whatever its shape.

    Attributes:
        mean: The sum of the values over how many there are.
        spread: The standard deviation of the values: the square root of the mean of the
            squares of their distances from the mean.
    """

    mean: float
    spread: float


@dataclass(frozen=True)
class PartComparison:
    """How the port compares with the reference at the output of one part of the network.

    The part is tried in two ways. By itself, it is given what the reference gave the same
    part, so that nothing but the part can make its output differ. In the chain, it is
    given what the parts of the port before it made of the same patches.

    Attributes:
        name: The name of the part, such as "stem".
        shape: The shape of the output of the reference, in the layout of the port.
        shapes_match: Whether the output of the part by itself has that shape.
        isolated: The error of the output of the part by itself, or `None` when it was not
            compared because its shape is not that of the reference.
        cumulative: The error of the output of the part in the chain, or `None` in the same
            case.
        reference: The statistics of the output of the reference.
        port: The statistics of the output of the part by itself.
    """

    name: str
    shape: tuple[int, ...]
    shapes_match: bool
    isolated: RelativeError | None
    cumulative: RelativeError | None
    reference: Statistics
    port: Statistics


@dataclass(frozen=True)
class SpectrogramComparison:
    """How the port's spectrogram of one audio file compares with the reference's.

    The two may have different numbers of frames. They are compared over the frames both
    have, counted from the first.

    Attributes:
        name: The name of the file, without its folder.
        reference_frames: How many frames the reference's spectrogram has.
        port_frames: How many frames the port's has.
        error: The error of the port over the frames both have, or `None` when there is no
            such frame.
        largest_difference: The largest difference between the two at any one place of
            those frames, without its sign, or `None` in the same case.
    """

    name: str
    reference_frames: int
    port_frames: int
    error: RelativeError | None
    largest_difference: float | None


@dataclass(frozen=True)
class BandComparison:
    """How the port compares with the reference in one band of a spectrogram.

    Attributes:
        band: The place of the band among the bands, counted from 0.
        error: The error of the port's values of the band, over every frame.
        reference_mean: The mean of the reference's values of the band.
        port_mean: The mean of the port's values of the band.
    """

    band: int
    error: RelativeError
    reference_mean: float
    port_mean: float


@dataclass(frozen=True)
class SampleComparison:
    """How the port's samples of one audio file compare with the reference's.

    The port's samples are first moved by the offset, and the two are then compared over
    the samples both have. Without an offset they are compared as they are, the first
    sample of one with the first of the other.

    Attributes:
        name: The name of the file, without its folder.
        reference_samples: How many samples the reference has.
        port_samples: How many the port has.
        offset: By how many samples the port has the audio later than the reference, which
            is below zero when it has it earlier, or `None` when no offset could be found.
        compared: How many samples were compared.
        error: The error of the port over the samples compared, or `None` when there is no
            such sample.
        largest_difference: The largest difference between the two at any one of those
            samples, without its sign, or `None` in the same case.
        largest_difference_at: Where the first sample with that difference is in the
            reference, in seconds from its first sample, or `None` in the same case.
        reference_peak: The largest value of the reference, without its sign, over all its
            samples and not only those compared, or `None` when it has no samples.
        port_peak: The same of the port.
        correlation_shortfall: 1 less the correlation between the samples compared, each
            taken about its own mean. It is 0 for versions that differ by nothing but a
            factor, which the error does show. `None` when no sample was compared, and
            when there is no correlation to speak of, as with a version that is all zeros.
    """

    name: str
    reference_samples: int
    port_samples: int
    offset: int | None
    compared: int
    error: RelativeError | None
    largest_difference: float | None
    largest_difference_at: float | None
    reference_peak: float | None
    port_peak: float | None
    correlation_shortfall: float | None


@dataclass(frozen=True)
class ErrorGroup:
    """The errors of the files that have something in common, summed up.

    Attributes:
        name: What the files have in common, such as "codec mp3".
        files: How many files are in the group, with or without an error.
        typical: The median of the errors of the files that have one: the middle one, or
            halfway between the middle two. `None` when no file has an error.
        worst: The largest of those errors, or `None` in the same case.
        worst_file: The name of the file with the largest error, or `None` in the same case.
    """

    name: str
    files: int
    typical: float | None
    worst: float | None
    worst_file: str | None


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


def worst_place(values: mx.array, reference: mx.array) -> tuple[int, ...]:
    """Find the place where `values` is furthest from `reference`, whatever the sign.

    Where the two are equally far apart at several places, the result is the first of them
    in the order in which the last axis runs fastest. This evaluates the arrays.

    Args:
        values: The array to judge, with at least one value.
        reference: The array it should be equal to, of the same shape.

    Returns:
        The position of the place along each axis, counted from 0.

    Raises:
        ValueError: If the two arrays have different shapes.
    """
    _refuse_different_shapes(values, reference)
    differences = mx.abs(values - reference).flatten()
    # Every place has its number in the order of the flattened array, and a place that is
    # not the furthest is given a number past the last, so the smallest is the first of the
    # furthest.
    numbers = mx.where(
        differences == mx.max(differences), mx.arange(differences.size), differences.size
    )
    number = to_list(mx.min(numbers, keepdims=True), int)[0]
    place = []
    for size in reversed(values.shape):
        number, position = divmod(number, size)
        place.append(position)
    return tuple(reversed(place))


def statistics(array: mx.array) -> Statistics:
    """Give the mean and the spread of every value of `array`, taken over all its axes.

    Both are worked out in the element type of the array. This evaluates the array.

    Args:
        array: A floating-point array with at least one value.
    """
    return Statistics(mean=to_float(mx.mean(array)), spread=to_float(mx.std(array)))


def shared_frames(values: mx.array, reference: mx.array) -> tuple[mx.array, mx.array]:
    """Cut two spectrograms down to the frames both have, counted from the first.

    Frame k of one is taken to be frame k of the other, so the one with more frames loses
    its last ones. Nothing is evaluated here.

    Args:
        values: A spectrogram, as an array of shape (frames, bands).
        reference: The spectrogram to compare it with, which has the same bands.

    Returns:
        The two, in the order given, each with as many frames as the shorter of them has.

    Raises:
        ValueError: If one of them is not two-dimensional, or if they have different
            numbers of bands.
    """
    if values.ndim != 2 or reference.ndim != 2 or values.shape[1] != reference.shape[1]:
        raise ValueError(
            f"only frames of the same bands can be compared as spectrograms: the values "
            f"have shape {values.shape} and the reference has shape {reference.shape}"
        )
    frames = min(values.shape[0], reference.shape[0])
    return values[:frames], reference[:frames]


def compare_bands(values: mx.array, reference: mx.array) -> list[BandComparison]:
    """Compare two spectrograms one band at a time, each band over every frame.

    A difference that only some bands have shows here as theirs, where an error over the
    whole spectrogram would spread it over all of them. This evaluates the arrays.

    Args:
        values: The spectrogram to judge, as a floating-point array of shape (frames,
            bands) with at least one frame.
        reference: The spectrogram it should be equal to, of the same shape.

    Returns:
        A comparison for each band, in the order of the bands.

    Raises:
        ValueError: If the two arrays have different shapes, or if they have no frames.
    """
    _refuse_different_shapes(values, reference)
    reference_means = to_list(mx.mean(reference, axis=0), float)
    port_means = to_list(mx.mean(values, axis=0), float)
    return [
        BandComparison(
            band=band,
            error=relative_error(values[:, band], reference[:, band]),
            reference_mean=reference_means[band],
            port_mean=port_means[band],
        )
        for band in range(values.shape[1])
    ]


def cosine_distances(values: mx.array, reference: mx.array) -> mx.array:
    """Give, for each row, 1 less the cosine of the angle between it and its row of `reference`.

    So rows in the same direction are 0 apart, rows at right angles 1 and rows in opposite
    directions 2, whatever their lengths. The distance is worked out as half the square of
    the distance between the two rows once each is brought to a length of 1. That keeps the
    digits of a distance far smaller than the step of float32 at 1, which taking the cosine
    from 1 would lose. A row of zeros has no direction, and its distance is not a number.

    Nothing is evaluated here: the result is worked out when the caller asks for it.

    Args:
        values: A floating-point array of shape (rows, size).
        reference: A floating-point array of the same shape.

    Returns:
        An array of shape (rows,).

    Raises:
        ValueError: If the two arrays have different shapes.
    """
    _refuse_different_shapes(values, reference)
    apart = _unit_rows(values) - _unit_rows(reference)
    return mx.sum(mx.square(apart), axis=1) / 2


def detect_offset(
    values: mx.array, reference: mx.array, *, max_shift: int, stretch: int
) -> int | None:
    """Find by how many samples `values` has a signal later than `reference` has it.

    The two are taken to be copies of one signal, give or take a gain and a little noise,
    of which one may start a few samples into the other. The result is the whole number
    `offset` for which sample `n + offset` of `values` fits sample `n` of `reference` best.
    So it is above zero when `values` has the signal later, below zero when it has it
    earlier, and zero for signals that are in step.

    To stay cheap however long the signals are, only a stretch of `reference` takes part:
    `stretch` samples about the middle, or as many as leave `max_shift` samples of the
    shorter signal free on either side. The middle is that of the shorter signal, counted
    from the first sample of each. The stretch is laid against `values` at every shift from
    `-max_shift` to `max_shift`, and each shift is marked by the correlation between the
    stretch and the samples under it: the sum of their products over the sizes of the two.
    A gain therefore changes nothing. All the shifts are worked out in one pass, with a
    Fourier transform.

    The result is the shift with the best mark. Where several shifts come within 0.0001 of
    the best, they are taken to fit as well as each other, and the result is the one
    nearest zero, the positive one of two that are as near. This is what a signal that
    repeats gives: a steady tone fits a copy of itself at every whole number of its
    periods.

    A shift of a part of a sample, such as two resamplers may put between their outputs, is
    not found, since the result is a whole number: it is left in the signals, and shows as
    a difference between them. Nor is a shift beyond `max_shift`. A result of `max_shift`
    itself, either way, may stand for a larger one.

    This evaluates the arrays.

    Args:
        values: A one-dimensional floating-point array.
        reference: The one-dimensional floating-point array it is a copy of. It may have
            another length.
        max_shift: The largest shift to look for, in samples, either way.
        stretch: How many samples of `reference` to lay against `values`, at most. There
            have to be at least as many as there are shifts to try.

    Returns:
        The offset, or `None` when there is none to find: when the shorter signal has not
        the samples for a stretch as long as there are shifts to try, with `max_shift`
        samples on either side, or when the stretch, or all that it is laid against, is
        silent, which is to say all zeros.

    Raises:
        ValueError: If one of the arrays is not one-dimensional, if `max_shift` is below
            zero, or if `stretch` is less than the number of shifts, which is twice
            `max_shift` and one.
    """
    if values.ndim != 1 or reference.ndim != 1:
        raise ValueError(
            f"an offset is found between one-dimensional signals only: the values have "
            f"shape {values.shape} and the reference has shape {reference.shape}"
        )
    if max_shift < 0:
        raise ValueError(f"the largest shift to look for cannot be below zero: {max_shift}")
    shifts = 2 * max_shift + 1
    if stretch < shifts:
        raise ValueError(
            f"a stretch of {stretch} samples is too short to tell {shifts} shifts apart: it "
            f"has to hold at least as many samples as there are shifts"
        )
    shorter = min(values.size, reference.size)
    length = min(stretch, shorter - 2 * max_shift)
    if length < shifts:
        return None
    start = (shorter - length) // 2
    laid = reference[start : start + length]
    under = values[start - max_shift : start + length + max_shift]
    laid_peak, under_peak = to_float(mx.max(mx.abs(laid))), to_float(mx.max(mx.abs(under)))
    if laid_peak == 0.0 or under_peak == 0.0:
        return None
    # Each is brought to a largest value of 1 before anything is squared, which keeps the
    # squares of very small and very large samples within float32.
    laid, under = laid / laid_peak, under / under_peak
    # The sum of the squares of the samples under the stretch, at each shift: the sum up to
    # the last of them less the sum up to the first.
    sums = mx.cumsum(mx.concatenate([mx.zeros((1,)), mx.square(under)]))
    energies = sums[length:] - sums[:shifts]
    # At a shift where there is only silence under the stretch, nothing can fit.
    marks = mx.where(
        energies > 0,
        _slid_products(under, laid) / (mx.sqrt(mx.maximum(energies, 0)) * _size(laid)),
        -math.inf,
    )
    by_shift = dict(zip(range(-max_shift, max_shift + 1), to_list(marks, float), strict=True))
    best = max(by_shift.values())
    fitting = [shift for shift, mark in by_shift.items() if mark >= best - _EQUAL_FIT]
    return min(fitting, key=lambda shift: (abs(shift), shift < 0))


def align_samples(values: mx.array, reference: mx.array, offset: int) -> tuple[mx.array, mx.array]:
    """Cut two signals down to the samples both have, once `values` is moved by `offset`.

    Sample `n + offset` of `values` is taken to be sample `n` of `reference`. So whichever
    has the signal later loses its first samples, as many as the offset, and then the
    longer of the two loses its last ones. Nothing is evaluated here.

    Args:
        values: A one-dimensional array.
        reference: The one-dimensional array to compare it with.
        offset: By how many samples `values` has the signal later than `reference`, which
            is below zero when it has it earlier.

    Returns:
        The two, in the order given, each with as many samples as are left of the shorter.
        They have no samples when the offset is past the end of the one it cuts.
    """
    ours, theirs = values[max(offset, 0) :], reference[max(-offset, 0) :]
    count = min(ours.size, theirs.size)
    return ours[:count], theirs[:count]


def compare_samples(
    name: str,
    values: mx.array,
    reference: mx.array,
    *,
    sample_rate: int,
    max_shift: int,
    stretch: int,
) -> SampleComparison:
    """Compare the port's samples of one audio file with the reference's.

    The offset between the two is looked for with `detect_offset`, the port's samples are
    moved by it, and the samples both then have are compared. When no offset is found, the
    two are compared as they are. This evaluates the arrays.

    Args:
        name: The name of the file.
        values: The samples of the port, as a one-dimensional floating-point array.
        reference: The samples of the reference, in the same form. It may have another
            length.
        sample_rate: How many samples a second both hold, which turns the place of the
            largest difference into a time.
        max_shift: The largest offset to look for, in samples, either way.
        stretch: How many samples the offset is read from, at most.

    Raises:
        ValueError: As `detect_offset` does.
    """
    offset = detect_offset(values, reference, max_shift=max_shift, stretch=stretch)
    shift = 0 if offset is None else offset
    ours, theirs = align_samples(values, reference, shift)
    error = largest = at = shortfall = None
    if ours.size:
        error = relative_error(ours, theirs)
        (place,) = worst_place(ours, theirs)
        largest = to_float(mx.abs(ours[place] - theirs[place]))
        # The place is counted in the samples compared, which start this far into the
        # reference when the port has the audio earlier.
        at = (place + max(-shift, 0)) / sample_rate
        shortfall = _correlation_shortfall(ours, theirs)
    return SampleComparison(
        name=name,
        reference_samples=reference.size,
        port_samples=values.size,
        offset=offset,
        compared=ours.size,
        error=error,
        largest_difference=largest,
        largest_difference_at=at,
        reference_peak=_peak(reference),
        port_peak=_peak(values),
        correlation_shortfall=shortfall,
    )


def group_errors(name: str, errors: Mapping[str, float | None]) -> ErrorGroup:
    """Sum up the errors of the files of a group: the typical one, and the worst.

    The typical error is the median, which one file that is far from the others does not
    move. Among files with the same largest error, the first one given is the worst.

    Args:
        name: What the files have in common.
        errors: The error of each file of the group, by the name of the file. A file whose
            error is `None` is counted, and takes no part otherwise.
    """
    known = {file: error for file, error in errors.items() if error is not None}
    if not known:
        return ErrorGroup(name=name, files=len(errors), typical=None, worst=None, worst_file=None)
    worst_file = max(known, key=known.__getitem__)
    return ErrorGroup(
        name=name,
        files=len(errors),
        typical=median(known.values()),
        worst=known[worst_file],
        worst_file=worst_file,
    )


def match_arrays(originals: Mapping[str, mx.array], copies: Mapping[str, mx.array]) -> Matching:
    """Pair each original with a copy that is equal to it, each copy with one original at most.

    Two arrays are equal when they have the same shape and the same element type, and every
    value of one is, bit for bit, the value at its place in the other. So nothing is
    rounded: values one step apart are unequal, as are 0 and -0, and a value that is not a
    number is equal to a copy of itself. The names take no part.

    Where several arrays are equal, the first of the originals is paired with the first of
    the copies, the second with the second, and so on in the order given, until one side
    has no more. This evaluates the arrays.

    Args:
        originals: The arrays to find again, by their names.
        copies: The arrays to find them among, by their names.
    """
    alike_originals = _alike(originals)
    alike_copies = _alike(copies)
    pairs: dict[str, str] = {}
    ties = []
    for contents, names in alike_originals.items():
        equals = alike_copies.get(contents, [])
        # Whichever side has more of them keeps its last ones without a pair.
        pairs.update(zip(names, equals, strict=False))
        if equals and len(names) + len(equals) > 2:
            ties.append(Tie(originals=names, copies=equals))
    paired_copies = set(pairs.values())
    return Matching(
        pairs=pairs,
        unmatched_originals=[name for name in originals if name not in pairs],
        unmatched_copies=[name for name in copies if name not in paired_copies],
        ties=ties,
    )


def closest_array(array: mx.array, candidates: Mapping[str, mx.array]) -> Closest | None:
    """Find the candidate of the shape of `array` whose largest difference from it is smallest.

    This tells an array that was changed a little from one that is another array
    altogether. Among candidates that are equally close, the first one given is the result.
    This evaluates the arrays.

    Args:
        array: A floating-point array with at least one value.
        candidates: Floating-point arrays by their names. Those of another shape are passed
            over.

    Returns:
        The closest candidate, or `None` when no candidate has the shape of `array`.
    """
    differences = {
        name: to_float(mx.max(mx.abs(candidate - array)))
        for name, candidate in candidates.items()
        if candidate.shape == array.shape
    }
    if not differences:
        return None
    name = min(differences, key=differences.__getitem__)
    return Closest(name=name, largest_difference=differences[name])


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


def format_parts(parts: Sequence[PartComparison]) -> str:
    """Lay out the parts of the network as a table, one row for each under two of headings.

    A row gives the shape of the output of the reference and whether the port has it, the
    two errors of the part by itself and then in the chain, and the mean and the spread of
    the output of the reference and then of the port. An error that was not worked out is
    printed as "not compared".
    """
    return _table(
        [
            *_PART_HEADINGS,
            *(
                (
                    part.name,
                    str(part.shape),
                    "yes" if part.shapes_match else "no",
                    *_error_cells(part.isolated),
                    *_error_cells(part.cumulative),
                    *map(format_number, (part.reference.mean, part.reference.spread)),
                    *map(format_number, (part.port.mean, part.port.spread)),
                )
                for part in parts
            ),
        ]
    )


def format_spectrograms(files: Sequence[SpectrogramComparison]) -> str:
    """Lay out the spectrograms of the files as a table, one row for each under two of headings.

    A row gives how many frames each version has and how many both have, which are the
    ones compared, and then the two errors and the largest difference over those. For a
    file with no frame to compare, each of the last three is printed as "not compared".
    """
    return _table(
        [
            *_SPECTROGRAM_HEADINGS,
            *(
                (
                    file.name,
                    str(file.reference_frames),
                    str(file.port_frames),
                    str(min(file.reference_frames, file.port_frames)),
                    *_error_cells(file.error),
                    _NOT_COMPARED
                    if file.largest_difference is None
                    else format_number(file.largest_difference),
                )
                for file in files
            ),
        ]
    )


def format_bands(bands: Sequence[BandComparison]) -> str:
    """Lay out the bands of a spectrogram as a table, one row for each under two of headings.

    A row gives the number of the band, its two errors, and the mean of the reference and
    then of the port in it.
    """
    return _table(
        [
            *_BAND_HEADINGS,
            *(
                (
                    str(band.band),
                    *_error_cells(band.error),
                    *map(format_number, (band.reference_mean, band.port_mean)),
                )
                for band in bands
            ),
        ]
    )


def format_samples(files: Sequence[SampleComparison]) -> str:
    """Lay out the samples of the files as a table, one row for each under two of headings.

    A row gives how many samples each version has and how many more the port has, the
    offset and how many samples were compared, and then, over those, the two errors, the
    largest difference with its time in seconds, the peak of each version, and 1 less the
    correlation. An offset that was not found is printed as "not found", what was not
    worked out for want of a sample to compare as "not compared", and the peak of a
    version without samples as "none".
    """
    return _table(
        [
            *_SAMPLE_HEADINGS,
            *(
                (
                    file.name,
                    str(file.reference_samples),
                    str(file.port_samples),
                    str(file.port_samples - file.reference_samples),
                    _NOT_FOUND if file.offset is None else str(file.offset),
                    str(file.compared),
                    *_error_cells(file.error),
                    _compared_cell(file, file.largest_difference),
                    _NOT_COMPARED
                    if file.largest_difference_at is None
                    else f"{file.largest_difference_at:.3f} s",
                    *(
                        _NONE if peak is None else format_number(peak)
                        for peak in (file.reference_peak, file.port_peak)
                    ),
                    _compared_cell(file, file.correlation_shortfall),
                )
                for file in files
            ),
        ]
    )


def format_groups(groups: Sequence[ErrorGroup]) -> str:
    """Lay out the groups of files as a table, one row for each under two of headings.

    A row gives the name of the group, how many files it has, their typical error and
    their worst, and the file that has the worst. For a group without an error, each of
    the last three is printed as "not compared".
    """
    return _table(
        [
            *_GROUP_HEADINGS,
            *(
                (
                    group.name,
                    str(group.files),
                    *(
                        _NOT_COMPARED if error is None else format_number(error)
                        for error in (group.typical, group.worst)
                    ),
                    _NOT_COMPARED if group.worst_file is None else group.worst_file,
                )
                for group in groups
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


def _alike(arrays: Mapping[str, mx.array]) -> dict[tuple[object, ...], list[str]]:
    """Gather the names of the arrays that are equal to each other, keeping their order.

    The names are under what makes arrays equal: a shape, an element type and the bytes of
    the values, read in the order of the places of the array.
    """
    alike: dict[tuple[object, ...], list[str]] = {}
    for name, array in arrays.items():
        contents = (array.shape, array.dtype, bytes(memoryview(array)))
        alike.setdefault(contents, []).append(name)
    return alike


def _refuse_different_shapes(values: mx.array, reference: mx.array) -> None:
    """Raise for two arrays of different shapes, which MLX would stretch to fit each other."""
    if values.shape != reference.shape:
        raise ValueError(
            f"arrays of different shapes cannot be compared: the values have shape "
            f"{values.shape} and the reference has shape {reference.shape}"
        )


def _unit_rows(rows: mx.array) -> mx.array:
    """Give each row of `rows` divided by its length, so that its length is 1."""
    return rows / mx.sqrt(mx.sum(mx.square(rows), axis=1, keepdims=True))


def _slid_products(under: mx.array, laid: mx.array) -> mx.array:
    """Give the sum of the products of `laid` and the samples of `under` it lies on, at each place.

    Place k is the one where the first sample of `laid` lies on sample k of `under`, and
    there is a place for every k at which `laid` has a sample of `under` beneath each of
    its own. The sums are worked out together: they are the first values of the transform
    back of the transform of `under` times the conjugate of that of `laid`. The transforms
    are as long as `under` or longer, so that nothing of `laid` comes round to the start.
    """
    size = 1 << (under.size - 1).bit_length()
    spectrum = mx.fft.rfft(under, n=size) * mx.conjugate(mx.fft.rfft(laid, n=size))
    return mx.fft.irfft(spectrum, n=size)[: under.size - laid.size + 1]


def _correlation_shortfall(values: mx.array, reference: mx.array) -> float | None:
    """Give 1 less the correlation between two signals, or `None` when it is not a number.

    The correlation is the cosine of the angle between the two once each has its mean
    taken off, so the distance that keeps the digits of a small angle serves here too.
    """
    rows = (mx.expand_dims(signal - mx.mean(signal), 0) for signal in (values, reference))
    shortfall = to_float(cosine_distances(*rows)[0])
    return None if math.isnan(shortfall) else shortfall


def _peak(samples: mx.array) -> float | None:
    """Give the largest value of a signal, without its sign, or `None` when it has no samples."""
    return to_float(mx.max(mx.abs(samples))) if samples.size else None


def _compared_cell(file: SampleComparison, number: float | None) -> str:
    """Give a number worked out over the samples compared of a file as its cell of a table."""
    return format_number(number) if file.compared else _NOT_COMPARED


def _error_cells(error: RelativeError | None) -> tuple[str, str]:
    """Give an error as its two cells of a table: the Euclidean one and the maximum."""
    if error is None:
        return (_NOT_COMPARED, _NOT_COMPARED)
    return (format_number(error.euclidean), format_number(error.maximum))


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

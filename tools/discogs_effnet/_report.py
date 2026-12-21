"""What the verification script measures a difference with, and how it judges and lays out.

Nothing here needs the programs the port is compared with. The script gathers the values,
and these functions turn them into numbers, pairs of arrays, verdicts and text, so they can
be tested where only MLX is installed. Every piece of text they give ends with a newline.
"""

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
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

# The two rows of headings of the table of the vectors of the files, and of the table of the
# forms of the recordings.
_VECTOR_HEADINGS = (
    (
        "file",
        "patches",
        "",
        "1 - cosine",
        "",
        "relative error",
        "",
        "nearest other recording",
        "",
        "ratio",
    ),
    (
        "",
        "reference",
        "port",
        "end to end",
        "same samples",
        "Euclidean",
        "maximum",
        "file",
        "1 - cosine",
        "",
    ),
)
_FORM_HEADINGS = (
    ("first file", "second file", "differ in", "1 - cosine", "", ""),
    (
        "",
        "",
        "",
        "reference, between the two",
        "port from reference, first file",
        "port from reference, second file",
    ),
)

# What comes between the source of an audio file and its form, in the name of the file.
_FORM_DIVIDER = "__"

# The recording the audio files that test the end of a track are forms of.
_END_OF_TRACK = "end-of-track"

# How many of the files nearest to a file are looked at together, in their order.
_FIRST_FEW = 3

# What a table has where nothing was compared, where no offset was found, and where there is
# nothing to name: a version without samples has no peak, and a file may have no neighbour.
_NOT_COMPARED = "not compared"
_NOT_FOUND = "not found"
_NONE = "none"

# What the summary has for the limit of a check that is not judged.
_NO_LIMIT = "no limit"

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
        package_commit: The commit of the repository the package was imported from, and
            whether it had changes not committed, as `describe_commit` gives them. The
            version of the package says neither, since it changes only at a release.
        method_name: The name of the analysis method that was verified.
        method_version: The version of that method.
        ffmpeg: The version of the ffmpeg program on the system path, or `None` when there
            is none.
        files: The files of the models, in the order to print them in.
    """

    made_at: datetime
    python: str
    versions: Mapping[str, str]
    package_commit: str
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
class EndOfTrack:
    """An audio file of a length chosen to test how the end of a track is cut into patches.

    Attributes:
        name: The name to give the file.
        sample_rate: How many samples a second the file holds.
        samples: How many samples the file holds, at its own rate.
    """

    name: str
    sample_rate: int
    samples: int


class Verdict(Enum):
    """What a report says of a check once its key number is set against its limit.

    The value of each is the word the report prints for it.
    """

    PASSES = "passes"
    FAILS = "FAILS"
    NOT_JUDGED = "not judged"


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
        limit: The most the key number may be for the check to pass, or `None` for a check
            that is measured and not judged. A count that has to be zero has a limit of 0.
    """

    name: str
    quantity: str
    number: float | int | None
    detail: str
    limit: float | int | None = None

    @property
    def verdict(self) -> Verdict:
        """Whether the check passes, fails, or is not judged for want of a limit.

        A judged check passes when its key number is at most its limit, and in no other
        case: it fails when the number is undefined, and when it is not a number.
        """
        if self.limit is None:
            return Verdict.NOT_JUDGED
        if self.number is not None and self.number <= self.limit:
            return Verdict.PASSES
        return Verdict.FAILS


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
            halfway between the middle two. `None` when no file has an error, and not a
            number when the error of a file is not a number.
        worst: The largest of those errors, or `None` or not a number in the same cases.
        worst_file: The name of the file with the largest error, or of the first whose
            error is not a number. `None` when no file has an error.
    """

    name: str
    files: int
    typical: float | None
    worst: float | None
    worst_file: str | None


@dataclass(frozen=True)
class VectorComparison:
    """How the port's vector of one audio file compares with the reference's.

    A distance here is between the directions of two vectors: 1 less the cosine of the angle
    between them, which is what the package ranks tracks by.

    Attributes:
        name: The name of the file, without its folder.
        reference_patches: How many patches the reference made of the file.
        port_patches: How many the port made.
        distance: The distance between the port's vector and the reference's, each made from
            the file by its own means.
        same_samples_distance: The distance from the reference's vector of the vector the
            port makes of the reference's samples, in which the decoding takes no part.
            `None` when the port made no vector of those samples.
        error: The error of the port's vector against the reference's.
        nearest: The name of the file of another recording whose reference vector is nearest
            to the reference vector of this file, or `None` when there is no other recording.
        nearest_distance: The distance between those two reference vectors, or `None` in the
            same case.
    """

    name: str
    reference_patches: int
    port_patches: int
    distance: float
    same_samples_distance: float | None
    error: RelativeError
    nearest: str | None
    nearest_distance: float | None

    @property
    def ratio(self) -> float | None:
        """The port's distance from the reference over the distance to the nearest recording.

        Well below 1, the port cannot change which recordings are nearest to this one. It is
        `None` when there is no other recording, and when the nearest one is no distance
        away, which leaves nothing to divide by.
        """
        if not self.nearest_distance:
            return None
        return self.distance / self.nearest_distance


@dataclass(frozen=True)
class FormComparison:
    """How far apart the reference has two forms of one recording, beside the port's distances.

    The distances are 1 less a cosine, as in `VectorComparison`.

    Attributes:
        first: The name of the file of one form.
        second: The name of the file of the other.
        differ_in: What sets the two files apart, such as "codec".
        reference_distance: The distance between the reference's vectors of the two files.
        first_distance: The distance between the port's vector of the first file and the
            reference's vector of it.
        second_distance: The same of the second file.
    """

    first: str
    second: str
    differ_in: str
    reference_distance: float
    first_distance: float
    second_distance: float


@dataclass(frozen=True)
class RankingComparison:
    """How two versions agree on the order of the other files about one file.

    Each version puts the other files in order from the nearest to the file to the furthest.

    Attributes:
        same_nearest: Whether both versions have the same file nearest. It is true when
            there is no other file.
        same_first_three: Whether both versions have the same three files nearest, in the
            same order, or the same files in the same order when there are fewer others.
        correlation: The rank correlation between the two orders, as `rank_correlation`
            gives it, or `None` when there are fewer than two other files.
    """

    same_nearest: bool
    same_first_three: bool
    correlation: float | None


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
    _refuse_different_shapes(values, reference)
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


def pairwise_cosine_distances(rows: mx.array) -> mx.array:
    """Give, for every two rows, 1 less the cosine of the angle between them.

    The distance between row i and row j is at (i, j) and at (j, i), and a row is 0 from
    itself. Each is worked out as `cosine_distances` does it, so the digits of a small
    distance are kept. A row of zeros has no direction, and its distances are not numbers.

    Nothing is evaluated here: the result is worked out when the caller asks for it.

    Args:
        rows: A floating-point array of shape (rows, size).

    Returns:
        An array of shape (rows, rows).

    Raises:
        ValueError: If the array is not two-dimensional.
    """
    if rows.ndim != 2:
        raise ValueError(
            f"distances are taken between the rows of a two-dimensional array, and this one "
            f"has shape {rows.shape}"
        )
    units = _unit_rows(rows)
    apart = mx.expand_dims(units, 1) - mx.expand_dims(units, 0)
    return mx.sum(mx.square(apart), axis=2) / 2


def source_of(name: str) -> str:
    """Give the recording an audio file is a form of, going by the name of the file.

    A file is named after its recording and its form, with a double underscore between the
    two, as in "jazz__stereo_48000.mp3". The source is what stands before the first double
    underscore. A name without one is a source by itself, so such a file is a form of no
    recording that another file is a form of.
    """
    return name.split(_FORM_DIVIDER, 1)[0]


def repeated(names: Sequence[str]) -> list[str]:
    """Give the names that more than one of some files has.

    The report tells the audio files apart by their names, and a check that is judged by
    the worst of its files keeps one number under each name. Two files of one name would
    share that number, the later one's taking the place of the earlier one's, so the script
    has to know of such names before it starts.

    Args:
        names: The name of each file.

    Returns:
        Every name that is given more than once, once, in the order the names were first
        given in.
    """
    return [name for name, count in Counter(names).items() if count > 1]


def same_name_problems(paths: Sequence[Path]) -> list[str]:
    """Say what is wrong with the audio files given, as far as their names go.

    The script turns away files that share a name, whatever folders they are in, since the
    report could not tell them apart. A path given twice is two files of one name.

    Args:
        paths: The path of each audio file, as it was given.

    Returns:
        A line, without a newline, for each name that `repeated` finds among the names of
        the files, in its order. The line gives the name and every path that ends in it,
        in the order the paths were given in. No line when the files are named apart.
    """
    problems = []
    for name in repeated([path.name for path in paths]):
        alike = ", ".join(str(path) for path in paths if path.name == name)
        problems.append(
            f"more than one audio file is named {name} ({alike}): the report tells the "
            "files apart by their names, so each needs a name of its own"
        )
    return problems


def frames_of(samples: int, *, hop: int) -> int:
    """Give how many frames the port makes of some samples: their number over `hop`, rounded up.

    This is the port's rule. Frame k is centred on sample k * hop, so there is a frame for
    every sample that is a whole number of hops into the track.
    """
    return -(-samples // hop)


def patches_of(frames: int, *, size: int, step: int) -> int:
    """Give how many patches of `size` frames, starting `step` apart, the port cuts of `frames`.

    This is the port's rule. Only whole patches are cut, so up to `step` - 1 frames at the
    end are in no patch, and fewer than `size` frames make none.
    """
    return max(0, 1 + (frames - size) // step)


def end_of_track_files(
    *, sample_rate: int, other_rate: int, hop: int, size: int, step: int, patches: int
) -> list[EndOfTrack]:
    """Give the lengths of three audio files that test how the end of a track is cut.

    A track seldom ends where a patch does: the frames after the last whole patch are in
    none. On a file with many such frames, a port that makes a frame too few or too many
    at the end cuts as many patches as the reference, and no check can tell. These files
    leave no such room. Each of them makes `patches` patches under the port's rules, as
    `frames_of` and `patches_of` give them, and one more or one less with one sample more
    or less:

    - The first holds the fewest samples that make the frames of `patches` patches, with
      no frame to spare. One sample fewer makes a frame fewer, and that a patch fewer.
    - The second holds the most samples that make `step` - 1 frames more. One sample more
      makes the frame that completes another patch.
    - The third is at `other_rate`, so the port and the reference resample it. Its length
      at `sample_rate` is not a whole number of samples, and lies just above the most
      samples that make a frame fewer than the first file has. So rounded down it makes a
      patch fewer than rounded up, and how the length is rounded decides the count.

    The three are named as forms of one recording, so that a check that looks for the
    nearest other recording of a file passes over the other two.

    Args:
        sample_rate: The rate the port and the reference work at, in samples a second.
        other_rate: The rate of the third file.
        hop: The number of samples from the start of one frame to the next.
        size: The number of frames in a patch.
        step: The number of frames from the start of one patch to the next.
        patches: How many patches each file makes, which is at least 1.

    Raises:
        ValueError: If the length of no file at `other_rate` is both above the most samples
            that make a frame fewer and short of a whole sample more, which is when
            `other_rate` is `sample_rate`, for one.
    """
    frames = size + step * (patches - 1)
    # The most samples at the rate of the port that make a frame fewer than `frames`.
    fewer = hop * (frames - 1)
    # The fewest samples at the other rate whose length at the rate of the port is above it.
    resampled = fewer * other_rate // sample_rate + 1
    if resampled * sample_rate % other_rate == 0:
        raise ValueError(
            f"no audio at {other_rate} samples a second resamples to between {fewer} and "
            f"{fewer + 1} samples at {sample_rate} samples a second"
        )
    return [
        EndOfTrack(
            name=f"{_END_OF_TRACK}{_FORM_DIVIDER}{sample_rate}_no_spare_frame.flac",
            sample_rate=sample_rate,
            samples=fewer + 1,
        ),
        EndOfTrack(
            name=f"{_END_OF_TRACK}{_FORM_DIVIDER}{sample_rate}_{step - 1}_spare_frames.flac",
            sample_rate=sample_rate,
            samples=hop * (frames + step - 1),
        ),
        EndOfTrack(
            name=f"{_END_OF_TRACK}{_FORM_DIVIDER}{other_rate}_resampled.flac",
            sample_rate=other_rate,
            samples=resampled,
        ),
    ]


def nearest_first(distances: Sequence[float], among: Sequence[int]) -> list[int]:
    """Put places in order of their distances, the nearest first.

    Args:
        distances: A distance for each place, counted from 0.
        among: The places to put in order. The others take no part.

    Returns:
        The places of `among`, from the one with the smallest distance to the one with the
        largest. Places with the same distance stay in the order they were given in.
    """
    return sorted(among, key=distances.__getitem__)


def nearest_recording(
    distances: Sequence[float], names: Sequence[str], *, place: int
) -> str | None:
    """Give the recording nearest to one file, among the recordings the file is not a form of.

    The nearest file is looked for among the files of other recordings, and the result is
    the recording of that file and not the file. So it does not change with which of the
    forms of a recording happens to be the nearest. Files at the same distance are taken in
    the order of their places.

    Args:
        distances: The distance of each file from the one file, by the place of the file.
        names: The name of each file, by its place. `source_of` reads the recording off it.
        place: The place of the one file.

    Returns:
        The recording, or `None` when every file is a form of the recording of the one file.

    Raises:
        ValueError: If there are not as many distances as names.
    """
    if len(distances) != len(names):
        raise ValueError(
            f"every file needs a distance and a name: there are {len(distances)} distances "
            f"and {len(names)} names"
        )
    sources = [source_of(name) for name in names]
    others = [other for other, source in enumerate(sources) if source != sources[place]]
    nearest = nearest_first(distances, others)[:1]
    return sources[nearest[0]] if nearest else None


def worst_of(numbers: Mapping[str, float | None]) -> tuple[float | None, str]:
    """Give the largest of some numbers for a check to be judged by, and what to say of it.

    A check judged by the largest of its numbers must not pass because one of them is
    missing. So there is a largest only when every number is known. A number is unknown
    when it is `None`, and when it is not a number, wherever it stands among the others:
    taken as they come, such a one would be passed over or not, going by its place.

    Args:
        numbers: The numbers, each under the name of what it belongs to.

    Returns:
        The largest number and the name it is under, which is the first given of those
        with that number. When a number is unknown, `None` and the words "has none" after
        the name of the first such number. When there are no numbers, `None` and the words
        "there is none".
    """
    known: dict[str, float] = {}
    for name, number in numbers.items():
        if number is None or math.isnan(number):
            return None, f"{name} has none"
        known[name] = number
    if not known:
        return None, "there is none"
    worst = max(known, key=known.__getitem__)
    return known[worst], worst


def worst_file_error(files: Sequence[SampleComparison]) -> tuple[float | None, str]:
    """Give the largest Euclidean error of the samples of a file, for the decoding to be judged by.

    A check judged by the worst file must not pass because a file has no error. So a file
    compared in no sample, or whose error is undefined or not a number, leaves the largest
    error undefined, as `worst_of` does.

    Args:
        files: The comparisons of the samples of the files against one way of loading them.

    Returns:
        What `worst_of` gives for the Euclidean errors of the files, by their names.
    """
    return worst_of(
        {file.name: None if file.error is None else file.error.euclidean for file in files}
    )


def spectrogram_key(
    error: float | None, unlike: Sequence[str], *, quantity: str
) -> tuple[float | None, str]:
    """Give the number the spectrogram check is judged by, and what to say it measures.

    The error is that of a spectrogram the script makes with the method's constants, since
    the method hands out only patches. It speaks for the method as long as the patches the
    method makes of each file have the values of that spectrogram. Where those of any file
    have not, the error is that of a spectrogram the method does not use, and the check
    must not pass by it however small it is.

    Args:
        error: The error measured, or `None` when it is undefined.
        unlike: The names of the files whose patches from the method have not the values
            of the spectrogram compared, in the order of the files.
        quantity: What the error measures, in words.

    Returns:
        The error and the quantity as they were given, when no file is named. Otherwise
        `None`, for the check to fail by, and the quantity followed by the first of the
        files named.
    """
    if not unlike:
        return error, quantity
    return None, f"{quantity} ({unlike[0]}: not the spectrogram of the method's patches)"


def report_passes(checks: Sequence[Check]) -> bool:
    """Say whether a report passes as a whole, which it does when no judged check fails."""
    return all(check.verdict is not Verdict.FAILS for check in checks)


def rank_correlation(values: Sequence[float], reference: Sequence[float]) -> float | None:
    """Measure how far two lists of numbers put their places in the same order.

    This is Kendall's rank correlation, in the form known as tau-a. Every two places make
    a pair. A pair agrees when the list that has the larger number at one of its places has
    it there in the other list too, and disagrees when the other list has it at the other
    place. A pair that is level in either list does neither. The result is the number of
    pairs that agree less the number that disagree, over the number of all pairs. So it is
    1 for lists in the same order, -1 for lists in opposite orders, and about 0 for orders
    that have nothing to do with each other. Only the order of the numbers counts, and not
    their sizes.

    Args:
        values: The numbers of one list.
        reference: The numbers of the other, as many, place for place.

    Returns:
        The correlation, or `None` for lists of fewer than two numbers, which have no pair.

    Raises:
        ValueError: If the lists have different lengths.
    """
    if len(values) != len(reference):
        raise ValueError(
            f"lists of different lengths cannot be compared place for place: the values "
            f"are {len(values)} and the reference is {len(reference)}"
        )
    count = len(values)
    pairs = count * (count - 1) // 2
    if not pairs:
        return None
    balance = sum(
        _sign(values[first] - values[second]) * _sign(reference[first] - reference[second])
        for first in range(count)
        for second in range(first + 1, count)
    )
    return balance / pairs


def compare_rankings(
    values: Sequence[float], reference: Sequence[float], *, place: int
) -> RankingComparison:
    """Compare the orders in which two versions have the other files about one file.

    Each version gives the distance of every file from the one file. The other files are
    put in order by those distances, the nearest first, files at the same distance in the
    order of their places. The one file itself is left out, whatever its distances.

    Args:
        values: The distance of each file from the one file in one version, by the place of
            the file among the files.
        reference: The same in the other version.
        place: The place of the one file.

    Raises:
        ValueError: If the two versions have different numbers of files.
    """
    if len(values) != len(reference):
        raise ValueError(
            f"rankings of different numbers of files cannot be compared: the values have "
            f"{len(values)} and the reference has {len(reference)}"
        )
    others = [other for other in range(len(values)) if other != place]
    ours, theirs = nearest_first(values, others), nearest_first(reference, others)
    return RankingComparison(
        same_nearest=ours[:1] == theirs[:1],
        same_first_three=ours[:_FIRST_FEW] == theirs[:_FIRST_FEW],
        correlation=rank_correlation(
            [values[other] for other in others], [reference[other] for other in others]
        ),
    )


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
        samples on either side, when the stretch, or all that it is laid against, is
        silent, which is to say all zeros, or when one of the two holds a sample that is
        not a number or is infinite, which leaves no shift that fits better than another.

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
    # A sample that is not a number shows in the largest value, as an infinite one does,
    # and nothing can be fitted to samples that hold one.
    if not (math.isfinite(laid_peak) and math.isfinite(under_peak)):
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
    # Without a mark that is a number, no shift fits, and none must be given as if it did.
    if not math.isfinite(best):
        return None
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

    An error that is not a number is not left out as a missing one is: it makes the typical
    error and the worst one not numbers either, wherever it stands among the others, and
    the first file with such an error is the worst. A check judged by either then fails,
    where the middle and the largest of the errors, taken as they come, would pass over
    such a one or not, going by its place.

    Args:
        name: What the files have in common.
        errors: The error of each file of the group, by the name of the file. A file whose
            error is `None` is counted, and takes no part otherwise.
    """
    known = {file: error for file, error in errors.items() if error is not None}
    if not known:
        return ErrorGroup(name=name, files=len(errors), typical=None, worst=None, worst_file=None)
    not_numbers = [file for file, error in known.items() if math.isnan(error)]
    worst_file = not_numbers[0] if not_numbers else max(known, key=known.__getitem__)
    return ErrorGroup(
        name=name,
        files=len(errors),
        typical=math.nan if not_numbers else median(known.values()),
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


def describe_commit(head: str | None, status: str | None) -> str:
    """Say which commit a repository is at, and whether it has changes not committed.

    Args:
        head: What `git rev-parse HEAD` printed in the repository, or `None` when git could
            not say, as when it is not installed or the folder is in no repository.
        status: What `git status --porcelain` printed there, or `None` when git could not
            say. It prints a line for each file changed, added or not tracked, and nothing
            when there is none.

    Returns:
        The commit, followed by "as committed" or by "with changes not committed". The word
        "unknown" when either of the two is `None`.
    """
    if head is None or status is None:
        return "unknown"
    state = "with changes not committed" if status.strip() else "as committed"
    return f"{head.strip()}, {state}"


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
            ("package commit", header.package_commit),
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
                    _number_cell(file.largest_difference),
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
                        _number_cell(peak, missing=_NONE)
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
                    *map(_number_cell, (group.typical, group.worst)),
                    _NOT_COMPARED if group.worst_file is None else group.worst_file,
                )
                for group in groups
            ),
        ]
    )


def format_vectors(files: Sequence[VectorComparison]) -> str:
    """Lay out the vectors of the files as a table, one row for each under two of headings.

    A row gives how many patches each version made, the distance of the port's vector from
    the reference's, end to end and then from the same samples, the two errors of the
    vector, the file of the nearest other recording with its distance, and the ratio of the
    first distance to that one. A distance from the same samples that was not worked out is
    printed as "not compared". For a file with no other recording, the file and its distance
    are printed as "none". A ratio there is none of is printed as "undefined".
    """
    return _table(
        [
            *_VECTOR_HEADINGS,
            *(
                (
                    file.name,
                    str(file.reference_patches),
                    str(file.port_patches),
                    format_number(file.distance),
                    _number_cell(file.same_samples_distance),
                    *_error_cells(file.error),
                    _NONE if file.nearest is None else file.nearest,
                    _number_cell(file.nearest_distance, missing=_NONE),
                    format_number(file.ratio),
                )
                for file in files
            ),
        ]
    )


def format_forms(pairs: Sequence[FormComparison]) -> str:
    """Lay out pairs of forms of a recording as a table, one row for each under two of headings.

    A row gives the two files, what sets them apart, the distance between the reference's
    vectors of the two, and the distance of the port's vector from the reference's for the
    first file and then for the second.
    """
    return _table(
        [
            *_FORM_HEADINGS,
            *(
                (
                    pair.first,
                    pair.second,
                    pair.differ_in,
                    *map(
                        format_number,
                        (pair.reference_distance, pair.first_distance, pair.second_distance),
                    ),
                )
                for pair in pairs
            ),
        ]
    )


def format_summary(checks: Sequence[Check]) -> str:
    """Give one line for each check: what it measures, the number, the limit and the verdict.

    A line has the name of the check, what its key number measures, the number, the limit
    as "at most" and the limit or "no limit" without one, and the verdict. The lines are in
    the order of `checks`. When there is no check, one line says so.
    """
    if not checks:
        return "no check was recorded\n"
    return _table(
        [
            (
                check.name,
                check.quantity,
                format_number(check.number),
                _NO_LIMIT if check.limit is None else _limit(check.limit),
                check.verdict.value,
            )
            for check in checks
        ]
    )


def format_result(checks: Sequence[Check]) -> str:
    """Give the overall result as one line: whether the report passes, and three counts.

    The counts are of the judged checks that pass, of those that fail, and of the checks
    that are not judged.
    """
    verdicts = [check.verdict for check in checks]
    overall = Verdict.PASSES if report_passes(checks) else Verdict.FAILS
    return (
        f"Result: {overall.value}. Judged lines that pass: {verdicts.count(Verdict.PASSES)}, "
        f"that fail: {verdicts.count(Verdict.FAILS)}. Lines not judged: "
        f"{verdicts.count(Verdict.NOT_JUDGED)}.\n"
    )


def format_report(
    header: Header, inputs: Sequence[InputFile], checks: Sequence[Check], *, about_limits: str
) -> str:
    """Put a whole report together.

    Under its title the report has the header, the table of the inputs and the summary:
    what the report has to say about its limits, the lines of the checks, and the overall
    result. Then comes the detail of each check in a section of its own, in the order of
    `checks`. The section of a judged check says first what its limit is and how the check
    went.

    Args:
        header: What the report was made with.
        inputs: The audio files the versions were compared on.
        checks: The checks, in the order to show them in.
        about_limits: What a limit of this report is and is not, as lines of text with a
            newline at the end.
    """
    summary = "\n".join([about_limits, format_summary(checks), format_result(checks)])
    sections = [
        _section(_TITLE, "=", format_header(header)),
        _section("Inputs", "-", format_inputs(inputs)),
        _section("Summary", "-", summary),
        *(_section(check.name, "-", _judgement(check) + check.detail) for check in checks),
    ]
    return "\n".join(sections)


def _limit(limit: float | int) -> str:
    """Give a limit as the report prints it."""
    return f"at most {format_number(limit)}"


def _judgement(check: Check) -> str:
    """Give what the section of a judged check says first, and nothing for any other check.

    It is what the key number measures, the number beside its limit and the verdict, with
    an empty line after them.
    """
    if check.limit is None:
        return ""
    return (
        f"The number judged: {check.quantity}.\n"
        f"It is {format_number(check.number)} and may be {_limit(check.limit)}: the check "
        f"{check.verdict.value}.\n"
        "\n"
    )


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


def _sign(number: float) -> int:
    """Give 1 for a number above zero, -1 for one below, and 0 for zero."""
    return (number > 0) - (number < 0)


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


def _number_cell(number: float | None, *, missing: str = _NOT_COMPARED) -> str:
    """Give a number as its cell of a table, or `missing` where there is no number to give."""
    return missing if number is None else format_number(number)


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

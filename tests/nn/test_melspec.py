"""The three steps from samples to a log-mel spectrogram that are tested here.

The mel filterbank is the weights that gather the bins of a spectrum into mel bands. It has
a row for each band and a column for each bin of the spectrum. A row is a triangle over
frequency: zero up to the band's lower edge, a straight rise to a peak, a straight fall to
zero at the upper edge. The edges of all the bands are equally spaced on the Slaney mel
scale, each band reaching from one edge to the next but one, with its peak on the edge
between. Every triangle is given the height that makes its area 1.

The short-time power spectrum is the power in each frequency bin of each frame of a track.
The frames overlap and are centred a hop apart, the first on sample 0, with zeros where a
frame reaches past either end of the track. Each is multiplied by a symmetric Hann window
and transformed, and the power is the squared magnitude of the transform, not scaled.

The log-mel spectrogram puts the two together. The power in the bins of each frame is
gathered into bands by a filterbank, which gives the energy of each band, and the energy is
then compressed: a value is log10(1 + 10000 * energy), which is 0 where there is no energy.
"""

import math
from collections.abc import Callable
from concurrent.futures import Future
from itertools import pairwise

import mlx.core as mx
import pytest

from mlx_music_similarity._mlx import to_float, to_list
from mlx_music_similarity.nn._melspec import (
    _edge_frequencies,
    log_mel_spectrogram,
    mel_filterbank,
    power_spectrum,
)

# The types of the helpers that the conftest files hand out.
type IsEvaluated = Callable[[mx.array], bool]
type StartCall = Callable[[Callable[[], object]], Future[object]]

# A filterbank of full size: 96 bands from 0 to 8,000 Hz over the 257 bins that a frame of
# 512 samples at 16,000 Hz has. Its bins are 16,000 / 512 = 31.25 Hz apart.
BANDS = 96
BINS = 257
SAMPLE_RATE = 16_000
LOWEST = 0.0
HIGHEST = 8_000.0
BIN_SPACING = 31.25

# No weight of the full-size filterbank is above 0.033, and float32 rounds a value of that
# size by less than 2e-9. This allows for a sum of a few such roundings.
ROUNDING = 2e-8

# The edges are worked out in double precision, which is far finer than this.
EDGE_TOLERANCE = 1e-9

# The frames of full size: 512 samples, a new one every 256, which gives the 257 bins above.
FRAME = 512
HOP = 256

# Frames small enough to follow by hand: 8 samples, which gives 5 bins.
SMALL_FRAME = 8
SMALL_HOP = 4
SMALL_BINS = 5

# No power of the small frames is above 12.25, and float32 rounds a value of that size by
# less than 1e-6. This allows for the roundings of a transform of 8 values.
POWER_TOLERANCE = 1e-5

# No value of the small spectrogram worked out by hand below is above 2, and float32 rounds a
# value of that size by less than 2e-7. This allows for the roundings on the way to it.
LOG_TOLERANCE = 1e-5

# How long a call on a thread of its own may take, in seconds. It takes a moment unless the
# test or the code it tests is broken.
TIMEOUT = 10.0


def slaney_mel(hz: float) -> float:
    """Return where a frequency lies on the Slaney mel scale, from its published definition.

    The scale is the one of the filterbank in Slaney's Auditory Toolbox, counted from 0 Hz:
    a mel is 200/3 Hz up to 1,000 Hz, which is therefore 15 mel, and from there on 27 mel
    is a factor of 6.4 in frequency.
    """
    if hz < 1_000.0:
        return hz * 3.0 / 200.0
    return 15.0 + 27.0 * math.log(hz / 1_000.0, 6.4)


def full_size() -> mx.array:
    """Return the full-size filterbank."""
    return mel_filterbank(
        bands=BANDS, bins=BINS, sample_rate=SAMPLE_RATE, lowest=LOWEST, highest=HIGHEST
    )


def rows_of(table: mx.array) -> list[list[float]]:
    """Return a two-dimensional array as a list for each row.

    A row is a band of a filterbank, or a frame of a power spectrum.
    """
    return [to_list(row, float) for row in table]


def hann(index: int, size: int) -> float:
    """Return one value of the symmetric Hann window of `size` values, from its definition.

    The window is a single arch of a cosine, lifted to stand on zero: it is 0 at its first
    value and at its last, and it reads the same from either end.
    """
    return 0.5 - 0.5 * math.cos(2.0 * math.pi * index / (size - 1))


def small_spectrum(samples: list[float], *, hop: int = SMALL_HOP) -> list[list[float]]:
    """Return the power in each bin of each small frame of these samples."""
    return rows_of(power_spectrum(mx.array(samples), frame=SMALL_FRAME, hop=hop))


def full_size_spectrogram(samples: mx.array) -> mx.array:
    """Return the log-mel spectrogram of these samples, with frames and bands of full size."""
    return log_mel_spectrogram(samples, filterbank=full_size(), frame=FRAME, hop=HOP)


def test_filterbank_has_a_row_for_each_band_and_a_column_for_each_bin() -> None:
    assert full_size().shape == (BANDS, BINS)


def test_weights_are_float32() -> None:
    assert full_size().dtype == mx.float32


def test_no_weight_is_negative() -> None:
    assert to_float(full_size().min()) >= 0.0


def test_each_filter_is_a_triangle_between_its_edges() -> None:
    # Zero outside the band's edges, a straight rise from the lower edge to the peak, and a
    # straight fall from the peak to the upper edge.
    edges = _edge_frequencies(BANDS, LOWEST, HIGHEST)
    frequencies = [index * BIN_SPACING for index in range(BINS)]

    for band, row in enumerate(rows_of(full_size())):
        lower, peak, upper = edges[band : band + 3]
        outside = [w for f, w in zip(frequencies, row, strict=True) if f <= lower or f >= upper]
        rising = [w for f, w in zip(frequencies, row, strict=True) if lower <= f <= peak]
        falling = [w for f, w in zip(frequencies, row, strict=True) if peak <= f <= upper]
        rises = [after - before for before, after in pairwise(rising)]
        falls = [after - before for before, after in pairwise(falling)]

        assert outside == pytest.approx([0.0] * len(outside), abs=ROUNDING), band
        # A straight line climbs by the same amount from each bin to the next.
        assert all(rise > 0.0 for rise in rises), band
        assert rises == pytest.approx(rises[:1] * len(rises), abs=ROUNDING), band
        assert all(fall < 0.0 for fall in falls), band
        assert falls == pytest.approx(falls[:1] * len(falls), abs=ROUNDING), band


def test_each_filter_has_its_peak_between_the_peaks_of_its_neighbours() -> None:
    peaks = to_list(mx.argmax(full_size(), axis=1), int)

    assert all(before < after for before, after in pairwise(peaks))


def test_each_filter_has_unit_area() -> None:
    # The area under a triangle is taken over frequency in hertz. Bins only sample it: the
    # sum of a row times the distance between bins is the area as the bins see it. With bins
    # d Hz apart, and a triangle that rises over a Hz and falls over b Hz, the two differ by
    # at most d * d / (4 * a * b), since the sum goes wrong only at the three corners.
    #
    # The 257 bins of the full size are too coarse to show the area: the narrowest bands
    # rise over 31.1 Hz, which is less than the distance from one bin to the next. So the
    # same bands are sampled by 4,097 bins here, which are 8,000 / 4,096 Hz apart, and the
    # sum is within 1.953125 * 1.953125 / (4 * 31.1 * 31.1) of the area, just under 0.001.
    bins = 4_097
    spacing = 8_000.0 / 4_096.0
    tolerance = 1e-3
    weights = mel_filterbank(
        bands=BANDS, bins=bins, sample_rate=SAMPLE_RATE, lowest=LOWEST, highest=HIGHEST
    )

    areas = to_list(weights.sum(axis=1) * spacing, float)

    assert areas == pytest.approx([1.0] * BANDS, abs=tolerance)


def test_edges_are_equally_spaced_on_the_slaney_mel_scale() -> None:
    edges = _edge_frequencies(BANDS, LOWEST, HIGHEST)

    # 96 bands have 98 edges, since each band shares its edges with its neighbours.
    assert len(edges) == BANDS + 2
    assert edges[0] == pytest.approx(LOWEST, abs=EDGE_TOLERANCE)
    assert edges[-1] == pytest.approx(HIGHEST, abs=EDGE_TOLERANCE)
    mels = [slaney_mel(edge) for edge in edges]
    steps = [after - before for before, after in pairwise(mels)]
    step = (slaney_mel(HIGHEST) - slaney_mel(LOWEST)) / (BANDS + 1)
    assert steps == pytest.approx([step] * (BANDS + 1), abs=EDGE_TOLERANCE)


def test_small_filterbank_matches_weights_computed_by_hand() -> None:
    # Four bands from 200 to 1,000 Hz, over 9 bins at 2,000 samples a second.
    #
    # The bins are 2,000 / 2 / 8 = 125 Hz apart: 0, 125, 250, ..., 1,000 Hz.
    #
    # The whole range is on the straight part of the mel scale, where a mel is 200/3 Hz:
    # 200 Hz is 3 mel and 1,000 Hz is 15 mel. Four bands have six edges, so the edges are
    # (15 - 3) / 5 = 2.4 mel apart, which is 160 Hz: 200, 360, 520, 680, 840 and 1,000 Hz.
    #
    # Every triangle is 320 Hz wide, so its area is 1 at a height of 2 / 320 = 1/160. It
    # reaches that height over 160 Hz, so a weight is the distance in hertz from the nearer
    # of the band's two outer edges, times 1/160 / 160 = 1/25,600.
    unit = 1.0 / 25_600.0
    # The distances, with a column for each bin:
    #  0  125  250  375  500  625  750  875 1000 Hz
    distances = [
        # Edges 200, 360, 520: 250 - 200 = 50, 520 - 375 = 145, 520 - 500 = 20.
        [0, 0, 50, 145, 20, 0, 0, 0, 0],
        # Edges 360, 520, 680: 375 - 360 = 15, 500 - 360 = 140, 680 - 625 = 55.
        [0, 0, 0, 15, 140, 55, 0, 0, 0],
        # Edges 520, 680, 840: 625 - 520 = 105, 840 - 750 = 90.
        [0, 0, 0, 0, 0, 105, 90, 0, 0],
        # Edges 680, 840, 1000: 750 - 680 = 70, 1000 - 875 = 125, 1000 - 1000 = 0.
        [0, 0, 0, 0, 0, 0, 70, 125, 0],
    ]
    # The largest weight is 145/25,600, about 0.0057, which float32 rounds by less than 3e-10.
    tolerance = 1e-9

    weights = mel_filterbank(bands=4, bins=9, sample_rate=2_000, lowest=200.0, highest=1_000.0)

    assert weights.shape == (4, 9)
    for row, expected in zip(rows_of(weights), distances, strict=True):
        assert row == pytest.approx([distance * unit for distance in expected], abs=tolerance)


def test_half_a_minute_has_1875_frames_of_257_bins() -> None:
    # 30 seconds at 16,000 samples a second. The shape is known without any work being done.
    spectrum = power_spectrum(mx.zeros(480_000), frame=FRAME, hop=HOP)

    assert spectrum.shape == (1_875, BINS)


@pytest.mark.parametrize("samples", [1, 255, 256, 257, 512, 513, 480_000, 480_001, 3_840_000])
def test_number_of_frames_is_one_more_than_the_hops_from_half_a_frame_to_the_end(
    samples: int,
) -> None:
    spectrum = power_spectrum(mx.zeros(samples), frame=FRAME, hop=HOP)

    assert spectrum.shape[0] == 1 + math.ceil((samples - 256) / 256)


def test_power_is_float32() -> None:
    spectrum = power_spectrum(mx.ones(10), frame=SMALL_FRAME, hop=SMALL_HOP)

    assert spectrum.dtype == mx.float32


def test_first_frame_is_centred_on_sample_0() -> None:
    # A single 1 at sample 0. The first frame reaches from 4 samples before the track to
    # sample 3, so the 1 is its value 4, where the window is hann(4, 8). The transform of a
    # lone value has that value as its magnitude in every bin.
    #
    # The second frame reaches from sample 0 to sample 7, so the 1 is its value 0, where the
    # window is 0. Had the first frame started at sample 0 as well, it would give zeros too.
    lone = hann(4, SMALL_FRAME) ** 2

    first, second = small_spectrum([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    assert first == pytest.approx([lone] * SMALL_BINS, abs=POWER_TOLERANCE)
    assert second == pytest.approx([0.0] * SMALL_BINS, abs=POWER_TOLERANCE)


def test_frame_counts_as_zeros_what_it_lacks_at_either_end_of_the_track() -> None:
    # Ten samples of 1. Bin 0 of a frame is the square of the sum of its windowed values,
    # so here of the window values that fall on the track.
    #
    # The 8 values of the window add up to 3.5: the 8 halves make 4, and of the cosines the
    # first 7 are a full turn, which adds up to 0, and the last is 1, of which half is taken
    # off. The window reads the same from either end, so each half of it adds up to 1.75.
    #
    # Frame 0 is samples -4 to 3: only its second half is on the track.
    # Frame 1 is samples 0 to 7: all of it is.
    # Frame 2 is samples 4 to 11: all but its last two values, which are hann(6, 8) and 0.
    expected = [1.75**2, 3.5**2, (3.5 - hann(6, SMALL_FRAME)) ** 2]

    spectrum = small_spectrum([1.0] * 10)

    assert [frame[0] for frame in spectrum] == pytest.approx(expected, abs=POWER_TOLERANCE)


def test_window_is_the_symmetric_hann_window() -> None:
    # A single 1 at sample 8, with a new frame at every sample. Frame k reaches from sample
    # k - 4 to sample k + 3, so the 1 is value 12 - k of the frame: the last value of frame 5,
    # and one value earlier in each frame after it, down to the first value of frame 12. The
    # transform of a lone value has that value as its magnitude in every bin, so these eight
    # frames show the eight values of the window, squared, the last one first.
    samples = [0.0] * 17
    samples[8] = 1.0
    window = [hann(index, SMALL_FRAME) for index in reversed(range(SMALL_FRAME))]

    spectrum = small_spectrum(samples, hop=1)

    for frame, value in zip(spectrum[5:13], window, strict=True):
        assert frame == pytest.approx([value**2] * SMALL_BINS, abs=POWER_TOLERANCE)


def test_pure_1000_hz_tone_has_its_peak_in_bin_32() -> None:
    # One second of the tone. The bins are 31.25 Hz apart, and 1,000 / 31.25 = 32.
    tone = [math.sin(2.0 * math.pi * 1_000.0 * index / SAMPLE_RATE) for index in range(SAMPLE_RATE)]

    spectrum = power_spectrum(mx.array(tone), frame=FRAME, hop=HOP)

    peaks = to_list(mx.argmax(spectrum, axis=1), int)
    assert peaks == [round(1_000.0 / BIN_SPACING)] * spectrum.shape[0]


def test_silence_gives_zeros() -> None:
    spectrum = power_spectrum(mx.zeros(4_096), frame=FRAME, hop=HOP)

    # Exactly zero, in every bin of every frame.
    assert to_list(mx.any(spectrum != 0.0, axis=1), bool) == [False] * spectrum.shape[0]


def test_track_shorter_than_half_a_frame_has_one_frame() -> None:
    # Two samples of 1. The frame is samples -4 to 3, so they are its values 4 and 5.
    expected = (hann(4, SMALL_FRAME) + hann(5, SMALL_FRAME)) ** 2

    spectrum = small_spectrum([1.0, 1.0])

    assert len(spectrum) == 1
    assert spectrum[0][0] == pytest.approx(expected, abs=POWER_TOLERANCE)


def test_track_with_no_samples_has_no_frames() -> None:
    spectrum = power_spectrum(mx.zeros(0), frame=SMALL_FRAME, hop=SMALL_HOP)

    assert spectrum.shape == (0, SMALL_BINS)
    # Working it out raises nothing, and gives no values.
    assert to_list(spectrum.flatten(), float) == []


def test_spectrum_is_not_evaluated(is_evaluated: IsEvaluated) -> None:
    spectrum = power_spectrum(mx.ones(10), frame=SMALL_FRAME, hop=SMALL_HOP)

    assert not is_evaluated(spectrum)


def test_spectrum_can_be_made_and_evaluated_on_another_thread(start_call: StartCall) -> None:
    # The samples hold their values already, as those read from a file do, so they can be
    # handed to another thread. Everything else the spectrum needs is made on that thread.
    samples = mx.array([1.0] * 10)

    def bin_0_of_each_frame() -> list[float]:
        spectrum = power_spectrum(samples, frame=SMALL_FRAME, hop=SMALL_HOP)
        return [frame[0] for frame in rows_of(spectrum)]

    made = start_call(bin_0_of_each_frame).result(timeout=TIMEOUT)

    # The same ten samples of 1 as above.
    expected = [1.75**2, 3.5**2, (3.5 - hann(6, SMALL_FRAME)) ** 2]
    assert made == pytest.approx(expected, abs=POWER_TOLERANCE)


def test_half_a_minute_has_1875_frames_of_96_bands() -> None:
    # 30 seconds at 16,000 samples a second. The shape is known without any work being done.
    spectrogram = full_size_spectrogram(mx.zeros(480_000))

    assert spectrogram.shape == (1_875, BANDS)


def test_spectrogram_is_float32() -> None:
    spectrogram = full_size_spectrogram(mx.ones(1_024))

    assert spectrogram.dtype == mx.float32


def test_silence_maps_to_exactly_0() -> None:
    spectrogram = full_size_spectrogram(mx.zeros(4_096))

    # Exactly zero, in every band of every frame: not a small number in its place.
    assert to_list(mx.any(spectrogram != 0.0, axis=1), bool) == [False] * spectrogram.shape[0]


def test_value_is_log10_of_1_plus_10000_times_the_band_energy() -> None:
    # A single value at sample 0, in the small frames. The first frame reaches from 4 samples
    # before the track to sample 3, so the value is its value 4, where the window is
    # hann(4, 8). The value is chosen to be 0.01 once the window has been applied. The
    # transform of a lone value has that value as its magnitude in every bin, so the power is
    # 0.01 * 0.01 = 0.0001 in each of the 5 bins.
    #
    # The second frame reaches from sample 0 to sample 7, so the value is its value 0, where
    # the window is 0. Its power is 0 in every bin.
    samples = mx.array([0.01 / hann(4, SMALL_FRAME)] + [0.0] * 7)
    # Three bands over the 5 bins. In the first frame the energy of a band is 0.0001 times
    # the sum of its weights, and 10,000 times that is the sum of the weights.
    filterbank = mx.array(
        [
            # The sum is 1, and log10(1 + 1) = log10(2).
            [1.0, 0.0, 0.0, 0.0, 0.0],
            # The sum is 2 + 3 + 4 = 9, and log10(1 + 9) = 1.
            [0.0, 2.0, 3.0, 4.0, 0.0],
            # The sum is 9 + 90 = 99, and log10(1 + 99) = 2.
            [0.0, 0.0, 0.0, 9.0, 90.0],
        ]
    )

    spectrogram = log_mel_spectrogram(
        samples, filterbank=filterbank, frame=SMALL_FRAME, hop=SMALL_HOP
    )

    first, second = rows_of(spectrogram)
    assert first == pytest.approx([math.log10(2.0), 1.0, 2.0], abs=LOG_TOLERANCE)
    # No energy in any band: log10(1 + 0) = 0.
    assert second == pytest.approx([0.0, 0.0, 0.0], abs=LOG_TOLERANCE)


def test_doubling_the_input_level_raises_every_non_zero_value() -> None:
    # 2,048 samples of silence, and then 2,048 of a 1,000 Hz tone. Frame k reaches from
    # sample 256 * k - 256 to sample 256 * k + 255, so frames 0 to 7 lie in the silence and
    # frames 8 to 15 reach into the tone.
    turn = 2.0 * math.pi
    tone = [0.25 * math.sin(turn * 1_000.0 * index / SAMPLE_RATE) for index in range(2_048)]
    samples = mx.array([0.0] * 2_048 + tone)

    quiet = to_list(full_size_spectrogram(samples).flatten(), float)
    loud = to_list(full_size_spectrogram(2.0 * samples).flatten(), float)

    # The values are compared one by one, each with the value of the same band of the same
    # frame. A zero is meant exactly: silence is still silence at twice the level.
    pairs = list(zip(quiet, loud, strict=True))
    silent = [(before, after) for before, after in pairs if before == 0.0]
    sounding = [(before, after) for before, after in pairs if before != 0.0]
    # The 8 frames in the silence have 96 values each, and there are values of both kinds.
    assert len(silent) >= 8 * BANDS
    assert len(sounding) > 0
    assert all(after == 0.0 for before, after in silent)
    assert all(after > before for before, after in sounding)


def test_spectrogram_is_not_evaluated_when_it_is_returned(is_evaluated: IsEvaluated) -> None:
    spectrogram = full_size_spectrogram(mx.ones(1_024))

    assert not is_evaluated(spectrogram)


def test_spectrogram_can_be_made_on_another_thread_with_a_filterbank_made_on_this_one(
    start_call: StartCall,
) -> None:
    # The filterbank is made once, on this thread, and used by every thread that makes a
    # spectrogram. It holds its values from the start, as the samples do, so both can be
    # handed over. Everything else the spectrogram needs is made on the other thread.
    filterbank = mx.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 3.0, 4.0, 0.0],
            [0.0, 0.0, 0.0, 9.0, 90.0],
        ]
    )
    samples = mx.array([0.01 / hann(4, SMALL_FRAME)] + [0.0] * 7)

    def first_frame() -> list[float]:
        spectrogram = log_mel_spectrogram(
            samples, filterbank=filterbank, frame=SMALL_FRAME, hop=SMALL_HOP
        )
        return rows_of(spectrogram)[0]

    made = start_call(first_frame).result(timeout=TIMEOUT)

    # The same lone value and the same three bands as in the test of the value above.
    assert made == pytest.approx([math.log10(2.0), 1.0, 2.0], abs=LOG_TOLERANCE)

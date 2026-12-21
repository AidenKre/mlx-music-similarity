"""The steps from the samples of a track to its log-mel spectrogram.

There are three: the weights that gather the bins of a spectrum into mel bands, the power
in each bin of each short frame of a track, and the spectrogram itself, which is that power
gathered into the bands and compressed by a logarithm.

The mel scale used is the Slaney one, which is the spacing of the filters in Malcolm
Slaney's Auditory Toolbox counted from 0 Hz: a mel is 200/3 Hz up to 1,000 Hz, and from
there on 27 mel is a factor of 6.4 in frequency.
"""

import math

import mlx.core as mx

# Up to the bend the scale is a straight line through 0 Hz.
_HZ_PER_MEL = 200.0 / 3.0
_BEND_HZ = 1_000.0
_BEND_MEL = _BEND_HZ / _HZ_PER_MEL
# Above the bend it is a logarithm: this many mel to each factor of e in frequency.
_MEL_PER_LOG = 27.0 / math.log(6.4)

# What the energy of a band is multiplied by before 1 is added and the logarithm taken.
_GAIN = 10_000.0
# A logarithm to base 10 is this many times the natural logarithm of the same number.
_LOG10_PER_LOG = 1.0 / math.log(10.0)


def mel_filterbank(
    *, bands: int, bins: int, sample_rate: int, lowest: float, highest: float
) -> mx.array:
    """Return the weights that gather the bins of a spectrum into mel bands.

    Each band is a triangle over frequency in hertz: zero up to its lower edge, a straight
    rise to its peak, and a straight fall to zero at its upper edge. The edges of all the
    bands are equally spaced on the Slaney mel scale from `lowest` to `highest`. A band
    reaches from one edge to the next but one and has its peak on the edge between, so it
    overlaps each neighbour by half. The height of a triangle is 2 over its width in hertz,
    which makes the area under it 1. A weight is the height of the band's triangle at the
    frequency of the bin.

    The weights are worked out in double precision and rounded to float32 at the end.

    Args:
        bands: The number of mel bands.
        bins: The number of bins of the spectrum, evenly spaced from 0 Hz to half the
            sample rate, both included. A frame of n samples, n even, has n / 2 + 1 bins.
        sample_rate: The number of samples in a second of the audio.
        lowest: The lower edge of the first band, in hertz.
        highest: The upper edge of the last band, in hertz.

    Returns:
        A float32 array of shape (bands, bins). Multiplying it by a column of the power in
        each bin gives the power in each band.
    """
    edges = _edge_frequencies(bands, lowest, highest)
    spacing = sample_rate / 2 / (bins - 1)
    frequencies = [index * spacing for index in range(bins)]
    return mx.array(
        [
            [_triangle(frequency, *edges[band : band + 3]) for frequency in frequencies]
            for band in range(bands)
        ],
        dtype=mx.float32,
    )


def power_spectrum(samples: mx.array, *, frame: int, hop: int) -> mx.array:
    """Return the power in each frequency bin of each short frame of a track.

    The frames overlap when `hop` is less than `frame`. Frame k is centred on sample
    k * hop: it starts frame // 2 samples before it. So the first frame is centred on
    sample 0, and there is a frame for every sample that is a whole number of hops into
    the track. Where a frame reaches before the start of the track or past its end, it is
    filled with zeros.

    Each frame is multiplied by the symmetric Hann window, which is not scaled to any sum,
    and transformed. The power in a bin is the squared magnitude of the transform there,
    not scaled either.

    Nothing is evaluated here: the result is worked out when the caller asks for it.

    Args:
        samples: The samples of one channel, as a one-dimensional float32 array.
        frame: The number of samples in a frame, which is at least 2.
        hop: The number of samples from the start of one frame to the start of the next,
            which is at least 1.

    Returns:
        A float32 array of shape (frames, bins). The bins are evenly spaced from 0 Hz to
        half the sample rate, both included, so there are frame // 2 + 1 of them. The
        number of frames is the number of samples over `hop`, rounded up, so a track with
        no samples has none.
    """
    count = samples.shape[0]
    frames = (count + hop - 1) // hop
    # With this many zeros on either side, no frame reaches outside the array: the last
    # one starts no later than where the last sample of the track would be without the
    # zeros in front, and from there on the array has at least one frame's length left.
    padded = mx.pad(samples, frame // 2)
    # The frames share the samples they have in common: each row starts `hop` values after
    # the one before, and steps through the array one value at a time.
    cut = mx.as_strided(padded, shape=(frames, frame), strides=(hop, 1))
    return mx.square(mx.abs(mx.fft.rfft(cut * _hann_window(frame))))


def log_mel_spectrogram(
    samples: mx.array, *, filterbank: mx.array, frame: int, hop: int
) -> mx.array:
    """Return the log-mel spectrogram of a track: how loud each mel band is in each frame.

    The track is cut into frames and the power in each bin of each frame is found as
    `power_spectrum` does it. The energy of a band in a frame is the sum over the bins of the
    band's weight for the bin times the power there. A value of the spectrogram is
    log10(1 + 10000 * energy), so a band with no energy has the value 0, exactly, and no
    value is negative.

    The filterbank is handed in so that it is made once and not again for every track.
    Tracks are worked on by several threads at a time, which may all be given the same
    filterbank as long as it holds its values already. One returned by `mel_filterbank` does.

    Nothing is evaluated here: the result is worked out when the caller asks for it.

    Args:
        samples: The samples of one channel, as a one-dimensional float32 array.
        filterbank: The weights that gather the bins into bands, as a float32 array of shape
            (bands, bins), where bins is frame // 2 + 1.
        frame: The number of samples in a frame, which is at least 2.
        hop: The number of samples from the start of one frame to the start of the next,
            which is at least 1.

    Returns:
        A float32 array of shape (frames, bands), with as many frames as `power_spectrum`
        gives for the same samples and hop.
    """
    energy = power_spectrum(samples, frame=frame, hop=hop) @ filterbank.T
    # Adding 1 to a number far below 1 rounds most of it away, so the logarithm of 1 plus
    # the number is taken in one step, which keeps small energies and gives exactly 0 at 0.
    return mx.log1p(_GAIN * energy) * _LOG10_PER_LOG


def _hann_window(size: int) -> mx.array:
    """Return the symmetric Hann window of `size` values.

    It is one arch of a cosine, lifted to stand on zero: 0 at its first value and at its
    last, and the same read from either end. It is made from Python numbers, so it holds
    its values from the start and can be used on any thread.
    """
    turn = 2.0 * math.pi
    return mx.array(
        [0.5 - 0.5 * math.cos(turn * index / (size - 1)) for index in range(size)],
        dtype=mx.float32,
    )


def _edge_frequencies(bands: int, lowest: float, highest: float) -> list[float]:
    """Return the edges of the bands in hertz, from `lowest` up to `highest`.

    There are two more edges than bands, equally spaced on the mel scale.
    """
    first = _hz_to_mel(lowest)
    step = (_hz_to_mel(highest) - first) / (bands + 1)
    return [_mel_to_hz(first + step * index) for index in range(bands + 2)]


def _triangle(frequency: float, lower: float, peak: float, upper: float) -> float:
    """Return the height at `frequency` of the triangle of area 1 with these three corners.

    The triangle stands on the frequency axis from `lower` to `upper`, with its top at `peak`.
    """
    if not lower < frequency < upper:
        return 0.0
    height = 2.0 / (upper - lower)
    if frequency <= peak:
        return height * (frequency - lower) / (peak - lower)
    return height * (upper - frequency) / (upper - peak)


def _hz_to_mel(hz: float) -> float:
    """Return where a frequency in hertz lies on the Slaney mel scale."""
    if hz < _BEND_HZ:
        return hz / _HZ_PER_MEL
    return _BEND_MEL + _MEL_PER_LOG * math.log(hz / _BEND_HZ)


def _mel_to_hz(mel: float) -> float:
    """Return the frequency in hertz at a point on the Slaney mel scale."""
    if mel < _BEND_MEL:
        return mel * _HZ_PER_MEL
    return _BEND_HZ * math.exp((mel - _BEND_MEL) / _MEL_PER_LOG)

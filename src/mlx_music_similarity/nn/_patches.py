"""Cutting a spectrogram into patches.

A network that reads spectrograms takes a fixed number of frames at a time, and a track has
many more. So the spectrogram of a track is cut into patches of that many frames, which may
overlap, and the network works on each patch by itself.
"""

import mlx.core as mx


def cut_into_patches(spectrogram: mx.array, *, size: int, step: int) -> mx.array:
    """Return the patches of a spectrogram: runs of `size` frames that start `step` apart.

    Patch i is frames step * i to step * i + size - 1, with every band of each. The patches
    overlap when `step` is less than `size`. The last patch is the last one that the
    spectrogram has all the frames of, so up to step - 1 frames at the end are in no patch,
    and a spectrogram with fewer than `size` frames has no patches.

    Nothing is evaluated here: the result is worked out when the caller asks for it.

    Args:
        spectrogram: An array of shape (frames, bands).
        size: The number of frames in a patch, which is at least 1.
        step: The number of frames from the start of one patch to the start of the next,
            which is at least 1.

    Returns:
        An array of shape (patches, size, bands), of the same type as the spectrogram. The
        number of patches is 1 + (frames - size) // step when there are at least `size`
        frames, and 0 otherwise.
    """
    frames = spectrogram.shape[0]
    # With fewer frames than one patch the division rounds down to -1 or below.
    count = max(0, 1 + (frames - size) // step)
    # A row for each patch, holding the numbers of its frames. The last patch starts
    # step * (count - 1) frames in, which is at most frames - size, so no number is past
    # the last frame.
    held = step * mx.arange(count)[:, None] + mx.arange(size)
    return mx.take(spectrogram, held, axis=0)

"""Cutting a spectrogram into the overlapping patches that a network works on.

A spectrogram has a row for each frame of a track and a column for each band. A patch is a
run of `size` frames in a row, with every band of each. A new patch starts every `step`
frames, so patch i is frames step * i to step * i + size - 1, and the patches overlap when
the step is less than the size. Frames at the end of the track that do not fill a patch are
left out, and a track with fewer frames than one patch has no patches.
"""

from collections.abc import Callable
from concurrent.futures import Future

import mlx.core as mx
import pytest

from mlx_music_similarity._mlx import to_list
from mlx_music_similarity.nn._patches import cut_into_patches

# The types of the helpers that the conftest files hand out.
type IsEvaluated = Callable[[mx.array], bool]
type StartCall = Callable[[Callable[[], object]], Future[object]]

# The patches of full size: 128 frames of 96 bands, starting 62 frames apart.
SIZE = 128
STEP = 62
BANDS = 96

# Patches small enough to follow by hand: 3 frames of 2 bands, starting 2 frames apart.
SMALL_SIZE = 3
SMALL_STEP = 2
SMALL_BANDS = 2

# The patches of seven small frames, numbered as `numbered` does it, a list for each patch
# with its frames one after another. Seven frames are a first patch and two steps more, so
# the last patch ends on the last frame.
PATCHES_OF_SEVEN_FRAMES = [
    # Frames 0, 1 and 2.
    [0.0, 1.0, 10.0, 11.0, 20.0, 21.0],
    # Frames 2, 3 and 4.
    [20.0, 21.0, 30.0, 31.0, 40.0, 41.0],
    # Frames 4, 5 and 6.
    [40.0, 41.0, 50.0, 51.0, 60.0, 61.0],
]

# Cutting moves values and works nothing out, and every value used here is a whole number
# that float32 holds exactly. Two values that differ are at least 1 apart, so any tolerance
# well below that tells them apart.
TOLERANCE = 1e-6

# How long a call on a thread of its own may take, in seconds. It takes a moment unless the
# test or the code it tests is broken.
TIMEOUT = 10.0


def numbered(frames: int) -> mx.array:
    """Return a small spectrogram whose values say where they are: 10 * frame + band.

    It is the result of a sum that has not been worked out, as the spectrogram of a track is
    when it is cut.
    """
    return 10.0 * mx.arange(frames)[:, None] + mx.arange(SMALL_BANDS)


def full_size(frames: int) -> mx.array:
    """Return a spectrogram of 96 bands in which every value is the number of its frame."""
    return mx.arange(frames)[:, None] + mx.zeros((1, BANDS))


def cut_small(spectrogram: mx.array) -> mx.array:
    """Return the small patches of a spectrogram."""
    return cut_into_patches(spectrogram, size=SMALL_SIZE, step=SMALL_STEP)


def cut_full_size(spectrogram: mx.array) -> mx.array:
    """Return the patches of full size of a spectrogram."""
    return cut_into_patches(spectrogram, size=SIZE, step=STEP)


def values_of_each(patches: mx.array) -> list[list[float]]:
    """Return a list for each patch: the values of its frames, one frame after another."""
    return [to_list(patch.flatten(), float) for patch in patches]


@pytest.mark.parametrize(
    ("frames", "count"),
    [
        # One patch needs 128 frames, and each further one 62 more: the second 190.
        (128, 1),
        (189, 1),
        (190, 2),
        # Half a minute of audio, and four minutes.
        (1_875, 29),
        (15_000, 240),
    ],
)
def test_number_of_patches_is_one_more_than_the_whole_steps_that_fit_after_the_first_patch(
    frames: int, count: int
) -> None:
    # The shape is known without any work being done.
    assert cut_full_size(full_size(frames)).shape[0] == count


def test_each_patch_is_128_frames_by_96_bands() -> None:
    assert cut_full_size(full_size(1_875)).shape == (29, SIZE, BANDS)


def test_patch_i_of_full_size_starts_at_frame_62_times_i() -> None:
    patches = cut_full_size(full_size(1_875))

    # Every value is the number of its frame, so the first frame of a patch shows where the
    # patch starts, in each of its bands.
    for index, first_frame in enumerate(patches[:, 0, :]):
        expected = [float(STEP * index)] * BANDS
        assert to_list(first_frame, float) == pytest.approx(expected, abs=TOLERANCE), index


def test_patch_i_holds_the_frames_from_step_times_i_on() -> None:
    patches = cut_small(numbered(7))

    assert patches.shape == (3, SMALL_SIZE, SMALL_BANDS)
    for patch, expected in zip(values_of_each(patches), PATCHES_OF_SEVEN_FRAMES, strict=True):
        assert patch == pytest.approx(expected, abs=TOLERANCE)


def test_leftover_frames_are_discarded() -> None:
    # Eight frames are one more than the seven that three patches take up, and a fourth
    # patch would need nine. So frame 7 is in no patch: the patches are those of the first
    # seven frames.
    patches = cut_small(numbered(8))

    assert patches.shape == (3, SMALL_SIZE, SMALL_BANDS)
    for patch, expected in zip(values_of_each(patches), PATCHES_OF_SEVEN_FRAMES, strict=True):
        assert patch == pytest.approx(expected, abs=TOLERANCE)


@pytest.mark.parametrize("frames", [0, 1, 127])
def test_fewer_frames_than_one_patch_give_no_patches(frames: int) -> None:
    patches = cut_full_size(full_size(frames))

    assert patches.shape == (0, SIZE, BANDS)
    # Working it out raises nothing, and gives no values.
    assert to_list(patches.flatten(), float) == []


def test_patches_are_not_evaluated_when_they_are_returned(is_evaluated: IsEvaluated) -> None:
    patches = cut_small(numbered(7))

    assert not is_evaluated(patches)


def test_patches_can_be_made_and_evaluated_on_another_thread_from_a_spectrogram_not_yet_evaluated(
    start_call: StartCall, is_evaluated: IsEvaluated
) -> None:
    def patches_of_seven_frames() -> list[list[float]]:
        # An array that has not been worked out can only be worked out on the thread that
        # made it, so the spectrogram is made here, as that of a track is made on the thread
        # that cuts it.
        spectrogram = numbered(7)
        assert not is_evaluated(spectrogram)
        return values_of_each(cut_small(spectrogram))

    made = start_call(patches_of_seven_frames).result(timeout=TIMEOUT)

    assert isinstance(made, list)
    for patch, expected in zip(made, PATCHES_OF_SEVEN_FRAMES, strict=True):
        assert patch == pytest.approx(expected, abs=TOLERANCE)

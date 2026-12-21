"""The Discogs-EffNet method: its setting, what it declares, and its three jobs.

No test here has the weights the method was made for, and none decodes anything. Where the
network is needed, a helper has drawn weights at random and written them where the method
looks for its file, in a cache folder of the test's own, and the method loads them from
there. How a file of weights is loaded, and what happens when it is not there or does not
fit, has tests of its own. The samples are made here: a steady tone, or silence with one
sample that is not zero.

The numbers of the method that the tests count with:

- The audio is mono at 16,000 samples a second.
- A frame of the spectrogram is 512 samples, and there is one for every 256 samples of the
  track that have begun: n samples give n / 256 frames, rounded up.
- A patch is 128 frames of 96 bands, and a new one starts every 62 frames: f frames give
  1 + (f - 128) // 62 patches, and none when f is below 128.
- A track is silent when no sample is as large as 0.0001, whatever its sign.
"""

import gc
import math
import struct
import weakref
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest

from mlx_music_similarity import AnalysisError, MissingWeightsError
from mlx_music_similarity._mlx import to_float, to_list
from mlx_music_similarity.audio._spec import AudioSpec
from mlx_music_similarity.methods import DiscogsEffnet
from mlx_music_similarity.methods._base import DEFAULT_METHOD_NAME, find_method, rebuild_method
from mlx_music_similarity.nn._efficientnet import EfficientNetB0
from mlx_music_similarity.nn._melspec import log_mel_spectrogram, mel_filterbank
from mlx_music_similarity.nn._patches import cut_into_patches
from mlx_music_similarity.pipeline._runner import analyze_tracks

# The types of the helpers that the conftest files hand out.
type IsEvaluated = Callable[[mx.array], bool]
type StartCall = Callable[[Callable[[], object]], Future[object]]
type SomePatches = Callable[[int], mx.array]

# How long a wait on another thread may take, in seconds. Nothing here takes more than a
# moment or two, so this only decides how soon a broken test fails.
TIMEOUT = 60.0

SAMPLE_RATE = 16_000
THIRTY_SECONDS = 30 * SAMPLE_RATE
# 128 frames take more than 127 * 256 = 32,512 samples, since 32,512 samples give exactly
# 127 frames. So 32,513 samples, a little over 2.03 seconds, are the fewest that give a patch.
SHORTEST = 127 * 256 + 1

# A value of a spectrogram is below 10, and float32 values that size are about 1e-6 apart.
# This allows for rounding and for nothing else.
TOLERANCE = 1e-4
# With weights drawn at random the values of an embedding are tiny, far below any fixed
# tolerance. So embeddings are compared by how far apart they are for their size.
RELATIVE_TOLERANCE = 1e-5
# The values combined by hand below are whole numbers, and so is what each rule makes of
# them. float32 holds those exactly, so this only allows for rounding in the comparison.
EXACT_TOLERANCE = 1e-6


def tone(count: int, *, hertz: float = 440.0, peak: float = 0.5) -> mx.array:
    """Return `count` samples of a steady tone, holding their values, as a decoder gives them."""
    samples = peak * mx.sin(mx.arange(count) * (2.0 * math.pi * hertz / SAMPLE_RATE))
    mx.eval(samples)
    return samples


def silence(count: int) -> mx.array:
    """Return `count` samples that are all zero, holding their values."""
    samples = mx.zeros(count)
    mx.eval(samples)
    return samples


def spike(value: float) -> mx.array:
    """Return samples for exactly one patch that are all zero but for one, which is `value`."""
    samples = silence(SHORTEST)
    samples[SHORTEST // 2] = value
    mx.eval(samples)
    return samples


def as_float32(value: float) -> float:
    """Return the float32 number nearest to `value`."""
    return float(struct.unpack("<f", struct.pack("<f", value))[0])


def float32_below(value: float) -> float:
    """Return the largest float32 number that is less than the one nearest to `value`.

    The bits of a positive float32 number, read as a whole number, go up by one from each
    number to the next. So the number before is the one whose bits are one less.
    """
    (bits,) = struct.unpack("<I", struct.pack("<f", value))
    return float(struct.unpack("<f", struct.pack("<I", bits - 1))[0])


# The threshold as the method has to see it, in float32, and the number just under it.
THRESHOLD = as_float32(0.0001)
JUST_BELOW = float32_below(0.0001)


@contextmanager
def watched_evaluations() -> Iterator[list[list[weakref.ref[mx.array]]]]:
    """Give a list that every evaluation asked of MLX inside the block adds an entry to.

    Each evaluation is carried out. Its entry is the arrays that were handed over for it,
    each as a weak reference, so that the list keeps none of them alive.
    """
    asked: list[list[weakref.ref[mx.array]]] = []
    evaluate = mx.eval

    def watched_eval(*arrays: object) -> None:
        asked.append([weakref.ref(array) for array in arrays if isinstance(array, mx.array)])
        evaluate(*arrays)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mx, "eval", watched_eval)
        yield asked


def spectrogram_patches(samples: mx.array) -> mx.array:
    """Return the patches of `samples`, put together from the building blocks one by one."""
    filterbank = mel_filterbank(
        bands=96, bins=257, sample_rate=SAMPLE_RATE, lowest=0.0, highest=8_000.0
    )
    spectrogram = log_mel_spectrogram(samples, filterbank=filterbank, frame=512, hop=256)
    return cut_into_patches(spectrogram, size=128, step=62)


def furthest_apart(first: mx.array, second: mx.array) -> float:
    """Return the largest difference between two arrays of one shape, value by value."""
    assert first.shape == second.shape
    return to_float(mx.abs(first - second).max())


def close_for_their_size(first: mx.array, second: mx.array) -> bool:
    """Tell whether two arrays of one shape differ by no more than the relative tolerance."""
    assert first.shape == second.shape
    return bool(mx.allclose(first, second, rtol=RELATIVE_TOLERANCE, atol=0.0).item())


def is_usable_vector(vector: mx.array) -> bool:
    """Tell whether an array is 1,280 values that are all finite and not all zero."""
    return (
        vector.shape == (1280,)
        and bool(mx.isfinite(vector).all().item())
        and bool((vector != 0).any().item())
    )


# The setting.


def test_pooling_is_the_mean_unless_another_is_given() -> None:
    assert DiscogsEffnet().pooling == "mean"


@pytest.mark.parametrize("pooling", ["mean", "max", "median"])
def test_pooling_may_be_each_of_the_three_rules(pooling: str) -> None:
    assert DiscogsEffnet(pooling=pooling).pooling == pooling


@pytest.mark.parametrize("pooling", ["average", "Mean", "mean ", ""])
def test_pooling_that_is_no_rule_raises_value_error(pooling: str) -> None:
    with pytest.raises(ValueError):
        DiscogsEffnet(pooling=pooling)


def test_error_for_a_pooling_that_is_no_rule_gives_it_and_the_rules() -> None:
    with pytest.raises(ValueError) as caught:
        DiscogsEffnet(pooling="average")

    message = str(caught.value)
    assert "'average'" in message
    assert "'mean'" in message
    assert "'max'" in message
    assert "'median'" in message


@pytest.mark.parametrize(
    "pooling", [None, 1, b"mean", ["mean"]], ids=["none", "int", "bytes", "list"]
)
def test_pooling_that_is_not_a_string_raises_type_error(pooling: Any) -> None:
    with pytest.raises(TypeError):
        DiscogsEffnet(pooling=pooling)


def test_pooling_has_to_be_given_by_name() -> None:
    method_class: Any = DiscogsEffnet

    with pytest.raises(TypeError):
        method_class("max")


@pytest.mark.parametrize(
    "argument", ["name", "version", "audio", "batch_size", "assets", "licence_notice"]
)
def test_nothing_but_the_pooling_can_be_given(argument: str) -> None:
    method_class: Any = DiscogsEffnet
    # The value each of them has anyway, so that only being given it can be what is wrong.
    value = getattr(DiscogsEffnet(), argument)

    with pytest.raises(TypeError):
        method_class(**{argument: value})


@pytest.mark.parametrize("attribute", ["pooling", "name", "version"])
def test_attribute_of_the_method_cannot_be_set(attribute: str) -> None:
    method = DiscogsEffnet()

    with pytest.raises(AttributeError):
        setattr(method, attribute, "max")


def test_settings_are_the_pooling_and_nothing_else() -> None:
    assert DiscogsEffnet().settings == {"pooling": "mean"}


# What the method declares.


def test_name_is_discogs_effnet() -> None:
    assert DiscogsEffnet().name == "discogs-effnet"


def test_version_is_1() -> None:
    assert DiscogsEffnet().version == 1


def test_methods_with_the_same_pooling_are_equal() -> None:
    assert DiscogsEffnet(pooling="max") == DiscogsEffnet(pooling="max")


def test_methods_with_the_same_pooling_hash_the_same() -> None:
    assert hash(DiscogsEffnet(pooling="max")) == hash(DiscogsEffnet(pooling="max"))


def test_methods_with_different_pooling_are_not_equal() -> None:
    assert DiscogsEffnet(pooling="max") != DiscogsEffnet(pooling="median")


def test_audio_is_asked_for_in_mono_at_16_khz() -> None:
    assert DiscogsEffnet().audio == AudioSpec(sample_rate=16_000, channels=1)


def test_batch_size_is_64() -> None:
    assert DiscogsEffnet().batch_size == 64


# Finding the method.


def test_name_finds_the_method_with_the_default_pooling() -> None:
    found = find_method("discogs-effnet")

    assert type(found) is DiscogsEffnet
    assert found == DiscogsEffnet()


def test_package_default_is_the_method_with_the_default_pooling() -> None:
    assert find_method(DEFAULT_METHOD_NAME) == DiscogsEffnet()


def test_method_can_be_made_again_at_another_version_with_its_pooling() -> None:
    rebuilt = rebuild_method("discogs-effnet", 2, {"pooling": "max"})

    assert type(rebuilt) is DiscogsEffnet
    assert rebuilt.version == 2
    assert rebuilt.settings == {"pooling": "max"}


def test_method_made_again_at_its_own_version_is_equal_to_one_made_directly() -> None:
    assert rebuild_method("discogs-effnet", 1, {"pooling": "median"}) == DiscogsEffnet(
        pooling="median"
    )


# Preparing.


def test_30_seconds_are_prepared_into_29_patches_of_128_frames_by_96_bands() -> None:
    # 480,000 samples give 1,875 frames, and 1 + (1,875 - 128) // 62 is 29.
    patches = DiscogsEffnet().prepare(tone(THIRTY_SECONDS))

    assert patches.shape == (29, 128, 96)
    assert patches.dtype == mx.float32


def test_patches_are_cut_from_the_log_mel_spectrogram_of_the_track() -> None:
    samples = tone(5 * SAMPLE_RATE)

    patches = DiscogsEffnet().prepare(samples)

    assert furthest_apart(patches, spectrogram_patches(samples)) <= TOLERANCE


def test_preparing_asks_for_exactly_one_evaluation() -> None:
    samples = tone(THIRTY_SECONDS)

    with watched_evaluations() as asked:
        DiscogsEffnet().prepare(samples)

    assert len(asked) == 1


def test_prepared_patches_hold_their_values(is_evaluated: IsEvaluated) -> None:
    patches = DiscogsEffnet().prepare(tone(THIRTY_SECONDS))

    assert is_evaluated(patches)


def test_preparing_works_on_another_thread_after_a_first_time_on_this_one(
    start_call: StartCall, is_evaluated: IsEvaluated
) -> None:
    method = DiscogsEffnet()
    samples = tone(5 * SAMPLE_RATE)
    first = method.prepare(samples)

    patches = start_call(lambda: method.prepare(samples)).result(TIMEOUT)

    assert isinstance(patches, mx.array)
    assert is_evaluated(patches)
    assert furthest_apart(patches, first) <= TOLERANCE


def test_fewest_samples_that_fill_a_patch_give_one_patch() -> None:
    assert DiscogsEffnet().prepare(tone(SHORTEST)).shape == (1, 128, 96)


@pytest.mark.parametrize(
    "count",
    [2 * SAMPLE_RATE, SHORTEST - 1, 0],
    ids=["two seconds", "one sample short", "no samples"],
)
def test_track_too_short_for_one_patch_raises_analysis_error(count: int) -> None:
    # The type of the error is that of a silent track as well, so only the text tells the
    # reader which of the two it was.
    with pytest.raises(AnalysisError, match="too short"):
        DiscogsEffnet().prepare(tone(count))


def test_track_that_is_too_short_is_turned_away_without_an_evaluation() -> None:
    samples = tone(2 * SAMPLE_RATE)

    with watched_evaluations() as asked, pytest.raises(AnalysisError):
        DiscogsEffnet().prepare(samples)

    assert asked == []


def test_track_of_nothing_but_zeros_raises_analysis_error() -> None:
    # Long enough for many patches, so the text must not be that of a track too short.
    with pytest.raises(AnalysisError, match="silent"):
        DiscogsEffnet().prepare(silence(THIRTY_SECONDS))


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["above zero", "below zero"])
def test_track_whose_peak_is_just_below_the_threshold_raises_analysis_error(sign: float) -> None:
    with pytest.raises(AnalysisError):
        DiscogsEffnet().prepare(spike(sign * JUST_BELOW))


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["above zero", "below zero"])
def test_track_whose_peak_is_exactly_the_threshold_is_not_silent(sign: float) -> None:
    assert DiscogsEffnet().prepare(spike(sign * THRESHOLD)).shape == (1, 128, 96)


# A track of several patches, a second longer than ten seconds. Its number of samples is
# even, so its last sample is at an odd place, and so is the late one of the places below.
ELEVEN_SECONDS = 11 * SAMPLE_RATE


@pytest.mark.parametrize(
    "place",
    [0, ELEVEN_SECONDS - 1, 10 * SAMPLE_RATE + 8_001],
    ids=["first sample", "last sample", "late in the track"],
)
def test_track_whose_one_audible_sample_is_anywhere_in_it_is_not_silent(place: int) -> None:
    # Every sample has to be looked at. A check that looked at a part of the track only, be
    # it one half, the first or the last ten seconds, every other sample, or all but the
    # sample at one end, would call the track silent for at least one of these places.
    samples = silence(ELEVEN_SECONDS)
    samples[place] = 0.5
    mx.eval(samples)

    # 176,000 samples give 688 frames, and 1 + (688 - 128) // 62 is 10.
    assert DiscogsEffnet().prepare(samples).shape == (10, 128, 96)


def test_silent_track_is_turned_away_after_one_evaluation() -> None:
    samples = spike(JUST_BELOW)

    with watched_evaluations() as asked, pytest.raises(AnalysisError):
        DiscogsEffnet().prepare(samples)

    assert len(asked) == 1


def test_error_for_a_silent_track_keeps_nothing_alive_that_was_worked_out() -> None:
    samples = spike(JUST_BELOW)

    with watched_evaluations() as asked, pytest.raises(AnalysisError) as caught:
        DiscogsEffnet().prepare(samples)

    worked_out = [reference for evaluation in asked for reference in evaluation]
    assert worked_out
    gc.collect()
    # The error is still held here, with every step that it passed through on its way up.
    assert caught.value is not None
    assert [reference() for reference in worked_out] == [None] * len(worked_out)


# Computing.


@pytest.mark.usefixtures("discogs_effnet_weights")
def test_compute_gives_1280_values_for_each_patch(some_patches: SomePatches) -> None:
    results = DiscogsEffnet().compute(some_patches(3))

    assert results.shape == (3, 1280)


def test_compute_gives_what_the_network_makes_of_the_patches(
    discogs_effnet_weights: EfficientNetB0, some_patches: SomePatches
) -> None:
    patches = some_patches(3)

    results = DiscogsEffnet().compute(patches)

    # The weights the method loaded are the ones of this network, value for value. So these
    # are the same steps on the same values, and the tolerance only allows for rounding.
    assert close_for_their_size(results, discogs_effnet_weights(patches))


@pytest.mark.usefixtures("discogs_effnet_weights")
def test_first_compute_asks_for_one_evaluation_which_is_not_that_of_its_result(
    some_patches: SomePatches, is_evaluated: IsEvaluated
) -> None:
    patches = some_patches(3)

    with watched_evaluations() as asked:
        results = DiscogsEffnet().compute(patches)

    # The one evaluation is that of the weights, which are read from their file here. That
    # they hold their values afterwards is tested where the loading is.
    assert len(asked) == 1
    assert not is_evaluated(results)


@pytest.mark.usefixtures("discogs_effnet_weights")
def test_compute_leaves_the_working_out_to_whoever_needs_the_values(
    some_patches: SomePatches, is_evaluated: IsEvaluated
) -> None:
    patches = some_patches(3)
    # The weights are loaded by the first call, which has a test of its own just above.
    DiscogsEffnet().compute(patches)

    with watched_evaluations() as asked:
        results = DiscogsEffnet().compute(patches)

    assert asked == []
    assert not is_evaluated(results)


def test_compute_raises_missing_weights_error_when_the_file_of_weights_is_not_there(
    some_patches: SomePatches,
) -> None:
    with pytest.raises(MissingWeightsError):
        DiscogsEffnet().compute(some_patches(1))


# Combining.

# The results for three items of one track, two values each, and what each rule makes of
# them. Down the first column the values are 1, 2 and 9, and down the second 5, 0 and 4.
RESULTS = [[1.0, 5.0], [2.0, 0.0], [9.0, 4.0]]
COMBINED = {"mean": [4.0, 3.0], "max": [9.0, 5.0], "median": [2.0, 4.0]}


@pytest.mark.parametrize("pooling", ["mean", "max", "median"])
def test_combine_follows_the_pooling(pooling: str) -> None:
    vector = DiscogsEffnet(pooling=pooling).combine(mx.array(RESULTS))

    assert vector.shape == (2,)
    assert to_list(vector, float) == pytest.approx(COMBINED[pooling], abs=EXACT_TOLERANCE)


@pytest.mark.parametrize(
    ("pooling", "other"), [("mean", "max"), ("mean", "median"), ("max", "median")]
)
def test_two_poolings_give_different_vectors_for_the_same_results(pooling: str, other: str) -> None:
    results = mx.array(RESULTS)

    vector = DiscogsEffnet(pooling=pooling).combine(results)
    other_vector = DiscogsEffnet(pooling=other).combine(results)

    # Any two of the three vectors differ by 2 or more in their first value.
    assert furthest_apart(vector, other_vector) >= 1.0


@pytest.mark.parametrize("pooling", ["mean", "max", "median"])
def test_combine_leaves_the_working_out_to_whoever_needs_the_values(
    pooling: str, is_evaluated: IsEvaluated
) -> None:
    results = mx.array(RESULTS)

    with watched_evaluations() as asked:
        vector = DiscogsEffnet(pooling=pooling).combine(results)

    assert asked == []
    assert not is_evaluated(vector)


# The three jobs together.


@pytest.mark.usefixtures("discogs_effnet_weights")
@pytest.mark.parametrize("pooling", ["mean", "max", "median"])
def test_three_jobs_turn_30_seconds_into_one_finite_vector_of_1280_values(pooling: str) -> None:
    method = DiscogsEffnet(pooling=pooling)

    vector = method.combine(method.compute(method.prepare(tone(THIRTY_SECONDS))))

    assert is_usable_vector(vector)


# The method in the pipeline, which prepares on threads of its own and computes on the
# thread that called it.


class StandInDecoder:
    """A stand-in for decoding, which gives each track the samples a test made for it.

    Attributes:
        tracks: Each track with the path it is decoded from, in the order the test gave them.
    """

    def __init__(self, samples: Mapping[str, mx.array]) -> None:
        self.tracks = [(name, Path(f"/music/{name}.flac")) for name in samples]
        self._samples = {Path(f"/music/{name}.flac"): made for name, made in samples.items()}

    def __call__(self, path: Path, spec: AudioSpec) -> mx.array:
        """Return the samples made for `path`."""
        return self._samples[path]

    def stop(self) -> None:
        """Do nothing. A call here is over in a moment, so there is none to end."""


@dataclass
class Run:
    """What a run of the pipeline gave.

    Attributes:
        vectors: The vector of each track that was handed one, under the name of the track.
        failures: The error of each track that failed, under the name of the track.
    """

    vectors: dict[str, mx.array]
    failures: dict[str, Exception]


@pytest.fixture
def run(discogs_effnet_weights: EfficientNetB0, start_call: StartCall) -> Run:
    """Run five tracks through the pipeline with two workers, and give what came of it.

    The method computes with the weights that the helper wrote into the cache.

    Three of the tracks can be analysed. They are 30 seconds, 40 seconds and the fewest
    samples that fill a patch, which makes 29, 39 and 1 items: more than one batch of 64. The
    other two are 5 seconds of zeros and 2 seconds of a tone, which is too short.

    The run is made on a thread of its own and waited for with a time limit, so that one
    that never ends fails its test.
    """
    decoder = StandInDecoder(
        {
            "thirty seconds": tone(THIRTY_SECONDS),
            "silent": silence(5 * SAMPLE_RATE),
            "forty seconds": tone(40 * SAMPLE_RATE, hertz=1_000.0),
            "too short": tone(2 * SAMPLE_RATE),
            "one patch": tone(SHORTEST, hertz=2_500.0, peak=0.1),
        }
    )
    vectors: dict[str, mx.array] = {}
    returned: list[list[tuple[str, Exception]]] = []

    def analyse() -> None:
        returned.append(
            analyze_tracks(decoder.tracks, DiscogsEffnet(), 2, vectors.__setitem__, decode=decoder)
        )

    start_call(analyse).result(TIMEOUT)
    return Run(vectors, dict(returned[0]))


def test_pipeline_gives_each_track_that_can_be_analysed_a_finite_vector_of_1280_values(
    run: Run,
) -> None:
    assert sorted(run.vectors) == ["forty seconds", "one patch", "thirty seconds"]
    assert all(is_usable_vector(vector) for vector in run.vectors.values())


def test_pipeline_reports_the_silent_and_the_too_short_track_and_no_other(run: Run) -> None:
    assert {name: type(error) for name, error in run.failures.items()} == {
        "silent": AnalysisError,
        "too short": AnalysisError,
    }

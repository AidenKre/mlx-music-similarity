"""What every analysis method has and does, seen through the stand-in method of the tests.

The stand-in cuts a track into slices of `length` samples, multiplies them by `scale`, and
gives the track the mean of its slices. Those two are its settings.
"""

import hashlib
from collections.abc import Callable

import mlx.core as mx
import pytest

from mlx_music_similarity.assets._download import Asset
from mlx_music_similarity.audio._spec import AudioSpec
from mlx_music_similarity.methods._base import Method

# The types of the helpers that the conftest file hands out.
type FakeMethod = Callable[..., Method]
type IsEvaluated = Callable[[mx.array], bool]

# Every value used here is exactly representable in float32, so this only allows for rounding
# in the comparison itself.
TOLERANCE = 1e-6

# Everything a stand-in method holds.
ATTRIBUTES = [
    "name",
    "version",
    "audio",
    "batch_size",
    "assets",
    "licence_notice",
    "length",
    "scale",
]

# A file for a method to declare, which nothing here fetches, and what to say before it is.
ASSET = Asset(
    name="model.safetensors",
    url="https://example.org/files/model.safetensors",
    sha256=hashlib.sha256(b"the bytes of a file that a method depends on").hexdigest(),
)
NOTICE = "These files may be used on the terms of their licence."


def test_method_has_the_name_it_was_given(fake_method: FakeMethod) -> None:
    assert fake_method(name="slices").name == "slices"


def test_method_has_the_version_it_was_given(fake_method: FakeMethod) -> None:
    assert fake_method(version=3).version == 3


def test_settings_are_the_values_a_method_was_set_up_with_by_name(
    fake_method: FakeMethod,
) -> None:
    method = fake_method(length=4, scale=0.5)

    assert method.settings == pytest.approx({"length": 4, "scale": 0.5}, abs=TOLERANCE)


def test_methods_with_the_same_name_version_and_settings_are_equal(
    fake_method: FakeMethod,
) -> None:
    assert fake_method() == fake_method()


def test_equal_methods_hash_the_same(fake_method: FakeMethod) -> None:
    assert hash(fake_method()) == hash(fake_method())


@pytest.mark.parametrize(
    ("argument", "value"), [("name", "other"), ("version", 2), ("length", 4), ("scale", 3.0)]
)
def test_methods_that_differ_in_one_thing_are_not_equal(
    fake_method: FakeMethod, argument: str, value: object
) -> None:
    assert fake_method(**{argument: value}) != fake_method()


def test_batch_size_takes_no_part_in_equality(fake_method: FakeMethod) -> None:
    assert fake_method(batch_size=4) == fake_method(batch_size=16)


def test_batch_size_takes_no_part_in_the_hash(fake_method: FakeMethod) -> None:
    assert hash(fake_method(batch_size=4)) == hash(fake_method(batch_size=16))


@pytest.mark.parametrize("attribute", [*ATTRIBUTES, "one_it_does_not_have"])
def test_attribute_of_a_method_cannot_be_set(fake_method: FakeMethod, attribute: str) -> None:
    method = fake_method()

    with pytest.raises(AttributeError):
        setattr(method, attribute, 5)


@pytest.mark.parametrize("attribute", ATTRIBUTES)
def test_attribute_of_a_method_cannot_be_deleted(fake_method: FakeMethod, attribute: str) -> None:
    method = fake_method()

    with pytest.raises(AttributeError):
        delattr(method, attribute)


def test_method_declares_the_audio_it_needs(fake_method: FakeMethod) -> None:
    assert fake_method().audio == AudioSpec(sample_rate=8_000, channels=1)


def test_method_declares_its_default_batch_size(fake_method: FakeMethod) -> None:
    assert fake_method(batch_size=4).batch_size == 4


def test_method_that_declares_no_files_has_none(fake_method: FakeMethod) -> None:
    assert fake_method().assets == ()


def test_method_that_declares_no_licence_notice_has_an_empty_one(fake_method: FakeMethod) -> None:
    assert fake_method().licence_notice == ""


def test_method_declares_the_files_it_needs(fake_method: FakeMethod) -> None:
    assert fake_method(assets=[ASSET]).assets == (ASSET,)


def test_method_declares_its_licence_notice(fake_method: FakeMethod) -> None:
    assert fake_method(licence_notice=NOTICE).licence_notice == NOTICE


def test_files_and_licence_notice_take_no_part_in_equality(fake_method: FakeMethod) -> None:
    assert fake_method(assets=[ASSET], licence_notice=NOTICE) == fake_method()


def test_files_and_licence_notice_take_no_part_in_the_hash(fake_method: FakeMethod) -> None:
    assert hash(fake_method(assets=[ASSET], licence_notice=NOTICE)) == hash(fake_method())


def test_files_and_licence_notice_are_not_settings(fake_method: FakeMethod) -> None:
    method = fake_method(assets=[ASSET], licence_notice=NOTICE)

    assert sorted(method.settings) == ["length", "scale"]


def test_fake_method_prepares_samples_into_slices_and_drops_the_rest(
    fake_method: FakeMethod,
) -> None:
    samples = mx.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    items = fake_method(length=3).prepare(samples)

    assert items.shape == (2, 3)
    assert items.flatten().tolist() == pytest.approx([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], abs=TOLERANCE)


def test_fake_method_computes_each_item_of_a_batch_times_the_scale(
    fake_method: FakeMethod,
) -> None:
    items = mx.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    results = fake_method(scale=2.0).compute(items)

    assert results.shape == (2, 3)
    assert results.flatten().tolist() == pytest.approx(
        [2.0, 4.0, 6.0, 8.0, 10.0, 12.0], abs=TOLERANCE
    )


def test_fake_method_combines_the_results_of_a_track_into_their_mean(
    fake_method: FakeMethod,
) -> None:
    results = mx.array([[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]])

    vector = fake_method().combine(results)

    assert vector.shape == (3,)
    assert vector.tolist() == pytest.approx([5.0, 7.0, 9.0], abs=TOLERANCE)


def test_fake_method_leaves_the_working_out_to_whoever_needs_the_values(
    fake_method: FakeMethod, is_evaluated: IsEvaluated
) -> None:
    method = fake_method(length=3)

    items = method.prepare(mx.arange(7, dtype=mx.float32))
    results = method.compute(items)
    vector = method.combine(results)

    assert not any(is_evaluated(array) for array in (items, results, vector))

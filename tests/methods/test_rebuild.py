"""Making a method again from its name, its version and its settings, and bringing one up to date.

The names are registered through a helper that takes them away again when the test ends. Two
kinds of method are used. The stand-in of the tests is given its name and its version when it
is made. The method of this file is not: both are fixed in its class, so it shows that a
method can be made again at another version without handing the version to its class.
"""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest

from mlx_music_similarity.assets._download import Asset
from mlx_music_similarity.audio._spec import AudioSpec
from mlx_music_similarity.methods._base import Method, current_version_of, rebuild_method

# The types of the helpers that the conftest file hands out.
type FakeMethod = Callable[..., Method]
type RegisterMethod = Callable[[str, Callable[[], Method]], None]


@dataclass(frozen=True, kw_only=True)
class FixedMethod(Method):
    """A method that is made from its settings alone, and that looks at one of them.

    Its name, its version, the audio it needs and the size of its batches are not given when
    it is made. Its settings are `pooling`, which has to be "mean" or "max", and `weight`.
    """

    name: str = field(default="fixed", init=False)
    version: int = field(default=2, init=False)
    audio: AudioSpec = field(
        default=AudioSpec(sample_rate=8_000, channels=1), init=False, compare=False
    )
    batch_size: int = field(default=8, init=False, compare=False)
    pooling: str = "mean"
    weight: float = 1.0

    def __post_init__(self) -> None:
        """Turn away a way of pooling that there is not."""
        if self.pooling not in ("mean", "max"):
            raise ValueError(f"pooling must be 'mean' or 'max', not {self.pooling!r}")

    def prepare(self, samples: mx.array) -> mx.array:
        """Take every sample as an item of its own."""
        return samples.reshape(-1, 1)

    def compute(self, items: mx.array, files: Path | None = None) -> mx.array:
        """Multiply every value by `weight`. No file is needed for that, so `files` is ignored."""
        return items * self.weight

    def combine(self, results: mx.array) -> mx.array:
        """Pool the results as `pooling` says."""
        return results.max(axis=0) if self.pooling == "max" else results.mean(axis=0)


@pytest.fixture
def fake_is_registered(fake_method: FakeMethod, register_method: RegisterMethod) -> None:
    """Have the name "fake" stand for the stand-in method as it comes, which is at version 1."""
    register_method("fake", fake_method)


@pytest.fixture
def fixed_is_registered(register_method: RegisterMethod) -> None:
    """Have the name "fixed" stand for the method of this file, which is at version 2."""
    register_method("fixed", FixedMethod)


# A method made again from what was recorded of it.


@pytest.mark.usefixtures("fake_is_registered")
def test_rebuilt_method_is_equal_to_the_one_with_that_name_version_and_settings(
    fake_method: FakeMethod,
) -> None:
    rebuilt = rebuild_method("fake", 1, {"length": 4, "scale": 0.5})

    assert rebuilt == fake_method(length=4, scale=0.5)


@pytest.mark.usefixtures("fake_is_registered")
def test_rebuilt_method_hashes_the_same_as_the_one_it_is_equal_to(fake_method: FakeMethod) -> None:
    rebuilt = rebuild_method("fake", 1, {"length": 4, "scale": 0.5})

    assert hash(rebuilt) == hash(fake_method(length=4, scale=0.5))


@pytest.mark.usefixtures("fake_is_registered")
def test_rebuilt_method_is_of_the_class_registered_under_the_name(fake_method: FakeMethod) -> None:
    assert type(rebuild_method("fake", 1, {})) is type(fake_method())


@pytest.mark.usefixtures("fake_is_registered")
def test_setting_that_is_left_out_takes_its_default(fake_method: FakeMethod) -> None:
    rebuilt = rebuild_method("fake", 1, {"length": 4})

    assert rebuilt == fake_method(length=4)


@pytest.mark.usefixtures("fake_is_registered")
def test_rebuilt_method_feeds_as_the_registered_one_does(
    fake_method: FakeMethod, register_method: RegisterMethod
) -> None:
    register_method("fake", lambda: fake_method(batch_size=5))

    rebuilt = rebuild_method("fake", 1, {"length": 4})

    assert rebuilt.batch_size == 5
    assert rebuilt.audio == fake_method().audio


@pytest.mark.usefixtures("fake_is_registered")
def test_rebuilt_method_has_the_files_and_the_licence_notice_of_the_registered_one(
    fake_method: FakeMethod, register_method: RegisterMethod
) -> None:
    asset = Asset(
        name="model.safetensors",
        url="https://example.org/files/model.safetensors",
        sha256=hashlib.sha256(b"the bytes of a file that a method depends on").hexdigest(),
    )
    register_method("fake", lambda: fake_method(assets=[asset], licence_notice="The terms."))

    rebuilt = rebuild_method("fake", 1, {"length": 4})

    assert rebuilt.assets == (asset,)
    assert rebuilt.licence_notice == "The terms."


@pytest.mark.usefixtures("fake_is_registered")
@pytest.mark.parametrize("version", [2, 0], ids=["later", "earlier"])
def test_method_is_rebuilt_at_a_version_other_than_the_registered_one(
    fake_method: FakeMethod, version: int
) -> None:
    rebuilt = rebuild_method("fake", version, {"length": 4})

    assert rebuilt.version == version
    assert rebuilt == fake_method(version=version, length=4)


@pytest.mark.usefixtures("fake_is_registered")
def test_method_rebuilt_at_another_version_hashes_the_same_as_the_one_it_is_equal_to(
    fake_method: FakeMethod,
) -> None:
    assert hash(rebuild_method("fake", 2, {})) == hash(fake_method(version=2))


@pytest.mark.usefixtures("fake_is_registered")
def test_method_rebuilt_at_another_version_is_not_equal_to_the_registered_one(
    fake_method: FakeMethod,
) -> None:
    assert rebuild_method("fake", 2, {}) != fake_method()


@pytest.mark.usefixtures("fake_is_registered")
def test_method_rebuilt_at_another_version_cannot_be_changed() -> None:
    rebuilt: Any = rebuild_method("fake", 2, {})

    with pytest.raises(AttributeError):
        rebuilt.version = 3


@pytest.mark.usefixtures("fixed_is_registered")
def test_method_that_is_not_given_its_version_is_rebuilt_at_the_registered_version() -> None:
    rebuilt = rebuild_method("fixed", 2, {"pooling": "max", "weight": 0.5})

    assert rebuilt == FixedMethod(pooling="max", weight=0.5)


@pytest.mark.usefixtures("fixed_is_registered")
def test_method_that_is_not_given_its_version_is_rebuilt_at_another_version() -> None:
    rebuilt = rebuild_method("fixed", 1, {"pooling": "max"})

    assert (rebuilt.name, rebuilt.version) == ("fixed", 1)
    assert rebuilt.settings["pooling"] == "max"
    assert rebuilt != FixedMethod(pooling="max")


@pytest.mark.usefixtures("fixed_is_registered")
def test_rebuilding_at_another_version_leaves_later_methods_at_the_registered_one() -> None:
    rebuild_method("fixed", 1, {})

    assert FixedMethod().version == 2
    assert rebuild_method("fixed", 2, {}).version == 2


def test_rebuilding_under_a_name_that_is_not_registered_raises_value_error() -> None:
    with pytest.raises(ValueError, match="no-such-method"):
        rebuild_method("no-such-method", 1, {})


@pytest.mark.usefixtures("fake_is_registered")
def test_rebuilding_with_a_setting_the_method_does_not_have_raises_value_error() -> None:
    with pytest.raises(ValueError, match="shortest"):
        rebuild_method("fake", 1, {"length": 4, "shortest": 2})


@pytest.mark.usefixtures("fake_is_registered")
@pytest.mark.parametrize(
    "field_name", ["name", "version", "audio", "batch_size", "assets", "licence_notice"]
)
def test_rebuilding_with_something_that_is_not_a_setting_raises_value_error(
    field_name: str,
) -> None:
    with pytest.raises(ValueError, match=field_name):
        rebuild_method("fake", 1, {field_name: 5})


@pytest.mark.usefixtures("fixed_is_registered")
def test_error_of_a_method_that_refuses_a_setting_is_passed_on() -> None:
    with pytest.raises(ValueError, match="pooling must be"):
        rebuild_method("fixed", 2, {"pooling": "median"})


# A method brought to the version that is registered.


def test_method_at_another_version_is_brought_to_the_registered_one_with_its_settings(
    fake_method: FakeMethod, register_method: RegisterMethod
) -> None:
    register_method("fake", lambda: fake_method(version=2))

    current = current_version_of(fake_method(version=1, length=4, scale=0.5))

    assert current == fake_method(version=2, length=4, scale=0.5)


@pytest.mark.usefixtures("fixed_is_registered")
def test_method_that_is_not_given_its_version_is_brought_to_the_registered_one() -> None:
    old = rebuild_method("fixed", 1, {"pooling": "max"})

    assert current_version_of(old) == FixedMethod(pooling="max")


def test_method_at_the_registered_version_is_returned_as_it_is(
    fake_method: FakeMethod, register_method: RegisterMethod
) -> None:
    register_method("fake", lambda: fake_method(version=2))
    method = fake_method(version=2, length=4)

    assert current_version_of(method) is method


def test_method_whose_name_is_not_registered_is_returned_as_it_is(
    fake_method: FakeMethod,
) -> None:
    method = fake_method(name="never-registered", version=7)

    assert current_version_of(method) is method

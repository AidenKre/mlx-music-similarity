"""Finding the analysis method a caller means, from a method or from the name of one.

The names are registered with the stand-in method of the tests, through a helper that takes
them away again when the test ends.
"""

from collections.abc import Callable
from typing import Any

import pytest

from mlx_music_similarity.methods._base import DEFAULT_METHOD_NAME, Method, find_method

# The types of the helpers that the conftest file hands out.
type FakeMethod = Callable[..., Method]
type RegisterMethod = Callable[[str, Callable[[], Method]], None]


def test_registered_name_gives_that_method_with_its_default_settings(
    fake_method: FakeMethod, register_method: RegisterMethod
) -> None:
    register_method("fake", fake_method)

    assert find_method("fake") == fake_method()


def test_name_gives_the_method_registered_under_it_and_not_another(
    fake_method: FakeMethod, register_method: RegisterMethod
) -> None:
    register_method("fake", fake_method)
    register_method("other-fake", lambda: fake_method(name="other-fake"))

    assert find_method("other-fake") == fake_method(name="other-fake")


def test_method_is_returned_as_it_is(fake_method: FakeMethod) -> None:
    method = fake_method(length=4)

    assert find_method(method) is method


def test_unknown_name_raises_value_error() -> None:
    with pytest.raises(ValueError):
        find_method("no-such-method")


def test_error_for_an_unknown_name_gives_that_name_and_the_known_ones(
    fake_method: FakeMethod, register_method: RegisterMethod
) -> None:
    register_method("fake", fake_method)
    register_method("other-fake", lambda: fake_method(name="other-fake"))

    with pytest.raises(ValueError) as caught:
        find_method("no-such-method")

    message = str(caught.value)
    assert "'no-such-method'" in message
    assert "'fake'" in message
    assert "'other-fake'" in message


@pytest.mark.parametrize(
    "method", [5, 2.5, b"fake", ["fake"]], ids=["int", "float", "bytes", "list"]
)
def test_neither_a_method_nor_a_name_raises_type_error(method: Any) -> None:
    with pytest.raises(TypeError):
        find_method(method)


def test_class_of_a_method_in_place_of_a_method_raises_type_error(
    fake_method: FakeMethod,
) -> None:
    method_class: Any = type(fake_method())

    with pytest.raises(TypeError):
        find_method(method_class)


def test_package_default_method_name_is_the_name_of_the_first_method() -> None:
    assert DEFAULT_METHOD_NAME == "discogs-effnet"

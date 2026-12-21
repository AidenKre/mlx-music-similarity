"""Helpers shared by the tests of the methods.

A test names a helper as one of its arguments and is given it. A helper that is a function
is a fixture whose value is that function, which the test then calls.

There is one group so far:

- Makers, which give a test something to hand to a method.
"""

from collections.abc import Callable

import mlx.core as mx
import pytest

# Makers.


@pytest.fixture
def some_patches() -> Callable[[int], mx.array]:
    """Give a function that returns patches of the shape Discogs-EffNet takes, drawn at random.

    It takes how many patches to return. Each is 128 frames of 96 bands, and its values are
    drawn evenly from between 0 and 6. The generator of MLX is seeded first, so a count gives
    the same patches on every run and at every call. The patches hold their values, so they
    can be used on any thread.
    """

    def some_patches(count: int) -> mx.array:
        mx.random.seed(1)
        patches = mx.random.uniform(high=6.0, shape=(count, 128, 96))
        mx.eval(patches)
        return patches

    return some_patches

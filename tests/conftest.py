"""Helpers shared by all the tests.

Test files cannot import from one another, so what they share is handed out by pytest: a
test names a helper as one of its arguments and is given it. A helper that is a function is
a fixture whose value is that function, which the test then calls.

Helpers that only the tests of one folder need are in the `conftest.py` of that folder.
"""

from collections.abc import Callable

import mlx.core as mx
import pytest


@pytest.fixture
def is_evaluated() -> Callable[[mx.array], bool]:
    """Give a function that tells whether an array holds its values already.

    The function does not make MLX work the values out, so a test can use it to see whether
    something else did.
    """

    def is_evaluated(array: mx.array) -> bool:
        try:
            # MLX only tells the size of the memory behind an array that has been evaluated.
            mx.get_array_buffer_size(array)
        except ValueError:
            return False
        return True

    return is_evaluated

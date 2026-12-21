"""The typed wrappers return what MLX returns, under the narrower types they promise."""

import struct
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import pytest

from mlx_music_similarity._mlx import (
    flattened_parameters,
    float32_from_bytes,
    load_safetensors,
    to_float,
    to_list,
    uint8_from_bytes,
)

# Every value used here is exactly representable in float32, so this only allows for rounding
# in the comparison itself.
TOLERANCE = 1e-6


class Nested(nn.Module):
    """A module with a layer of its own and a list of one more, which has no bias."""

    def __init__(self) -> None:
        super().__init__()
        self.first = nn.Linear(2, 3)
        self.rest = [nn.Linear(3, 1, bias=False)]


def test_float32_array_is_built_from_little_endian_bytes() -> None:
    data = struct.pack("<3f", 1.0, -2.5, 0.25)

    array = float32_from_bytes(data)

    assert array.dtype == mx.float32
    assert array.shape == (3,)
    assert array.tolist() == pytest.approx([1.0, -2.5, 0.25], abs=TOLERANCE)


def test_uint8_array_is_built_from_one_value_per_byte() -> None:
    array = uint8_from_bytes(bytearray([0, 1, 255]))

    assert array.dtype == mx.uint8
    assert array.shape == (3,)
    assert array.tolist() == [0, 1, 255]


def test_one_element_array_converts_to_a_python_float() -> None:
    value = to_float(mx.array([1.5]))

    assert type(value) is float
    assert value == pytest.approx(1.5, abs=TOLERANCE)


def test_integer_array_converts_to_a_list_of_ints() -> None:
    values: list[int] = to_list(mx.array([3, 1, 2]), int)

    assert values == [3, 1, 2]
    assert all(type(value) is int for value in values)


def test_boolean_array_converts_to_a_list_of_bools() -> None:
    values: list[bool] = to_list(mx.array([True, False, True]), bool)

    assert values == [True, False, True]
    assert all(type(value) is bool for value in values)


def test_float_array_converts_to_a_list_of_floats() -> None:
    values: list[float] = to_list(mx.array([0.5, -1.25]), float)

    assert values == pytest.approx([0.5, -1.25], abs=TOLERANCE)
    assert all(type(value) is float for value in values)


def test_safetensors_file_loads_as_arrays_and_metadata_strings(tmp_path: Path) -> None:
    path = tmp_path / "saved.safetensors"
    mx.save_safetensors(str(path), {"vector": mx.array([1.0, 2.0, 3.0])}, {"k": "v"})

    arrays, metadata = load_safetensors(path)

    assert set(arrays) == {"vector"}
    assert arrays["vector"].dtype == mx.float32
    assert arrays["vector"].tolist() == pytest.approx([1.0, 2.0, 3.0], abs=TOLERANCE)
    assert metadata == {"k": "v"}


def test_parameters_of_a_module_are_listed_under_their_full_names() -> None:
    module = Nested()

    parameters = flattened_parameters(module)

    # A full name is the way to the array from the module: the name of each attribute on
    # the way, and for a list the place in it, counted from 0. They come in the order in
    # which the module was given them.
    assert [name for name, _ in parameters] == ["first.weight", "first.bias", "rest.0.weight"]
    assert [array.shape for _, array in parameters] == [(3, 2), (3,), (1, 3)]
    # The arrays are those the module holds, not copies of them.
    assert parameters[0][1] is module.first.weight
    assert parameters[2][1] is module.rest[0].weight


def test_safetensors_file_is_given_as_its_arrays_and_its_metadata_by_name(tmp_path: Path) -> None:
    path = tmp_path / "saved.safetensors"
    mx.save_safetensors(str(path), {"vector": mx.array([1.0])}, {"k": "v"})

    loaded = load_safetensors(path)

    assert set(loaded.arrays) == {"vector"}
    assert loaded.metadata == {"k": "v"}

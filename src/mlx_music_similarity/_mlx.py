"""Typed wrappers for the MLX calls whose declared types are looser than their behaviour.

Each function here holds the one cast its MLX call needs, so the rest of the package can
call MLX under strict type checking without a cast of its own.
"""

from collections.abc import Buffer
from pathlib import Path
from typing import Any, NamedTuple, cast

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten


def float32_from_bytes(data: Buffer) -> mx.array:
    """Return a one-dimensional float32 array read from raw bytes.

    Args:
        data: Float32 values packed four bytes each, in little-endian order. The bytes are
            copied, so later changes to `data` do not reach the array.
    """
    # The view reads in the machine's byte order, which is little-endian wherever MLX runs.
    return _from_buffer(memoryview(data).cast("f"))


def uint8_from_bytes(data: Buffer) -> mx.array:
    """Return a one-dimensional uint8 array read from raw bytes, one value for each byte.

    Args:
        data: The bytes. They are copied, so later changes to `data` do not reach the array.
    """
    return _from_buffer(memoryview(data).cast("B"))


def to_float(array: mx.array) -> float:
    """Return the single value of a one-element floating-point array.

    This evaluates the array, so keep it out of loops over tracks.
    """
    return cast(float, array.item())


def to_list[T: (bool, int, float)](array: mx.array, element: type[T]) -> list[T]:
    """Return the values of a one-dimensional array as a list.

    This evaluates the array, so keep it out of loops over tracks.

    Args:
        array: A one-dimensional array.
        element: What the array's type holds: `bool` for an array of true-or-false values,
            `int` for an integer array, `float` for a floating-point one. It only sets the
            type of the result; nothing is converted.
    """
    return cast(list[T], array.tolist())


class SafetensorsFile(NamedTuple):
    """What a safetensors file holds.

    Attributes:
        arrays: The arrays of the file, by name.
        metadata: The strings of the file's metadata, by key.
    """

    arrays: dict[str, mx.array]
    metadata: dict[str, str]


def load_safetensors(path: Path) -> SafetensorsFile:
    """Load a safetensors file as its arrays by name and its metadata strings.

    The file is read as safetensors whatever its extension.
    """
    # MLX declares every shape `load` can return; asking for the metadata of a safetensors
    # file always gives this one.
    return SafetensorsFile(
        *cast(
            tuple[dict[str, mx.array], dict[str, str]],
            mx.load(path, format="safetensors", return_metadata=True),
        )
    )


def flattened_parameters(module: nn.Module) -> list[tuple[str, mx.array]]:
    """Return every parameter of a module as a pair of its full name and its array.

    A full name is the way from the module to the array, with a dot between the steps: the
    name of an attribute, or the place in a list, counted from 0. A file of weights names
    its arrays in the same way. The pairs are in the order in which the module was given its
    parameters, and the arrays are the ones it holds, not copies. Nothing is evaluated.
    """
    # MLX declares both shapes its flattening can return; without a destination to fill, it
    # returns this one, and every leaf of the parameters of a module is an array.
    return cast(list[tuple[str, mx.array]], tree_flatten(module.parameters()))


def _from_buffer(data: Buffer) -> mx.array:
    """Return an array holding a copy of `data`, with the shape and element type it declares."""
    # MLX accepts any buffer here; its type stub leaves buffers out of the parameter's type.
    return mx.array(cast(Any, data))

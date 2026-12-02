"""Environment smoke tests: the package imports and MLX can compute."""

import mlx.core as mx

import mlx_music_similarity  # noqa: F401


def test_mlx_computes() -> None:
    a = mx.array([1.0, 2.0, 3.0])
    assert mx.sum(a * a).item() == 14.0


def test_mlx_uses_gpu_by_default() -> None:
    assert mx.default_device() == mx.gpu

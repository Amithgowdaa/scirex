# SPDX-FileCopyrightText: 2026 ZenteiQ AiTech Innovations Pvt. Ltd.
# SPDX-License-Identifier: LGPL-3.0-only
# Portions derived from neuraloperator (https://github.com/neuraloperator/neuraloperator),
# Copyright (c) 2023 NeuralOperator developers, MIT License; see
# THIRD_PARTY_NOTICES.md.

"""
Unit tests for resample (JAX).

Mirrors the structure of the neuraloperator PyTorch reference test,
extended with CPU and GPU backend parametrization.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scirex.layers.common.resample import iterative_resample, resample


def _available_backends() -> list[str]:
    backends = ["cpu"]
    try:
        if jax.devices("gpu"):
            backends.append("gpu")
    except RuntimeError:
        pass
    return backends


BACKENDS = _available_backends()


@pytest.mark.parametrize("backend", BACKENDS)
def test_resample(backend: str) -> None:
    """resample produces correct output shapes for 2D (bicubic) and 3D+ (spectral)
    paths."""
    with jax.default_device(jax.devices(backend)[0]):
        key = jax.random.PRNGKey(0)

        # 2D spatial - bicubic interpolation path
        a = jax.random.normal(key, (10, 20, 40, 50), dtype=jnp.float32)
        res_scale: list[float] = [2, 3]
        axis = [-2, -1]
        b = resample(a, res_scale, axis)
        assert b.shape[-1] == 3 * a.shape[-1] and b.shape[-2] == 2 * a.shape[-2]

        # 3D spatial - spectral (FFT) interpolation path
        a = jax.random.normal(key, (10, 20, 40, 50, 60), dtype=jnp.float32)
        res_scale = [0.5, 3, 4]
        axis = [-3, -2, -1]
        b = resample(a, res_scale, axis)
        assert (
            b.shape[-1] == 4 * a.shape[-1]
            and b.shape[-2] == 3 * a.shape[-2]
            and b.shape[-3] == int(0.5 * a.shape[-3])
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_resample_scalar_axis_none(backend: str) -> None:
    """Scalar res_scale with axis=None defaults to all spatial dims (lines 42-43)."""
    with jax.default_device(jax.devices(backend)[0]):
        key = jax.random.PRNGKey(1)
        # shape (batch, channels, h, w) - axis=None should resample both h and w
        a = jax.random.normal(key, (2, 4, 8, 10), dtype=jnp.float32)
        b = resample(a, 2.0, axis=None)
        assert b.shape == (2, 4, 16, 20)


@pytest.mark.parametrize("backend", BACKENDS)
def test_resample_scalar_res_scale_int_axis(backend: str) -> None:
    """Scalar res_scale with int axis wraps into a list (lines 45-46).

    The single-axis rfft path in the source assumes a 3-D tensor; use 3-D input.
    """
    with jax.default_device(jax.devices(backend)[0]):
        key = jax.random.PRNGKey(2)
        a = jax.random.normal(key, (4, 8, 10), dtype=jnp.float32)
        b = resample(a, 2.0, axis=-1)
        assert b.shape[-1] == 20


@pytest.mark.parametrize("backend", BACKENDS)
def test_iterative_resample_list_axis_scalar_scale(backend: str) -> None:
    """iterative_resample with list axis and scalar scale exercises the multi-axis
    branch."""
    with jax.default_device(jax.devices(backend)[0]):
        key = jax.random.PRNGKey(3)
        a = jax.random.normal(key, (4, 8, 10), dtype=jnp.float32)
        b = iterative_resample(a, 2.0, [-2, -1])
        assert b.shape == (4, 16, 20)


@pytest.mark.parametrize("backend", BACKENDS)
def test_iterative_resample_list_axis_list_scale(backend: str) -> None:
    """iterative_resample with matching list axis and list scale exercises the same
    multi-axis branch."""
    with jax.default_device(jax.devices(backend)[0]):
        key = jax.random.PRNGKey(4)
        a = jax.random.normal(key, (4, 8, 10), dtype=jnp.float32)
        b = iterative_resample(a, [2.0, 3.0], [-2, -1])
        assert b.shape == (4, 16, 30)


@pytest.mark.parametrize("backend", BACKENDS)
def test_iterative_resample_scalar_axis(backend: str) -> None:
    """iterative_resample with scalar axis uses the rfft single-axis path
    (lines 135-148)."""
    with jax.default_device(jax.devices(backend)[0]):
        key = jax.random.PRNGKey(5)
        a = jax.random.normal(key, (2, 4, 8, 10), dtype=jnp.float32)
        b = iterative_resample(a, 2.0, -1)
        assert b.shape[-1] == 20


@pytest.mark.parametrize("backend", BACKENDS)
def test_iterative_resample_raises_mismatched_list(backend: str) -> None:
    """iterative_resample raises when axis is not a list but scale is a list."""
    with jax.default_device(jax.devices(backend)[0]):
        key = jax.random.PRNGKey(6)
        a = jax.random.normal(key, (2, 4, 8, 10), dtype=jnp.float32)
        with pytest.raises(Exception):
            iterative_resample(a, [2.0, 3.0], -1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_iterative_resample_raises_length_mismatch(backend: str) -> None:
    """iterative_resample raises when axis list and scale list have different
    lengths."""
    with jax.default_device(jax.devices(backend)[0]):
        key = jax.random.PRNGKey(7)
        a = jax.random.normal(key, (2, 4, 8, 10), dtype=jnp.float32)
        with pytest.raises(Exception):
            iterative_resample(a, [2.0, 3.0, 4.0], [-2, -1])


# ---------------------------------------------------------------------------
# align_corners=True interpolation (1D linear, 2D bicubic)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("old,new", [(5, 9), (9, 5), (4, 11), (7, 3)])
def test_resample_1d_linear_ramp_is_exact(old: int, new: int) -> None:
    """Linear interpolation with align_corners=True reproduces a linear ramp.

    Regression test: resample used the half-pixel convention, so a ramp on 5
    points upsampled to 9 gave [0, 0.028, 0.167, ...] instead of [0, 0.125, ...].
    """
    ramp = jnp.linspace(-1.0, 2.0, old)[None, None, :]
    out = resample(ramp, new / old, [2], output_shape=(new,))
    np.testing.assert_allclose(
        np.asarray(out[0, 0]), np.linspace(-1.0, 2.0, new), atol=1e-6
    )


def test_resample_2d_bicubic_align_corners() -> None:
    """Bicubic interpolation with align_corners=True.

    Upsampling 5 -> 9 keeps every input sample at the even output points and
    downsampling 9 -> 5 returns them. Along a linear ramp, the midpoints with
    four interior neighbours are exact; the midpoint next to each boundary
    repeats the edge sample in place of the ramp's extension, which shifts it by
    w = -0.09375, the cubic weight of that sample at fraction 1/2 (hand-computed;
    PyTorch gives the same values).
    """
    key = jax.random.PRNGKey(0)
    a = jax.random.normal(key, (2, 3, 5, 5), dtype=jnp.float32)
    up = resample(a, 2.0, [2, 3], output_shape=(9, 9))
    np.testing.assert_allclose(np.asarray(up[..., ::2, ::2]), a, atol=1e-6)
    down = resample(up, 0.5, [2, 3], output_shape=(5, 5))
    np.testing.assert_allclose(np.asarray(down), a, atol=1e-6)

    ramp = jnp.broadcast_to(jnp.arange(5.0)[:, None], (5, 5))[None, None]
    col = np.asarray(resample(ramp, 2.0, [2, 3], output_shape=(9, 9))[0, 0, :, 0])
    w = -0.09375
    np.testing.assert_allclose(
        col, [0, 0.5 + w, 1, 1.5, 2, 2.5, 3, 3.5 - w, 4], atol=1e-6
    )

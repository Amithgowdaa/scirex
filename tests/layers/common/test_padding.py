# SPDX-FileCopyrightText: 2026 ZenteiQ AiTech Innovations Pvt. Ltd.
# SPDX-License-Identifier: LGPL-3.0-only
# Portions derived from neuraloperator (https://github.com/neuraloperator/neuraloperator),
# Copyright (c) 2023 NeuralOperator developers, MIT License; see
# THIRD_PARTY_NOTICES.md.

"""
Unit tests for DomainPadding (JAX/Flax).

Mirrors the structure of the neuraloperator PyTorch reference test,
extended with CPU and GPU backend parametrization.
"""

from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scirex.layers.common.padding import DomainPadding
from scirex.layers.common.resample import resample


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
def test_DomainPadding(backend: str) -> None:
    """DomainPadding pads to the expected size and round-trips back to original
    shape."""
    with jax.default_device(jax.devices(backend)[0]):
        key = jax.random.PRNGKey(0)
        data = jax.random.normal(key, (2, 3, 10, 10), dtype=jnp.float32)

        padder = DomainPadding(domain_padding=0.2)
        variables = padder.init(key, data)
        padded = cast(
            jnp.ndarray,
            cast(jnp.ndarray, padder.apply(variables, data, method=padder.pad)),
        )

        # 0.2 * 10 = 2 padding per side → 10 + 2*2 = 14
        target_shape = list(padded.shape)
        target_shape[-1] = target_shape[-2] = 14
        assert list(padded.shape) == target_shape

        unpadded = cast(
            jnp.ndarray,
            cast(jnp.ndarray, padder.apply(variables, padded, method=padder.unpad)),
        )
        assert unpadded.shape == data.shape


@pytest.mark.parametrize("backend", BACKENDS)
def test_DomainPadding_none_scaling_factor(backend: str) -> None:
    """DomainPadding with resolution_scaling_factor=None falls back to 1 in setup."""
    with jax.default_device(jax.devices(backend)[0]):
        key = jax.random.PRNGKey(1)
        data = jax.random.normal(key, (2, 3, 10, 10), dtype=jnp.float32)
        padder = DomainPadding(domain_padding=0.2, resolution_scaling_factor=None)
        variables = padder.init(key, data)
        padded = cast(
            jnp.ndarray,
            cast(jnp.ndarray, padder.apply(variables, data, method=padder.pad)),
        )
        assert list(padded.shape[-2:]) == [14, 14]


@pytest.mark.parametrize("backend", BACKENDS)
def test_DomainPadding_verbose(backend: str) -> None:
    """DomainPadding.pad with verbose=True prints without error."""
    with jax.default_device(jax.devices(backend)[0]):
        key = jax.random.PRNGKey(2)
        data = jax.random.normal(key, (2, 3, 10, 10), dtype=jnp.float32)
        padder = DomainPadding(domain_padding=0.2)
        variables = padder.init(key, data)
        padded = cast(
            jnp.ndarray,
            cast(
                jnp.ndarray,
                padder.apply(variables, data, method=padder.pad, verbose=True),
            ),
        )
        assert list(padded.shape[-2:]) == [14, 14]


@pytest.mark.parametrize("backend", BACKENDS)
def test_DomainPadding_zero_padding_dim(backend: str) -> None:
    """DomainPadding with zero padding on one dimension hits the p==0 branch."""
    with jax.default_device(jax.devices(backend)[0]):
        key = jax.random.PRNGKey(3)
        data = jax.random.normal(key, (2, 3, 10, 10), dtype=jnp.float32)
        # First dim padded, second dim has zero padding
        padder = DomainPadding(domain_padding=[0.2, 0.0])
        variables = padder.init(key, data)
        padded = cast(
            jnp.ndarray,
            cast(jnp.ndarray, padder.apply(variables, data, method=padder.pad)),
        )
        assert padded.shape[-2] == 14
        assert padded.shape[-1] == 10  # unchanged


@pytest.mark.parametrize("backend", BACKENDS)
def test_DomainPadding_unpad_zero_padding(backend: str) -> None:
    """DomainPadding.unpad with zero-padding fraction hits the slice(None) branch."""
    with jax.default_device(jax.devices(backend)[0]):
        key = jax.random.PRNGKey(4)
        data = jax.random.normal(key, (2, 3, 14, 10), dtype=jnp.float32)
        padder = DomainPadding(domain_padding=[0.2, 0.0])
        variables = padder.init(key, data)
        unpadded = cast(
            jnp.ndarray,
            cast(jnp.ndarray, padder.apply(variables, data, method=padder.unpad)),
        )
        assert unpadded.shape[-1] == 10  # zero-padded dim unchanged


@pytest.mark.parametrize("size,frac", [(16, 0.1), (11, 0.15), (7, 0.2), (13, 0.2)])
def test_DomainPadding_unpad_exact_inverse(size: int, frac: float) -> None:
    """unpad must exactly recover the original size regardless of rounding.

    Regression test: round(padded / (1 + 2*frac)) is only an approximate
    inverse of round(frac*orig) and previously returned an off-by-one size
    for some (size, frac) pairs, e.g. size=16, frac=0.1 -> 17 instead of 16.
    """
    key = jax.random.PRNGKey(0)
    data = jax.random.normal(key, (2, 3, size, size), dtype=jnp.float32)
    padder = DomainPadding(domain_padding=frac)
    variables = padder.init(key, data)
    padded = cast(jnp.ndarray, padder.apply(variables, data, method=padder.pad))
    unpadded = cast(jnp.ndarray, padder.apply(variables, padded, method=padder.unpad))
    assert unpadded.shape == data.shape


@pytest.mark.parametrize("backend", BACKENDS)
def test_DomainPadding_cache_hit(backend: str) -> None:
    """Calling pad twice with same resolution within one apply hits the cache."""
    with jax.default_device(jax.devices(backend)[0]):
        key = jax.random.PRNGKey(5)
        data = jax.random.normal(key, (2, 3, 10, 10), dtype=jnp.float32)
        padder = DomainPadding(domain_padding=0.2)
        variables = padder.init(key, data)

        def pad_twice(
            module: DomainPadding, x: jnp.ndarray
        ) -> tuple[jnp.ndarray, jnp.ndarray]:
            p1 = module.pad(x)
            p2 = module.pad(x)  # cache hit - same resolution
            return p1, p2

        p1, p2 = cast(
            "tuple[jnp.ndarray, jnp.ndarray]",
            cast(jnp.ndarray, padder.apply(variables, data, method=pad_twice)),
        )
        assert p1.shape == p2.shape


@pytest.mark.parametrize(
    "size,frac,factor,out_size",
    [
        (64, 0.25, 2, 128),
        (30, 0.1, 3, 90),
        (13, 0.2, 2, 26),
        (20, 0.2, 0.5, 10),
        (8, 0.1, 0.5, 4),
        (8, 0.1, 1.5, 12),
    ],
)
def test_DomainPadding_unpad_with_resolution_scaling(
    size: int, frac: float, factor: float, out_size: int
) -> None:
    """unpad removes exactly the padding when the layers in between rescale.

    The padded input is rescaled by `factor` (repetition upsamples, striding
    downsamples, other factors interpolate), so unpad must return as many
    points as rescaling the original gives. When the padding is a whole number
    of rescaled points, the values must match the rescaled original too.
    Regression test: unpad estimated the original size as s/(1 + 2*frac*factor)
    and cropped (s - orig)//2, so size 64, frac 0.25, factor 2 returned 96
    points from index 8 instead of 128 points from index 0. For non-integer
    factors it removed round(factor*pad) points per side, so size 8, frac 0.1
    returned 5 points instead of 4 at factor 0.5 and 11 instead of 12 at 1.5.
    """
    x = jnp.arange(size, dtype=jnp.float32).reshape(1, 1, size)
    padder = DomainPadding(domain_padding=frac, resolution_scaling_factor=factor)

    def rescale(v: jnp.ndarray) -> jnp.ndarray:
        if float(factor).is_integer():
            return jnp.repeat(v, int(factor), axis=-1)
        if float(1 / factor).is_integer():
            return v[..., :: int(1 / factor)]
        return resample(v, factor, -1)

    def pad_rescale_unpad(module: DomainPadding, v: jnp.ndarray) -> jnp.ndarray:
        return module.unpad(rescale(module.pad(v)))

    out = cast(jnp.ndarray, padder.apply({}, x, method=pad_rescale_unpad))
    assert out.shape == (1, 1, out_size)
    if float(factor * round(frac * size)).is_integer():
        np.testing.assert_array_equal(np.asarray(out), np.asarray(rescale(x)))


def test_DomainPadding_unpad_to_output_shape() -> None:
    """With output_shape, unpad keeps the centred window of that shape."""
    x = jnp.arange(9 * 10, dtype=jnp.float32).reshape(1, 1, 9, 10)
    padder = DomainPadding(domain_padding=0.25)

    def unpad(module: DomainPadding, v: jnp.ndarray) -> jnp.ndarray:
        return module.unpad(v, output_shape=(4, 10))

    out = cast(jnp.ndarray, padder.apply({}, x, method=unpad))
    np.testing.assert_array_equal(np.asarray(out), np.asarray(x[..., 2:6, :]))


def test_DomainPadding_unpad_rejects_wrong_output_shape_rank() -> None:
    """An output_shape with the wrong number of dimensions raises ValueError."""
    x = jnp.zeros((1, 1, 9, 10), dtype=jnp.float32)
    padder = DomainPadding(domain_padding=0.25)

    def unpad(module: DomainPadding, v: jnp.ndarray) -> jnp.ndarray:
        return module.unpad(v, output_shape=(4,))

    with pytest.raises(ValueError, match="one entry per spatial dimension"):
        padder.apply({}, x, method=unpad)

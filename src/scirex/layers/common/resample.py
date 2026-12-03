# SPDX-FileCopyrightText: 2026 ZenteiQ AiTech Innovations Pvt. Ltd.
# SPDX-License-Identifier: LGPL-3.0-only
# Portions derived from neuraloperator (https://github.com/neuraloperator/neuraloperator),
# Copyright (c) 2023 NeuralOperator developers, MIT License; see
# THIRD_PARTY_NOTICES.md.

"""Generic n-dimensional spectral resampling / interpolation utilities."""

import itertools
from collections.abc import Sequence
from typing import cast

import jax.numpy as jnp

# Coefficient of the cubic convolution kernel used by PyTorch's bicubic mode.
_CUBIC_A = -0.75


def _cubic_weights(t: jnp.ndarray) -> list[jnp.ndarray]:
    """Weights of the samples at offsets -1, 0, 1, 2 for a point at fraction t."""
    a = _CUBIC_A

    def near(d: jnp.ndarray) -> jnp.ndarray:  # |d| <= 1
        return ((a + 2) * d - (a + 3)) * d * d + 1

    def far(d: jnp.ndarray) -> jnp.ndarray:  # 1 < |d| < 2
        return ((a * d - 5 * a) * d + 8 * a) * d - 4 * a

    return [far(t + 1), near(t), near(1 - t), far(2 - t)]


def _interpolate_align_corners(
    x: jnp.ndarray, axis: int, new_size: int, cubic: bool
) -> jnp.ndarray:
    """Interpolate `x` along one axis with ``align_corners=True``.

    The first and last samples of the input and output sit at the same
    positions, so output sample ``i`` lies at input coordinate
    ``i * (old_size - 1) / (new_size - 1)``. ``cubic=False`` interpolates
    linearly between the two neighbouring samples; ``cubic=True`` uses the
    cubic convolution kernel of PyTorch's bicubic mode on the four neighbouring
    samples, repeating the edge sample beyond the boundary. This matches
    ``F.interpolate(..., align_corners=True)`` with ``mode="linear"`` or,
    applied to both axes, ``mode="bicubic"``.
    """
    axis = axis % x.ndim
    old_size = x.shape[axis]
    if new_size == old_size:
        return x
    if new_size > 1:
        coords = jnp.arange(new_size) * ((old_size - 1) / (new_size - 1))
    else:
        coords = jnp.zeros((1,))
    index = jnp.floor(coords).astype(jnp.int32)
    t = (coords - index).astype(x.dtype)
    shape = [1] * x.ndim
    shape[axis] = new_size

    if cubic:
        offsets = [-1, 0, 1, 2]
        weights = _cubic_weights(t)
    else:
        offsets = [0, 1]
        weights = [1 - t, t]

    out = jnp.zeros((), dtype=x.dtype)
    for offset, w in zip(offsets, weights):
        taps = jnp.take(x, jnp.clip(index + offset, 0, old_size - 1), axis=axis)
        out = out + taps * w.reshape(shape)
    return out


def resample(
    x: jnp.ndarray,
    res_scale: float | Sequence[float],
    axis: int | Sequence[int] | None,
    output_shape: tuple[int, ...] | None = None,
) -> jnp.ndarray:
    """A module for generic n-dimentional interpolation.

    For 1D and 2D inputs, the `resample` function interpolates directly in the
    spatial domain, linearly for 1D data and bicubically for 2D data, with
    ``align_corners=True``: the first and last grid points of the input and the
    output coincide, as in ``F.interpolate(..., align_corners=True)``.

    For 3D or higher-dimensional inputs, the `resample` function switches to a
    spectral interpolation method based on the Fourier transform. The input is
    transformed into the frequency domain using a real n-dimensional FFT, which
    decomposes the signal into its frequency components. By resizing this frequency
    representation and then applying an inverse FFT, the function achieves smooth,
    alias-free interpolation that preserves the signal's overall structure.

    Parameters
    ----------
    x : jnp.ndarray
            input activation of size (batch_size, channels, d1, ..., dN)
    res_scale: int or tuple
            Scaling factor along each of the dimensions in 'axis' parameter. If
            res_scale is scalar, then isotropic scaling is performed
    axis: axis or dimensions along which interpolation will be performed.
    output_shape : None or tuple[int]
    """
    if isinstance(res_scale, float | int):
        if axis is None:
            axis = list(range(2, x.ndim))
            res_scale = [res_scale] * len(axis)
        elif isinstance(axis, int):
            axis = [axis]
            res_scale = [res_scale]
        else:
            res_scale = [res_scale] * len(axis)
    else:
        assert len(res_scale) == len(
            cast("Sequence[int]", axis)
        ), "length of res_scale and axis are not same"

    # axis=None is only valid alongside a scalar res_scale, normalized to a
    # Sequence[int] above; a non-scalar res_scale requires the caller to have
    # already passed a matching Sequence[int] axis.
    axis = cast("Sequence[int]", axis)
    res_scale = cast("Sequence[float]", res_scale)

    old_size = tuple(x.shape[a] for a in axis)
    if output_shape is None:
        new_size = tuple([int(round(s * r)) for (s, r) in zip(old_size, res_scale)])
    else:
        new_size = output_shape

    if len(axis) == 1:
        # JAX equivalent of F.interpolate(..., mode="linear", align_corners=True)
        return _interpolate_align_corners(x, axis[0], new_size[0], cubic=False)

    if len(axis) == 2:
        # JAX equivalent of F.interpolate(..., mode="bicubic", align_corners=True)
        for ax, n in zip(axis, new_size):
            x = _interpolate_align_corners(x, ax, n, cubic=True)
        return x

    X = jnp.fft.rfftn(x.astype(jnp.float32), norm="forward", axes=axis)

    new_fft_size = list(new_size)
    new_fft_size[-1] = new_fft_size[-1] // 2 + 1  # Redundant last coefficient
    new_fft_size_c = [min(i, j) for (i, j) in zip(new_fft_size, X.shape[-len(axis) :])]
    out_fft = jnp.zeros([x.shape[0], x.shape[1], *new_fft_size], dtype=jnp.complex64)

    mode_indexing = [((None, m // 2), (-m // 2, None)) for m in new_fft_size_c[:-1]] + [
        ((None, new_fft_size_c[-1]),)
    ]
    for boundaries in itertools.product(*mode_indexing):
        idx_tuple = tuple([slice(None), slice(None)] + [slice(*b) for b in boundaries])
        out_fft = out_fft.at[idx_tuple].set(X[idx_tuple])

    y = jnp.fft.irfftn(out_fft, s=new_size, norm="forward", axes=axis)

    return y


def iterative_resample(
    x: jnp.ndarray, res_scale: float | list[float], axis: int | list[int]
) -> jnp.ndarray:
    """Resample `x` along one or several axes, one axis at a time.

    Each axis goes through the one-axis path of `resample`, which is linear
    interpolation with ``align_corners=True``.

    Parameters
    ----------
    x : jnp.ndarray
        Input array.
    res_scale : float or list[float]
        Resolution scale factor, one per axis if a list.
    axis : int or list[int]
        Axis or axes to resample.

    Returns
    -------
    jnp.ndarray
        The resampled array.

    Raises
    ------
    Exception
        If `axis` is not a list but `res_scale` is, or if their lengths differ.
    """
    if isinstance(axis, list) and isinstance(res_scale, float | int):
        res_scale = [res_scale] * len(axis)
    if not isinstance(axis, list) and isinstance(res_scale, list):
        raise Exception("Axis is not a list but Scale factors are")
    if (
        isinstance(axis, list)
        and isinstance(res_scale, list)
        and len(res_scale) != len(axis)
    ):
        raise Exception("Axis and Scale factor are in different sizes")

    if isinstance(axis, list):
        # guarded above: axis being a list guarantees res_scale is a list too,
        # either passed in that way or normalized on line 136.
        res_scale_list = cast("list[float]", res_scale)
        for i in range(len(res_scale_list)):
            rs = res_scale_list[i]
            a = axis[i]
            x = resample(x, rs, a)
        return x

    # guarded above: axis not being a list guarantees res_scale is a scalar float.
    res_scale = cast("float", res_scale)
    old_res = x.shape[axis]
    X = jnp.fft.rfft(x.astype(jnp.float32), axis=axis, norm="forward")
    newshape = list(x.shape)
    new_res = int(round(res_scale * newshape[axis]))
    newshape[axis] = new_res // 2 + 1

    Y = jnp.zeros(newshape, dtype=X.dtype)

    modes = min(new_res, old_res)
    sl = [slice(None)] * x.ndim
    sl[axis] = slice(0, modes // 2 + 1)
    Y = Y.at[tuple(sl)].set(X[tuple(sl)])
    y = jnp.fft.irfft(Y, n=new_res, axis=axis, norm="forward")
    return y

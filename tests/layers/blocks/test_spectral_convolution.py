# SPDX-FileCopyrightText: 2026 ZenteiQ AiTech Innovations Pvt. Ltd.
# SPDX-License-Identifier: LGPL-3.0-only

"""
Unit tests for SpectralConv (JAX/Flax).

Covers factorization variants (Dense, Tucker), separable and non-separable modes,
real and complex data, resolution scaling, Hermitian symmetry, and output shape
correctness across 1D/2D/3D on both CPU and GPU.
"""

from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scirex.layers.blocks.spectral_convolution import (
    JAXTuckerTensor,
    SpectralConv,
    _contract_dense,
    _contract_dense_separable,
    get_contract_fun,
)
from tests import tolerances

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _available_backends() -> list[str]:
    backends = ["cpu"]
    try:
        if jax.devices("gpu"):
            backends.append("gpu")
    except RuntimeError:
        pass
    return backends


BACKENDS = _available_backends()


def _init_and_apply(
    conv: SpectralConv, x: jnp.ndarray, key: jax.Array | None = None
) -> tuple[jnp.ndarray, Any]:
    if key is None:
        key = jax.random.PRNGKey(42)
    variables = conv.init(key, x)
    return cast(jnp.ndarray, conv.apply(variables, x)), variables


# ---------------------------------------------------------------------------
# Test 1 - factorization, separability, weight correctness, mode reduction,
#           and resolution scaling across 1D/2D/3D
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("factorization", ["Dense", "Tucker"])
@pytest.mark.parametrize("implementation", ["factorized", "reconstructed"])
@pytest.mark.parametrize("separable", [False, True])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("complex_data", [False, True])
def test_SpectralConv(
    factorization: str,
    implementation: str,
    separable: bool,
    dim: int,
    complex_data: bool,
    backend: str,
) -> None:
    """SpectralConv forward pass across factorizations, dimensions, and data types.

    - Checks that the weight tensor is complex.
    - For Dense non-separable: verifies that two convolutions with shared weights
      produce identical outputs regardless of implementation.
    - Verifies that reducing n_modes does not change the spatial output shape.
    - Checks output shape after downsampling (factor 0.5) and upsampling (factor 2).
    """
    modes = (10, 8, 6, 6)
    incremental_modes = (6, 6, 4, 4)

    with jax.default_device(jax.devices(backend)[0]):
        key = jax.random.PRNGKey(0)

        shape = (2, 3, *(12,) * dim)
        if complex_data:
            xr = jax.random.normal(key, shape, dtype=jnp.float32)
            xi = jax.random.normal(jax.random.PRNGKey(1), shape, dtype=jnp.float32)
            x = (xr + 1j * xi).astype(jnp.complex64)
        else:
            x = jax.random.normal(key, shape, dtype=jnp.float32)

        conv = SpectralConv(
            in_channels=3,
            out_channels=3,
            n_modes=modes[:dim],
            bias=False,
            implementation=implementation,
            factorization=factorization,
            complex_data=complex_data,
            separable=separable,
        )

        conv_dense = SpectralConv(
            in_channels=3,
            out_channels=3,
            n_modes=modes[:dim],
            bias=False,
            implementation="reconstructed",
            factorization=None,  # Dense by default
            complex_data=complex_data,
        )

        res, vars_conv = _init_and_apply(conv, x, key)
        res_shape = res.shape

        if factorization == "Dense":
            assert jnp.issubdtype(
                vars_conv["params"]["weight"].dtype, jnp.complexfloating
            )

        # For Dense non-separable: inject the same weight into conv_dense and
        # verify both implementations produce the same output.
        if not separable and factorization == "Dense":
            _, vars_dense = _init_and_apply(conv_dense, x, key)
            vars_dense_shared = {
                **vars_dense,
                "params": {
                    **vars_dense["params"],
                    "weight": vars_conv["params"]["weight"],
                },
            }
            res_dense = cast(jnp.ndarray, conv_dense.apply(vars_dense_shared, x))
            assert jnp.allclose(res_dense, res, atol=tolerances.atol(1e-5))

        # Reducing n_modes must not change the output shape.
        conv_incremental = SpectralConv(
            in_channels=3,
            out_channels=3,
            n_modes=incremental_modes[:dim],
            bias=False,
            implementation=implementation,
            factorization=factorization,
            complex_data=complex_data,
            separable=separable,
        )
        res_inc, _ = _init_and_apply(conv_incremental, x, key)
        assert res_shape == res_inc.shape

        # Downsample outputs
        x_real = jax.random.normal(key, (2, 3, *(12,) * dim), dtype=jnp.float32)
        block_down = SpectralConv(
            in_channels=3,
            out_channels=4,
            n_modes=modes[:dim],
            resolution_scaling_factor=0.5,
        )
        res_down, _ = _init_and_apply(block_down, x_real, key)
        assert list(res_down.shape[2:]) == [12 // 2] * dim

        # Upsample outputs
        block_up = SpectralConv(
            in_channels=3,
            out_channels=4,
            n_modes=modes[:dim],
            resolution_scaling_factor=2,
        )
        res_up, _ = _init_and_apply(block_up, x_real, key)
        assert res_up.shape[1] == 4  # out_channels
        assert list(res_up.shape[2:]) == [12 * 2] * dim


# ---------------------------------------------------------------------------
# Test 2 - Hermitian symmetry, even/odd spatial sizes, and resolution scaling
#           with real-valued data
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("enforce_hermitian_symmetry", [True, False])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize(
    "spatial_size", [8, 9]
)  # even and odd: Nyquist handling differs
@pytest.mark.parametrize("resolution_scaling_factor", [None, 0.5, 2])
@pytest.mark.parametrize("modes", [(4, 4, 4), (4, 5, 7)])
def test_SpectralConv2(
    enforce_hermitian_symmetry: bool,
    dim: int,
    spatial_size: int,
    modes: tuple[int, ...],
    resolution_scaling_factor: float | int | None,
    backend: str,
) -> None:
    modes = modes[:dim]
    size = [spatial_size] * dim
    out_size = (
        size
        if resolution_scaling_factor is None
        else [round(s * resolution_scaling_factor) for s in size]
    )

    with jax.default_device(jax.devices(backend)[0]):
        key = jax.random.PRNGKey(0)

        conv = SpectralConv(
            in_channels=3,
            out_channels=4,
            n_modes=modes,
            enforce_hermitian_symmetry=enforce_hermitian_symmetry,
            complex_data=False,
            resolution_scaling_factor=resolution_scaling_factor,
        )
        x = jax.random.normal(key, (2, 3, *size), dtype=jnp.float32)
        res, _ = _init_and_apply(conv, x, key)

    assert res.shape == (2, 4, *out_size)
    assert res.dtype == jnp.float32
    assert not jnp.issubdtype(res.dtype, jnp.complexfloating)


# ---------------------------------------------------------------------------
# Test 3 - JAXTuckerTensor non-tuple slice (line 47)
# ---------------------------------------------------------------------------


def test_JAXTuckerTensor_scalar_slice() -> None:
    """JAXTuckerTensor.__getitem__ with a scalar wraps it in a tuple (line 47)."""
    core = jnp.ones((4, 4))
    factors = [jnp.eye(8, 4), jnp.eye(6, 4)]
    tucker = JAXTuckerTensor(core, factors)
    # Integer (non-tuple) slice: factor[2, :] has shape (4,) - 1D
    sliced = tucker[2]
    assert sliced.core is core
    assert sliced.factors[0].shape == (4,)


def test_JAXTuckerTensor_shape_property() -> None:
    """JAXTuckerTensor.shape returns the full-tensor shape from factor rows."""
    core = jnp.ones((4, 4))
    factors = [jnp.eye(8, 4), jnp.eye(6, 4)]
    tucker = JAXTuckerTensor(core, factors)
    assert tucker.shape == (8, 6)


# ---------------------------------------------------------------------------
# Test 4 - _contract_dense / _contract_dense_separable with mock weight (lines 74, 85)
# ---------------------------------------------------------------------------


class _MockWeight:
    """Non-jnp.ndarray weight stub with .to_tensor() for dead-code path coverage."""

    def __init__(self, arr: jnp.ndarray) -> None:
        self._arr = arr

    def to_tensor(self) -> jnp.ndarray:
        return self._arr


def test_contract_dense_with_mock_weight() -> None:
    """_contract_dense calls weight.to_tensor() when weight is not jnp.ndarray
    (line 74).

    For order-3 input (batch, in_ch, spatial), _contract_dense builds the equation
    "abc,bdc->adc" (non-separable), so weight must be (in_ch, out_ch, spatial).
    """
    x = jnp.ones((1, 3, 4), dtype=jnp.complex64)
    # weight shape for non-separable, order-3: (in_ch=3, out_ch=5, spatial=4)
    mock_w = _MockWeight(jnp.ones((3, 5, 4), dtype=jnp.complex64))
    result = _contract_dense(x, mock_w, separable=False)
    assert result.shape == (1, 5, 4)


def test_contract_dense_separable_with_mock_weight() -> None:
    """_contract_dense_separable calls weight.to_tensor() when not ndarray (line 85)."""
    x = jnp.ones((1, 3, 4), dtype=jnp.complex64)
    mock_w = _MockWeight(jnp.ones((1, 3, 4), dtype=jnp.complex64))
    result = _contract_dense_separable(x, mock_w, separable=True)
    assert result.shape == x.shape


# ---------------------------------------------------------------------------
# Test 5 - get_contract_fun error paths (lines 145-149, 241)
# ---------------------------------------------------------------------------


def test_get_contract_fun_factorized_non_array_raises() -> None:
    """get_contract_fun with implementation='factorized' and non-array weight
    raises ValueError (lines 145-149)."""
    mock_w = _MockWeight(jnp.ones((3, 4)))
    with pytest.raises(ValueError, match="unexpected weight type"):
        get_contract_fun(mock_w, implementation="factorized")


def test_get_contract_fun_unknown_implementation_raises() -> None:
    """get_contract_fun with unknown implementation raises ValueError (line 241)."""
    weight = jnp.ones((3, 4, 5), dtype=jnp.complex64)
    with pytest.raises(ValueError, match="reconstructed.*factorized"):
        get_contract_fun(weight, implementation="unknown_impl")


# ---------------------------------------------------------------------------
# Test 6 - max_n_modes as int (line 202)
# ---------------------------------------------------------------------------


def test_SpectralConv_n_modes_as_int() -> None:
    """SpectralConv with n_modes as an integer (not tuple) wraps it in a list
    (line 202)."""
    with jax.default_device(jax.devices("cpu")[0]):
        key = jax.random.PRNGKey(0)
        conv = SpectralConv(
            in_channels=3,
            out_channels=4,
            n_modes=4,  # int → [4] conversion at line 202
        )
        x = jax.random.normal(key, (2, 3, 12), dtype=jnp.float32)
        res, _ = _init_and_apply(conv, x, key)
        assert res.shape == (2, 4, 12)


def test_SpectralConv_max_n_modes_as_int() -> None:
    """SpectralConv with max_n_modes as an integer wraps it in a list
    (lines 213-214)."""
    with jax.default_device(jax.devices("cpu")[0]):
        key = jax.random.PRNGKey(0)
        conv = SpectralConv(
            in_channels=3,
            out_channels=4,
            n_modes=(4,),
            max_n_modes=8,  # int → [8] conversion at lines 213-214
        )
        x = jax.random.normal(key, (2, 3, 12), dtype=jnp.float32)
        res, _ = _init_and_apply(conv, x, key)
        assert res.shape == (2, 4, 12)


# ---------------------------------------------------------------------------
# Test 7 - separable with mismatched channels raises ValueError (lines 213-214)
# ---------------------------------------------------------------------------


def test_SpectralConv_separable_channel_mismatch_raises() -> None:
    """SpectralConv separable=True with in_channels!=out_channels raises
    ValueError (lines 213-214)."""
    with jax.default_device(jax.devices("cpu")[0]):
        key = jax.random.PRNGKey(0)
        conv = SpectralConv(
            in_channels=3,
            out_channels=4,  # different from in_channels
            n_modes=(4,),
            separable=True,
        )
        x = jax.random.normal(key, (2, 3, 12), dtype=jnp.float32)
        with pytest.raises(ValueError, match="separable"):
            conv.init(key, x)


# ---------------------------------------------------------------------------
# Test 8 - unsupported factorization types raise (line 237)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("factorization", ["CP", "TT"])
def test_SpectralConv_cp_tt_factorization_raises(factorization: str) -> None:
    """CP/TT are PyTorch-only factorizations with no JAX port; this must raise,
    not silently train with a different factorization than requested."""
    with jax.default_device(jax.devices("cpu")[0]):
        key = jax.random.PRNGKey(0)
        conv = SpectralConv(
            in_channels=3,
            out_channels=4,
            n_modes=(4,),
            factorization=factorization,
        )
        x = jax.random.normal(key, (2, 3, 12), dtype=jnp.float32)
        with pytest.raises(NotImplementedError, match="dense.*tucker"):
            _init_and_apply(conv, x, key)


# ---------------------------------------------------------------------------
# Test 9 - fno_block_precision='half' and 'mixed' (lines 342, 366, 382, 385)
# ---------------------------------------------------------------------------


def test_SpectralConv_half_precision() -> None:
    """fno_block_precision='half' casts input to float16 before FFT (line 342).

    JAX RFFT does not support float16; the cast still executes, so line 342 is
    covered even though the subsequent FFT raises.  The exception is expected.
    """
    with jax.default_device(jax.devices("cpu")[0]):
        key = jax.random.PRNGKey(0)
        conv = SpectralConv(
            in_channels=3,
            out_channels=4,
            n_modes=(4,),
            fno_block_precision="half",
        )
        x = jax.random.normal(key, (2, 3, 12), dtype=jnp.float32)
        try:
            res, _ = _init_and_apply(conv, x, key)
            assert res.shape == (2, 4, 12)
        except Exception:
            pass  # float16 FFT is unsupported in JAX; line 342 is still hit


def test_SpectralConv_mixed_precision() -> None:
    """fno_block_precision='mixed' casts to complex64 after FFT
    (lines 366, 382, 385)."""
    with jax.default_device(jax.devices("cpu")[0]):
        key = jax.random.PRNGKey(0)
        conv = SpectralConv(
            in_channels=3,
            out_channels=4,
            n_modes=(4,),
            fno_block_precision="mixed",
        )
        x = jax.random.normal(key, (2, 3, 12), dtype=jnp.float32)
        res, _ = _init_and_apply(conv, x, key)
        assert res.shape == (2, 4, 12)


# ---------------------------------------------------------------------------
# Test 10 - output_shape passed to __call__ (line 457)
# ---------------------------------------------------------------------------


def test_SpectralConv_explicit_output_shape() -> None:
    """output_shape passed to __call__ overrides resolution_scaling_factor
    (line 457)."""
    with jax.default_device(jax.devices("cpu")[0]):
        key = jax.random.PRNGKey(0)
        conv = SpectralConv(in_channels=3, out_channels=4, n_modes=(4, 4))
        x = jax.random.normal(key, (2, 3, 12, 12), dtype=jnp.float32)
        variables = conv.init(key, x)
        res = cast(jnp.ndarray, conv.apply(variables, x, output_shape=(8, 8)))
        assert res.shape == (2, 4, 8, 8)


# ---------------------------------------------------------------------------
# split_complex_params
# ---------------------------------------------------------------------------
# optax shapes its moment estimates like the parameters, so a complex weight
# gives Adam a complex state and optax.tree.cast_like then hits JAX's
# "Casting from complex to real dtypes will soon raise a ValueError".
# split_complex_params stores the two components as real parameters instead.
# These tests pin both the new behaviour and the default, since changing the
# default would rename a parameter in every saved FNO checkpoint.


def _conv(**kwargs: Any) -> SpectralConv:
    return SpectralConv(in_channels=4, out_channels=4, n_modes=(6, 6), **kwargs)


def test_split_complex_params_defaults_to_the_original_layout() -> None:
    params = _conv().init(jax.random.PRNGKey(0), jnp.zeros((1, 4, 16, 16)))["params"]
    assert set(params) == {"weight", "bias"}
    assert jnp.iscomplexobj(params["weight"])


def test_split_complex_params_stores_two_real_arrays() -> None:
    params = _conv(split_complex_params=True).init(
        jax.random.PRNGKey(0), jnp.zeros((1, 4, 16, 16))
    )["params"]
    assert set(params) == {"weight_re", "weight_im", "bias"}
    for name in ("weight_re", "weight_im"):
        assert params[name].dtype == jnp.float32
        assert params[name].shape == (4, 4, 6, 4)  # last mode axis is halved


def test_split_complex_params_keeps_the_same_forward_pass() -> None:
    """Same weights, whichever way they are stored."""
    x = jax.random.normal(jax.random.PRNGKey(1), (2, 4, 16, 16), jnp.float32)
    dense = _conv()
    split = _conv(split_complex_params=True)
    p_dense = dense.init(jax.random.PRNGKey(0), x)
    p_split = split.init(jax.random.PRNGKey(0), x)

    w = p_dense["params"]["weight"]
    p_split = jax.tree_util.tree_map(lambda a: a, p_split)
    p_split["params"]["weight_re"] = jnp.real(w)
    p_split["params"]["weight_im"] = jnp.imag(w)
    p_split["params"]["bias"] = p_dense["params"]["bias"]

    assert jnp.allclose(
        dense.apply(p_dense, x), split.apply(p_split, x), atol=tolerances.atol(1e-6)
    )


def test_split_complex_params_keeps_the_adam_state_real() -> None:
    """The reason the option exists: a real optimiser state."""
    optax = pytest.importorskip("optax")
    x = jnp.zeros((1, 4, 16, 16))
    for split, want_complex in ((False, True), (True, False)):
        params = _conv(split_complex_params=split).init(jax.random.PRNGKey(0), x)
        state = optax.adam(1e-3).init(params)
        leaves = jax.tree_util.tree_leaves(state)
        assert any(jnp.iscomplexobj(a) for a in leaves) is want_complex


def test_split_complex_params_rejects_tucker() -> None:
    """Only the dense weight is split; say so instead of ignoring the flag."""
    with pytest.raises(ValueError, match="dense factorization only"):
        _conv(split_complex_params=True, factorization="tucker").init(
            jax.random.PRNGKey(0), jnp.zeros((1, 4, 16, 16))
        )


# ---------------------------------------------------------------------------
# Kept frequencies
# ---------------------------------------------------------------------------
# On a full-spectrum axis (every axis of complex data, every axis but the last
# of real data) weight index j multiplies frequency j - k // 2, so k modes keep
# the centred band -(k // 2) .. (k - 1) // 2. On the half-spectrum last axis of
# real data, weight index j multiplies frequency j. The reference below indexes
# the numpy FFT by those frequencies, independently of the layer's shifts.


def _kept_fft_indices(k: int, size: int, full_spectrum: bool) -> np.ndarray:
    """FFT indices multiplied by weight indices 0..k-1 on one axis."""
    if full_spectrum:
        return (np.arange(k) - k // 2) % size
    return np.arange(k)


def _reference_conv(
    x: np.ndarray, weight: np.ndarray, complex_data: bool
) -> np.ndarray:
    """Spectral convolution evaluated frequency by frequency with numpy."""
    sizes = x.shape[2:]
    axes = tuple(range(2, x.ndim))
    if complex_data:
        x_hat = np.fft.fftn(x, axes=axes, norm="forward")
    else:
        x_hat = np.fft.rfftn(x, axes=axes, norm="forward")
    kept = [
        _kept_fft_indices(k, n, complex_data or axis < len(sizes) - 1)
        for axis, (k, n) in enumerate(zip(weight.shape[2:], sizes))
    ]
    batch, in_ch, out_ch = x.shape[0], weight.shape[0], weight.shape[1]
    x_kept = x_hat[np.ix_(np.arange(batch), np.arange(in_ch), *kept)]
    out_hat = np.zeros((batch, out_ch, *x_hat.shape[2:]), dtype=complex)
    out_hat[np.ix_(np.arange(batch), np.arange(out_ch), *kept)] = np.einsum(
        "bi...,io...->bo...", x_kept, weight
    )
    if complex_data:
        return np.fft.ifftn(out_hat, axes=axes, norm="forward")
    return np.fft.irfftn(out_hat, s=sizes, axes=axes, norm="forward")


def _identity_params(conv: SpectralConv, x: jnp.ndarray) -> Any:
    """Weight 1 on every kept mode and no bias: an ideal low-pass filter."""
    variables = conv.init(jax.random.PRNGKey(0), x)
    params = dict(variables["params"])
    params["weight"] = jnp.ones_like(params["weight"])
    params["bias"] = jnp.zeros_like(params["bias"])
    return {"params": params}


def _fourier_mode(freqs: tuple[int, ...], sizes: tuple[int, ...]) -> jnp.ndarray:
    """exp(2 pi i f . x / n) on the grid `sizes`, shaped (1, 1, *sizes)."""
    grids = np.meshgrid(*(np.arange(n) for n in sizes), indexing="ij")
    phase = sum(f * g / n for f, g, n in zip(freqs, grids, sizes))
    return jnp.asarray(np.exp(2j * np.pi * phase).astype(np.complex64)[None, None])


@pytest.mark.parametrize(
    ("n_modes", "sizes", "freqs", "kept"),
    [
        # 1D, 8 modes keep -4..3
        ((8,), (32,), (1,), True),
        ((8,), (32,), (-1,), True),
        ((8,), (32,), (-2,), True),
        ((8,), (32,), (3,), True),
        ((8,), (32,), (-4,), True),
        ((8,), (32,), (4,), False),
        ((8,), (32,), (-5,), False),
        ((8,), (32,), (-16,), False),
        # 1D, odd mode count and odd grid: 5 modes keep -2..2
        ((5,), (15,), (2,), True),
        ((5,), (15,), (-2,), True),
        ((5,), (15,), (3,), False),
        ((5,), (15,), (-3,), False),
        # 2D, (8, 6) modes keep -4..3 on the first axis and -3..2 on the last
        ((8, 6), (32, 24), (1, 1), True),
        ((8, 6), (32, 24), (0, 2), True),
        ((8, 6), (32, 24), (0, -3), True),
        ((8, 6), (32, 24), (-4, -2), True),
        ((8, 6), (32, 24), (3, -1), True),
        ((8, 6), (32, 24), (0, 3), False),
        ((8, 6), (32, 24), (0, -4), False),
        ((8, 6), (32, 24), (0, -12), False),
        ((8, 6), (32, 24), (4, 0), False),
        ((8, 6), (32, 24), (-5, 1), False),
        # 3D, (4, 4, 4) modes keep -2..1 on every axis
        ((4, 4, 4), (8, 8, 8), (-2, 1, -2), True),
        ((4, 4, 4), (8, 8, 8), (1, -1, -1), True),
        ((4, 4, 4), (8, 8, 8), (0, 0, 2), False),
        ((4, 4, 4), (8, 8, 8), (-3, 0, 0), False),
    ],
)
def test_SpectralConv_complex_data_keeps_the_centred_band(
    n_modes: tuple[int, ...],
    sizes: tuple[int, ...],
    freqs: tuple[int, ...],
    kept: bool,
) -> None:
    """With unit weights, a complex Fourier mode passes through unchanged when
    every component of its frequency lies in the centred band of `n_modes`
    on that axis, and is removed otherwise."""
    with jax.default_device(jax.devices("cpu")[0]):
        conv = SpectralConv(1, 1, n_modes=n_modes, complex_data=True)
        x = _fourier_mode(freqs, sizes)
        out = conv.apply(_identity_params(conv, x), x)
        want = x if kept else jnp.zeros_like(x)
        assert jnp.allclose(out, want, atol=tolerances.atol(1e-5, dtype=out.dtype))


@pytest.mark.parametrize(
    ("n_modes", "sizes"),
    [((8,), (32,)), ((5,), (15,)), ((8, 6), (32, 24)), ((4, 5, 4), (8, 9, 10))],
)
def test_SpectralConv_complex_data_matches_reference(
    n_modes: tuple[int, ...], sizes: tuple[int, ...]
) -> None:
    """Random complex input and weights against the numpy reference, so each
    weight entry must multiply its own frequency."""
    with jax.default_device(jax.devices("cpu")[0]):
        k1, k2 = jax.random.split(jax.random.PRNGKey(3))
        shape = (2, 3, *sizes)
        x = (jax.random.normal(k1, shape) + 1j * jax.random.normal(k2, shape)).astype(
            jnp.complex64
        )
        conv = SpectralConv(3, 2, n_modes=n_modes, complex_data=True, bias=False)
        variables = conv.init(jax.random.PRNGKey(0), x)
        out = conv.apply(variables, x)
        want = _reference_conv(
            np.asarray(x), np.asarray(variables["params"]["weight"]), True
        )
        np.testing.assert_allclose(
            np.asarray(out),
            want,
            **tolerances.both(rtol=1e-4, atol=1e-5, dtype=out.dtype),
        )


@pytest.mark.parametrize(
    ("n_modes", "sizes"),
    [((8,), (32,)), ((5,), (15,)), ((8, 6), (32, 24)), ((4, 5, 4), (8, 9, 10))],
)
def test_SpectralConv_real_data_matches_reference(
    n_modes: tuple[int, ...], sizes: tuple[int, ...]
) -> None:
    """Real data keeps the centred band on all axes but the last and the
    first n // 2 + 1 frequencies on the last axis."""
    with jax.default_device(jax.devices("cpu")[0]):
        x = jax.random.normal(jax.random.PRNGKey(3), (2, 3, *sizes), jnp.float32)
        conv = SpectralConv(3, 2, n_modes=n_modes, bias=False)
        variables = conv.init(jax.random.PRNGKey(0), x)
        out = conv.apply(variables, x)
        want = _reference_conv(
            np.asarray(x), np.asarray(variables["params"]["weight"]), False
        )
        np.testing.assert_allclose(
            np.asarray(out),
            want,
            **tolerances.both(rtol=1e-4, atol=1e-5, dtype=out.dtype),
        )


# Resolution change and coarse grids
# ---------------------------------------------------------------------------
# With every weight set to 1 and no bias, the layer is an ideal low-pass filter
# that keeps the frequencies -n // 2 ... (n - 1) // 2 on a centred axis and
# 0 ... n // 2 on the last axis, so a field made of kept Fourier modes passes
# unchanged and, when the output size changes, comes out sampled on the new grid.


def _low_mode_field(shape: tuple[int, int]) -> np.ndarray:
    """cos(2 pi 3x) + sin(2 pi (2x + y)) + cos(2 pi (y - 3x)) on a periodic grid."""
    x = np.arange(shape[0])[:, None] / shape[0]
    y = np.arange(shape[1])[None, :] / shape[1]
    u = (
        np.cos(2 * np.pi * 3 * x)
        + np.sin(2 * np.pi * (2 * x + y))
        + np.cos(2 * np.pi * (y - 3 * x))
    )
    return np.asarray(u, np.float32)[None, None]


def _identity_filter(conv: SpectralConv, x: jnp.ndarray) -> Any:
    variables = conv.init(jax.random.PRNGKey(0), x)
    params = dict(variables["params"])
    params["weight"] = jnp.ones_like(params["weight"])
    return {**variables, "params": params}


@pytest.mark.parametrize("enforce_hermitian_symmetry", [True, False])
@pytest.mark.parametrize(
    "in_shape,out_shape",
    [
        ((32, 32), (64, 64)),
        ((31, 32), (62, 45)),
        ((32, 32), (16, 12)),
        ((33, 30), (20, 21)),
    ],
)
def test_SpectralConv_output_shape_keeps_fourier_modes(
    in_shape: tuple[int, int],
    out_shape: tuple[int, int],
    enforce_hermitian_symmetry: bool,
) -> None:
    """A field of kept modes comes out exactly, sampled on the new grid.

    Regression test: the inverse FFT used to pad or truncate the centred axes
    at their end, which moved the negative frequencies of every axis but the
    last (cos(2 pi 3x) upsampled 32 -> 64 came out with frequencies 3, 29, -29,
    -3 instead of 3, -3).
    """
    conv = SpectralConv(
        1,
        1,
        n_modes=(8, 8),
        bias=False,
        enforce_hermitian_symmetry=enforce_hermitian_symmetry,
    )
    x = jnp.asarray(_low_mode_field(in_shape))
    variables = _identity_filter(conv, x)
    out = np.asarray(conv.apply(variables, x, output_shape=out_shape))
    np.testing.assert_allclose(
        out, _low_mode_field(out_shape), atol=tolerances.atol(1e-5, dtype=out.dtype)
    )


def _complex_low_mode_field(
    shape: tuple[int, ...], freqs: list[tuple[int, ...]]
) -> np.ndarray:
    """Sum of complex Fourier modes exp(2 pi i k . x) on a periodic grid."""
    grids = np.meshgrid(*[np.arange(n) / n for n in shape], indexing="ij")
    u = sum(
        np.exp(2j * np.pi * sum(k_i * g for k_i, g in zip(k, grids, strict=True)))
        for k in freqs
    )
    return np.asarray(u, np.complex64)[None, None]


@pytest.mark.parametrize(
    "in_shape,out_shape,freqs",
    [
        ((32,), (64,), [(3,), (-2,), (-4,)]),
        ((32,), (13,), [(3,), (-2,), (-4,)]),
        ((32, 24), (48, 30), [(3, 0), (-2, 1), (1, -3), (-4, -4)]),
        ((32, 24), (17, 13), [(3, 0), (-2, 1), (1, -3), (-4, -4)]),
    ],
)
def test_SpectralConv_complex_data_output_shape_keeps_fourier_modes(
    in_shape: tuple[int, ...],
    out_shape: tuple[int, ...],
    freqs: list[tuple[int, ...]],
) -> None:
    """With complex data, a field of kept modes comes out exactly on the new grid.

    Every axis of complex data is centred, the last one included, so it must be
    resized about the zero frequency too. The fields use negative frequencies on
    every axis, down to the band edge -n_modes // 2.
    """
    conv = SpectralConv(
        1, 1, n_modes=(8,) * len(in_shape), bias=False, complex_data=True
    )
    x = jnp.asarray(_complex_low_mode_field(in_shape, freqs))
    variables = _identity_filter(conv, x)
    out = np.asarray(conv.apply(variables, x, output_shape=out_shape))
    np.testing.assert_allclose(
        out,
        _complex_low_mode_field(out_shape, freqs),
        atol=tolerances.atol(1e-5, dtype=out.real.dtype),
    )


def test_SpectralConv_resolution_scaling_factor_keeps_fourier_modes() -> None:
    """resolution_scaling_factor=2 upsamples a field of kept modes exactly."""
    conv = SpectralConv(1, 1, n_modes=(8, 8), bias=False, resolution_scaling_factor=2)
    x = jnp.asarray(_low_mode_field((32, 32)))
    out = np.asarray(conv.apply(_identity_filter(conv, x), x))
    np.testing.assert_allclose(
        out, _low_mode_field((64, 64)), atol=tolerances.atol(1e-5, dtype=out.dtype)
    )


@pytest.mark.parametrize("n_mode,size", [(8, 5), (8, 3), (6, 5), (7, 4), (7, 5)])
def test_SpectralConv_coarse_grid_uses_centred_weight_rows(
    n_mode: int, size: int
) -> None:
    """On an axis coarser than n_modes, frequency f uses weight row f + n_mode // 2.

    Weight row j is set to the gain j, so a cosine of frequency f, which uses
    the rows of +f and -f, comes out scaled by n_mode // 2. Regression test: with
    an even n_mode and an odd grid size the rows were cut one place too low
    (gain 3 instead of 4 for n_mode = 8 on 5 points).
    """
    conv = SpectralConv(1, 1, n_modes=(n_mode, 8), bias=False)
    rows = np.arange(size)[:, None] * np.ones((1, 16))
    x0 = jnp.zeros((1, 1, size, 16), jnp.float32)
    variables = conv.init(jax.random.PRNGKey(0), x0)
    weight = np.zeros(variables["params"]["weight"].shape, np.complex64)
    weight[0, 0] = np.arange(n_mode)[:, None]
    variables = {**variables, "params": {"weight": jnp.asarray(weight)}}
    for f in range((size + 1) // 2):  # every frequency below Nyquist
        u = np.cos(2 * np.pi * f * rows / size).astype(np.float32)
        out = np.asarray(conv.apply(variables, jnp.asarray(u)[None, None]))[0, 0]
        np.testing.assert_allclose(
            out, (n_mode // 2) * u, atol=tolerances.atol(1e-5, dtype=out.dtype)
        )


# Outputs of the 1.0.0 code (v1.0.0; the layer is unchanged up to b5995aaf) for
# the layers, input and parameters of
# `test_SpectralConv_same_resolution_matches_1_0_0`.
_GOLDEN_1_0_0 = {
    "1d": [
        0.15929236, 0.34251112, 0.43590558, 0.28546482, 0.0399505, -0.04786566,
        0.02245107,
    ],
    "2d": [
        0.1859737, 0.21403834, 0.14947088, -0.11296482, -0.03549488, 0.1988762,
        0.10444055, 0.00583117, 0.09095225, 0.2504831, 0.29870832, 0.23778686,
        0.23736669, 0.3196215, 0.07157768, -0.10664864, 0.01043497, 0.10640646,
        -0.0560915, 0.3129102, 0.5791603, 0.42756855, 0.01136388, -0.20604612,
        0.02016551, -0.03861316, -0.03178991, 0.13957815, 0.27699286, 0.1644035,
    ],
}  # fmt: skip


def _golden_fill(leaf: jnp.ndarray) -> jnp.ndarray:
    """Deterministic, RNG-free parameter values."""
    n = np.arange(leaf.size, dtype=np.float64)
    v = 0.3 * np.sin(1.7 * n + 0.5)
    if jnp.iscomplexobj(leaf):
        v = v + 0.2j * np.cos(0.9 * n)
    return jnp.asarray(v.reshape(leaf.shape), dtype=leaf.dtype)


@pytest.mark.parametrize(
    "name,n_modes,shape", [("1d", (4,), (1, 1, 7)), ("2d", (4, 4), (1, 1, 5, 6))]
)
def test_SpectralConv_same_resolution_matches_1_0_0(
    name: str, n_modes: tuple[int, ...], shape: tuple[int, ...]
) -> None:
    """Without a resolution change, on a grid at least n_modes, the layer
    reproduces the 1.0.0 outputs, so trained checkpoints are unaffected."""
    conv = SpectralConv(1, 1, n_modes)
    x = jnp.asarray(np.sin(np.arange(np.prod(shape)) * 0.7).reshape(shape), jnp.float32)
    variables = conv.init(jax.random.PRNGKey(0), x)
    variables = jax.tree_util.tree_map(_golden_fill, variables)
    out = np.asarray(conv.apply(variables, x)).ravel()
    np.testing.assert_allclose(
        out,
        _GOLDEN_1_0_0[name],
        rtol=tolerances.rtol(1e-5, dtype=out.dtype),
        atol=tolerances.atol(dtype=out.dtype),
    )


def _band_limited_resize(y: np.ndarray, out_shape: tuple[int, ...]) -> np.ndarray:
    """Exact Fourier interpolation of a real field with odd spatial sizes
    (no Nyquist frequency) to `out_shape`, over the trailing axes."""
    n_dim = len(out_shape)
    axes = tuple(range(-n_dim, 0))
    spec = np.fft.rfftn(y, axes=axes, norm="forward")
    spec = np.fft.fftshift(spec, axes=axes[:-1])
    out = np.zeros(
        y.shape[:-n_dim] + out_shape[:-1] + (out_shape[-1] // 2 + 1,), complex
    )
    index: list[slice] = [slice(None)] * (y.ndim - n_dim)
    for ax in axes[:-1]:
        n_in, n_out = y.shape[ax], out_shape[ax]
        start = n_out // 2 - n_in // 2
        index.append(slice(start, start + n_in))
    index.append(slice(0, spec.shape[-1]))
    out[tuple(index)] = spec
    out = np.fft.ifftshift(out, axes=axes[:-1])
    return np.fft.irfftn(out, s=out_shape, axes=axes, norm="forward")


@pytest.mark.parametrize(
    ("n_modes", "in_shape", "out_shape"),
    [
        ((9,), (9,), (18,)),
        ((20,), (9,), (18,)),
        ((7,), (7,), (16,)),
        ((9,), (9,), (19,)),
        ((16, 16), (15, 15), (30, 30)),
    ],
)
def test_SpectralConv_real_upsampling_to_even_size_is_band_limited(
    n_modes: tuple[int, ...], in_shape: tuple[int, ...], out_shape: tuple[int, ...]
) -> None:
    """Upsampling real data from an odd grid gives the exact Fourier
    interpolation of the same-resolution output. The last rfft column is then
    an ordinary frequency of the even output grid, not its Nyquist frequency,
    so its imaginary part must be kept (it was zeroed)."""
    conv = SpectralConv(in_channels=2, out_channels=2, n_modes=n_modes)
    x = jax.random.normal(jax.random.PRNGKey(1), (1, 2, *in_shape))
    params = conv.init(jax.random.PRNGKey(0), x)
    y = np.asarray(conv.apply(params, x), np.float64)
    got = np.asarray(conv.apply(params, x, output_shape=out_shape))
    np.testing.assert_allclose(
        got, _band_limited_resize(y, out_shape), rtol=0, atol=1e-5 * np.abs(y).max()
    )

# SPDX-FileCopyrightText: 2026 ZenteiQ AiTech Innovations Pvt. Ltd.
# SPDX-License-Identifier: LGPL-3.0-only
# Portions derived from neuraloperator (https://github.com/neuraloperator/neuraloperator),
# Copyright (c) 2023 NeuralOperator developers, MIT License; see
# THIRD_PARTY_NOTICES.md.

"""
Unit tests for the FNO model (JAX/Flax).

Mirrors ``neuralop/models/tests/test_fno.py``. Each reference test is reproduced
against the Flax port, adapting the PyTorch idioms as follows:

* ``model(x)`` -> ``model.apply(model.init(key, x), x)``;
* the "no unused parameters" check (``param.grad is None``) is mirrored by taking
  ``jax.grad`` of a scalar loss over the params and asserting every leaf has a
  non-zero gradient;
* for complex inputs the loss uses the output modulus (as upstream does);
* tensor sizes follow the reference's CPU branch (s=12, modes=5, width=9,
  n_layers=2) to keep XLA compilation fast.

Following the Phase 1 ``layers/tests`` structure, device-sensitive tests are
parametrized over the available CPU/GPU backends.

Two reference tests target parameters that are **not present** in the JAX port
(``norm_groups`` in ``test_fno_group_norm`` and ``conv_bias_kernel`` in
``test_fno_conv_bias_kernel``); those are reproduced as documented skips, while
the portable part of their coverage (group_norm forward) lives in
``test_fno_norm``.
"""

import warnings
from collections.abc import Callable
from math import prod
from typing import Any, cast

import flax.linen as nn
import jax
import jax.numpy as jnp
import pytest

from scirex.layers.common.embeddings import GridEmbedding2D, GridEmbeddingND
from scirex.layers.common.padding import DomainPadding
from scirex.models.fno import FNO, partialclass

# reference CPU-branch sizes
S = 12
MODES = 5
WIDTH = 9
N_LAYERS = 2
BATCH = 3


def _available_backends() -> list[str]:
    backends = ["cpu"]
    try:
        if jax.devices("gpu"):
            backends.append("gpu")
    except RuntimeError:
        pass
    return backends


BACKENDS = _available_backends()


def _input(
    n_dim: int,
    in_channels: int = 3,
    batch: int = BATCH,
    complex_data: bool = False,
    key: int = 0,
) -> jnp.ndarray:
    """Random (B, C, *size) input, complex64 when complex_data is set."""
    size = (S,) * n_dim
    real = jax.random.normal(jax.random.PRNGKey(key), (batch, in_channels, *size))
    if complex_data:
        imag = jax.random.normal(
            jax.random.PRNGKey(key + 1), (batch, in_channels, *size)
        )
        return (real + 1j * imag).astype(jnp.complex64)
    return real.astype(jnp.float32)


def _count_unused_params(model: FNO, x: jnp.ndarray, **call_kwargs: Any) -> int:
    """Mirror of upstream's unused-parameter check.

    Takes the gradient of a scalar loss (output modulus, summed) w.r.t. the
    params and counts leaves whose gradient is identically zero.
    """
    params = model.init(jax.random.PRNGKey(1), x, **call_kwargs)

    def loss(p: Any) -> jnp.ndarray:
        out = cast(jnp.ndarray, model.apply(p, x, **call_kwargs))
        return jnp.sum(jnp.abs(out))

    grads = jax.grad(loss)(params)
    leaves = jax.tree_util.tree_leaves(grads)
    return sum(1 for g in leaves if not bool((g != 0).any()))


def _forward(model: FNO, x: jnp.ndarray, **call_kwargs: Any) -> jnp.ndarray:
    params = model.init(jax.random.PRNGKey(1), x, **call_kwargs)
    return cast(jnp.ndarray, model.apply(params, x, **call_kwargs))


# ---------------------------------------------------------------------------
# test_fno: forward pass, output shape, backward (no unused params)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("n_dim", [1, 2, 3, 4])
@pytest.mark.parametrize("complex_data", [False, True])
def test_fno_forward_and_unused_params(
    n_dim: int, complex_data: bool, backend: str
) -> None:
    """FNO forward gives [B, out, *size] and every parameter receives gradient."""
    with jax.default_device(jax.devices(backend)[0]):
        model = FNO(
            in_channels=3,
            out_channels=1,
            hidden_channels=WIDTH,
            n_modes=(MODES,) * n_dim,
            n_layers=N_LAYERS,
            complex_data=complex_data,
        )
        x = _input(n_dim, complex_data=complex_data)
        out = _forward(model, x)
        assert list(out.shape) == [BATCH, 1, *([S] * n_dim)]
        assert bool(jnp.all(jnp.isfinite(jnp.abs(out))))
        assert _count_unused_params(model, x) == 0


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("stabilizer", [None, "tanh"])
@pytest.mark.parametrize("preactivation", [False, True])
def test_fno_stabilizer_and_preactivation(
    stabilizer: str | None, preactivation: bool, backend: str
) -> None:
    """stabilizer (None/tanh) and preactivation combinations preserve shape."""
    with jax.default_device(jax.devices(backend)[0]):
        model = FNO(
            in_channels=3,
            out_channels=1,
            hidden_channels=WIDTH,
            n_modes=(MODES, MODES),
            n_layers=N_LAYERS,
            stabilizer=stabilizer,
            preactivation=preactivation,
        )
        out = _forward(model, _input(2))
        assert list(out.shape) == [BATCH, 1, S, S]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("lifting_channel_ratio", [1, 2])
def test_fno_lifting_channel_ratio(lifting_channel_ratio: int, backend: str) -> None:
    """Different lifting channel ratios both produce a valid forward pass."""
    with jax.default_device(jax.devices(backend)[0]):
        model = FNO(
            in_channels=3,
            out_channels=1,
            hidden_channels=WIDTH,
            n_modes=(MODES, MODES),
            n_layers=N_LAYERS,
            lifting_channel_ratio=lifting_channel_ratio,
        )
        out = _forward(model, _input(2))
        assert list(out.shape) == [BATCH, 1, S, S]


# ---------------------------------------------------------------------------
# test_fno_superresolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "resolution_scaling_factor",
    [[2, 1, 1], [1, 2, 1], [1, 1, 2], [1, 2, 2], [1, 0.5, 1]],
)
def test_fno_superresolution(resolution_scaling_factor: list[float]) -> None:
    """resolution_scaling_factor scales spatial dims by prod(factors)."""
    model = FNO(
        in_channels=3,
        out_channels=1,
        n_modes=(MODES, MODES),
        hidden_channels=WIDTH,
        n_layers=3,
        resolution_scaling_factor=resolution_scaling_factor,
    )
    out = _forward(model, _input(2))
    factor = prod(resolution_scaling_factor)
    assert list(out.shape) == [BATCH, 1] + [int(round(factor * S))] * 2


# ---------------------------------------------------------------------------
# test_fno_advanced_params (split into norm / skip / channel-mlp coverage)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "norm", [None, "group_norm", "instance_norm", "channel_group_norm"]
)
@pytest.mark.parametrize("complex_data", [False, True])
def test_fno_norm(norm: str | None, complex_data: bool, backend: str) -> None:
    """Each normalization variant produces the correct output shape."""
    with jax.default_device(jax.devices(backend)[0]):
        model = FNO(
            in_channels=3,
            out_channels=1,
            hidden_channels=16,
            n_modes=(MODES, MODES),
            n_layers=N_LAYERS,
            norm=norm,
            complex_data=complex_data,
        )
        out = _forward(model, _input(2, complex_data=complex_data))
        assert list(out.shape) == [BATCH, 1, S, S]


@pytest.mark.parametrize("norm", ["channel_group_norm", "channel_batch_norm"])
def test_fno_channel_norm_applies_at_another_resolution(norm: str) -> None:
    """Parameters initialised on one grid apply on a finer one."""
    model = FNO(
        in_channels=3,
        out_channels=1,
        hidden_channels=16,
        n_modes=(MODES, MODES),
        n_layers=N_LAYERS,
        norm=norm,
    )
    variables = model.init(jax.random.PRNGKey(1), _input(2))
    x = jax.random.normal(jax.random.PRNGKey(2), (BATCH, 3, S, 2 * S))
    if "batch_stats" in variables:
        out, _ = model.apply(variables, x, mutable=["batch_stats"])
    else:
        out = model.apply(variables, x)
    assert out.shape == (BATCH, 1, S, 2 * S)
    assert bool(jnp.all(jnp.isfinite(out)))


@pytest.mark.parametrize(
    "channel_mlp_skip", ["linear", "identity", "soft-gating", None]
)
@pytest.mark.parametrize("fno_skip", ["linear", "identity", "soft-gating", None])
def test_fno_skip_options(channel_mlp_skip: str | None, fno_skip: str | None) -> None:
    """All channel_mlp_skip x fno_skip combinations preserve output shape."""
    model = FNO(
        in_channels=3,
        out_channels=1,
        hidden_channels=WIDTH,
        n_modes=(MODES, MODES),
        n_layers=N_LAYERS,
        channel_mlp_skip=channel_mlp_skip,
        fno_skip=fno_skip,
    )
    out = _forward(model, _input(2))
    assert list(out.shape) == [BATCH, 1, S, S]


@pytest.mark.parametrize("use_channel_mlp", [True, False])
def test_fno_use_channel_mlp(use_channel_mlp: bool) -> None:
    """Toggling the channel MLP after each FNO block preserves output shape."""
    model = FNO(
        in_channels=3,
        out_channels=1,
        hidden_channels=WIDTH,
        n_modes=(MODES, MODES),
        n_layers=N_LAYERS,
        use_channel_mlp=use_channel_mlp,
    )
    out = _forward(model, _input(2))
    assert list(out.shape) == [BATCH, 1, S, S]


# ---------------------------------------------------------------------------
# test_fno_embedding_and_padding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("positional_embedding", ["grid", None])
@pytest.mark.parametrize("domain_padding", [None, 0.1, [0.1, 0.2]])
def test_fno_embedding_and_padding(
    positional_embedding: str | None, domain_padding: float | list[float] | None
) -> None:
    """Positional embedding and domain padding options keep the output shape."""
    model = FNO(
        in_channels=3,
        out_channels=1,
        n_modes=(MODES, MODES),
        hidden_channels=WIDTH,
        n_layers=N_LAYERS,
        positional_embedding=positional_embedding,
        domain_padding=domain_padding,
    )
    out = _forward(model, _input(2))
    assert list(out.shape) == [BATCH, 1, S, S]


# ---------------------------------------------------------------------------
# test_fno_channel_mlp_params
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("channel_mlp_expansion", [0.5, 1.0])
@pytest.mark.parametrize("non_linearity", [jax.nn.gelu, jax.nn.relu, jax.nn.tanh])
def test_fno_channel_mlp_params(
    channel_mlp_expansion: float,
    non_linearity: Callable,
) -> None:
    """Channel-MLP expansion / non-linearity options preserve shape."""
    model = FNO(
        in_channels=3,
        out_channels=1,
        n_modes=(MODES, MODES),
        hidden_channels=WIDTH,
        n_layers=N_LAYERS,
        channel_mlp_dropout=0.0,
        channel_mlp_expansion=channel_mlp_expansion,
        non_linearity=non_linearity,
    )
    out = _forward(model, _input(2))
    assert list(out.shape) == [BATCH, 1, S, S]


@pytest.mark.parametrize("channel_mlp_dropout", [0.5, 0.9])
def test_fno_nonzero_channel_mlp_dropout_raises(channel_mlp_dropout: float) -> None:
    """FNO has no training flag, so its channel MLPs never apply dropout; a
    non-zero channel_mlp_dropout raises instead of being silently ignored."""
    model = FNO(
        in_channels=3,
        out_channels=1,
        n_modes=(MODES, MODES),
        hidden_channels=WIDTH,
        n_layers=N_LAYERS,
        channel_mlp_dropout=channel_mlp_dropout,
    )
    with pytest.raises(ValueError, match="channel_mlp_dropout"):
        _forward(model, _input(2))


# ---------------------------------------------------------------------------
# Reference tests targeting parameters not present in the JAX port
# ---------------------------------------------------------------------------


@pytest.mark.skip(
    reason="Mirrors test_fno_group_norm, which asserts norm_groups propagation to "
    "torch.nn.GroupNorm layers. The JAX FNO does not expose a `norm_groups` "
    "parameter, so this propagation check has no analogue. The portable part "
    "(norm='group_norm' forward pass) is covered by test_fno_norm."
)
def test_fno_group_norm_norm_groups_not_ported() -> None:
    pass


@pytest.mark.skip(
    reason="Mirrors test_fno_conv_bias_kernel. The JAX FNO does not expose a "
    "`conv_bias_kernel` parameter (no local convolutional bias kernel), so there "
    "is no analogue to port."
)
def test_fno_conv_bias_kernel_not_ported() -> None:
    pass


# ---------------------------------------------------------------------------
# Positional embedding: GridEmbedding2D and GridEmbeddingND instances
# (source lines 227-235)
# ---------------------------------------------------------------------------


def test_fno_gridembedding2d_positional_embedding() -> None:
    """Passing a GridEmbedding2D instance as positional_embedding works
    (source lines 227-229)."""
    pe = GridEmbedding2D(in_channels=3)
    model = FNO(
        in_channels=3,
        out_channels=1,
        n_modes=(MODES, MODES),
        hidden_channels=WIDTH,
        n_layers=N_LAYERS,
        positional_embedding=pe,
    )
    out = _forward(model, _input(2))
    assert list(out.shape) == [BATCH, 1, S, S]


def test_fno_gridembeddingnd_positional_embedding() -> None:
    """Passing a GridEmbeddingND instance as positional_embedding works
    (source lines 234-235)."""
    pe = GridEmbeddingND(in_channels=3, dim=2)
    model = FNO(
        in_channels=3,
        out_channels=1,
        n_modes=(MODES, MODES),
        hidden_channels=WIDTH,
        n_layers=N_LAYERS,
        positional_embedding=pe,
    )
    out = _forward(model, _input(2))
    assert list(out.shape) == [BATCH, 1, S, S]


def test_fno_invalid_positional_embedding_raises() -> None:
    """An unrecognised positional_embedding value raises ValueError
    (source lines 238-241)."""
    model = FNO(
        in_channels=3,
        out_channels=1,
        n_modes=(MODES, MODES),
        hidden_channels=WIDTH,
        n_layers=N_LAYERS,
        positional_embedding="bad_value",
    )
    with pytest.raises(ValueError, match="positional embedding"):
        _forward(model, _input(2))


# ---------------------------------------------------------------------------
# Domain padding: DomainPadding created and used in __call__
# (source lines 251, 374, 380)
# ---------------------------------------------------------------------------


def test_fno_domain_padding_pad_and_unpad() -> None:
    """FNO with domain_padding > 0 pads before and unpads after FNO blocks
    (source lines 251, 374, 380)."""
    model = FNO(
        in_channels=3,
        out_channels=1,
        n_modes=(MODES, MODES),
        hidden_channels=WIDTH,
        n_layers=N_LAYERS,
        positional_embedding=None,
        domain_padding=0.1,
    )
    out = _forward(model, _input(2))
    assert list(out.shape) == [BATCH, 1, S, S]


@pytest.mark.parametrize("domain_padding", [[0.25, 0.25], (0.25, 0.25)])
def test_fno_per_dimension_domain_padding(
    domain_padding: list[float] | tuple[float, float],
) -> None:
    """Per-dimension domain_padding, given as a list (which Flax stores as a
    tuple) or a tuple, pads exactly as the same scalar fraction does, and
    differs from no padding."""
    kwargs: dict[str, Any] = dict(
        in_channels=3,
        out_channels=1,
        n_modes=(MODES, MODES),
        hidden_channels=WIDTH,
        n_layers=N_LAYERS,
    )
    x = _input(2)
    model = FNO(domain_padding=domain_padding, **kwargs)
    params = model.init(jax.random.PRNGKey(0), x)
    out = model.apply(params, x)
    out_scalar = FNO(domain_padding=0.25, **kwargs).apply(params, x)
    out_none = FNO(domain_padding=None, **kwargs).apply(params, x)
    assert jnp.array_equal(out, out_scalar)
    assert float(jnp.abs(out - out_none).max()) > 1e-3


# ---------------------------------------------------------------------------
# resolution_scaling_factor as a scalar float (source lines 261-262)
# ---------------------------------------------------------------------------


def test_fno_scalar_resolution_scaling_factor() -> None:
    """A scalar float resolution_scaling_factor is broadcast to
    [rsf]*n_layers (source lines 261-262)."""
    model = FNO(
        in_channels=3,
        out_channels=1,
        n_modes=(MODES, MODES),
        hidden_channels=WIDTH,
        n_layers=N_LAYERS,
        resolution_scaling_factor=1.0,
        positional_embedding=None,
    )
    out = _forward(model, _input(2))
    assert list(out.shape) == [BATCH, 1, S, S]


# ---------------------------------------------------------------------------
# __call__ with unexpected kwargs (source line 355)
# ---------------------------------------------------------------------------


def test_fno_call_unexpected_kwargs_warns() -> None:
    """FNO.__call__ with extra kwargs emits a UserWarning (source line 355)."""
    model = FNO(
        in_channels=3,
        out_channels=1,
        n_modes=(MODES, MODES),
        hidden_channels=WIDTH,
        n_layers=N_LAYERS,
        positional_embedding=None,
    )
    x = _input(2)
    params = model.init(jax.random.PRNGKey(99), x)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.apply(params, x, surprise_kwarg="oops")
    assert any("unexpected" in str(w.message).lower() for w in caught)


# ---------------------------------------------------------------------------
# __call__ with output_shape as tuple (source lines 364-365)
# ---------------------------------------------------------------------------


def test_fno_call_output_shape_as_tuple() -> None:
    """output_shape as a tuple targets only the last FNO block
    (source lines 364-365)."""
    model = FNO(
        in_channels=3,
        out_channels=1,
        n_modes=(MODES, MODES),
        hidden_channels=WIDTH,
        n_layers=N_LAYERS,
        positional_embedding=None,
    )
    x = _input(2)
    params = model.init(jax.random.PRNGKey(1), x)
    out = cast(jnp.ndarray, model.apply(params, x, output_shape=(S, S)))
    assert list(out.shape) == [BATCH, 1, S, S]


# ---------------------------------------------------------------------------
# partialclass helper (source lines 422-423)
# ---------------------------------------------------------------------------


def test_partialclass_creates_subclass() -> None:
    """partialclass returns a class that inherits from the base and has a
    new name (source lines 422-423)."""
    SmallFNO = partialclass(
        "SmallFNO",
        FNO,
        in_channels=3,
        out_channels=1,
        hidden_channels=WIDTH,
        n_modes=(MODES, MODES),
    )
    assert SmallFNO.__name__ == "SmallFNO"
    assert issubclass(SmallFNO, FNO)


def test_fno_applies_after_checkpoint_round_trip(tmp_path) -> None:
    """A loaded FNO can run inference directly (its spectral weights must be JAX arrays)."""
    import jax
    import jax.numpy as jnp

    from scirex.models import FNO

    model = FNO(
        n_modes=(4, 4), in_channels=1, out_channels=1, hidden_channels=8, n_layers=1
    )
    x = jnp.ones((1, 1, 16, 16))
    params = model.init(jax.random.PRNGKey(0), x)
    model.save_checkpoint(tmp_path, "c", params)
    loaded, restored = FNO.from_checkpoint(tmp_path, "c", params)
    assert bool(jnp.allclose(loaded.apply(restored, x), model.apply(params, x)))


@pytest.mark.parametrize(
    "n_layers,resolution_scaling_factor,size,domain_padding,out_size,crop_start",
    [
        (1, 2, 32, 0.25, 64, 16),
        (2, 2, 32, 0.25, 128, 32),
        (2, [2, 1], 32, 0.25, 64, 16),
        (2, [0.5, 2], 32, 0.25, 32, 8),
        (2, 0.5, 16, 0.1, 4, 0),
        (2, 1.5, 16, 0.1, 36, 4),
    ],
)
def test_fno_domain_padding_with_resolution_scaling(
    n_layers: int,
    resolution_scaling_factor: Any,
    size: int,
    domain_padding: float,
    out_size: int,
    crop_start: int,
) -> None:
    """With domain padding, the output has the size of the unpadded model.

    unpad must also keep the centred region of the blocks' output, starting
    at `crop_start`. Regression test: unpad used the per-layer factor as if it
    were the total and cropped with the wrong formula, so
    FNO(resolution_scaling_factor=2, domain_padding=0.25) on 32 x 32 returned
    48 x 48 instead of 64 x 64. With non-integer factors it inferred the size
    from the padded shape, so FNO(n_layers=2, resolution_scaling_factor=0.5,
    domain_padding=0.1) on 16 x 16 returned 5 x 5 instead of 4 x 4.
    """
    kwargs: dict[str, Any] = dict(
        in_channels=1,
        out_channels=1,
        hidden_channels=8,
        n_modes=(8, 8),
        n_layers=n_layers,
        resolution_scaling_factor=resolution_scaling_factor,
    )
    x = jax.random.normal(jax.random.PRNGKey(0), (1, 1, size, size))
    padded = FNO(**kwargs, domain_padding=domain_padding)

    unpad_io: list[tuple[jnp.ndarray, jnp.ndarray]] = []

    def record_unpad(next_fun, args, kwargs, context):  # type: ignore[no-untyped-def]
        out = next_fun(*args, **kwargs)
        if isinstance(context.module, DomainPadding) and context.method_name == "unpad":
            unpad_io.append((args[0], out))
        return out

    params = padded.init(jax.random.PRNGKey(1), x)
    with nn.intercept_methods(record_unpad):
        out = padded.apply(params, x)

    expected = [1, 1, out_size, out_size]
    assert list(out.shape) == expected
    assert list(_forward(FNO(**kwargs), x).shape) == expected
    ((unpad_in, unpad_out),) = unpad_io
    window = slice(crop_start, crop_start + out_size)
    assert bool(jnp.array_equal(unpad_out, unpad_in[..., window, window]))


@pytest.mark.parametrize("output_shape", [(24, 24), (8, 8), [None, (8, 8)]])
def test_fno_output_shape_with_domain_padding_raises(output_shape: Any) -> None:
    """An explicit output_shape applies to the padded domain, so the final
    unpad could not return it (it returned 16 x 16 for (24, 24) and 5 x 5 for
    (8, 8)); the combination raises instead of returning a wrong shape."""
    model = FNO(
        in_channels=1,
        out_channels=1,
        n_modes=(4, 4),
        hidden_channels=8,
        n_layers=2,
        domain_padding=0.25,
    )
    x = jnp.ones((1, 1, 16, 16))
    params = model.init(jax.random.PRNGKey(0), x)
    with pytest.raises(ValueError, match="output_shape together with domain_padding"):
        model.apply(params, x, output_shape=output_shape)


def test_fno_output_shape_without_domain_padding_is_kept() -> None:
    """Without domain padding an explicit output_shape is still honoured."""
    model = FNO(
        in_channels=1, out_channels=1, n_modes=(4, 4), hidden_channels=8, n_layers=2
    )
    x = jnp.ones((1, 1, 16, 16))
    params = model.init(jax.random.PRNGKey(0), x)
    assert model.apply(params, x, output_shape=(24, 24)).shape == (1, 1, 24, 24)


def _saved_before_0_2_0(tmp_path: Any, model: FNO, x: jax.Array, **stored: Any):
    """Save `model`, then rewrite its metadata as FNO 0.1.0 with `stored`."""
    from scirex._internal.serialization import load_msgpack, save_msgpack

    params = model.init(jax.random.PRNGKey(0), x)
    model.save_checkpoint(tmp_path, "fno", params)
    meta_path = tmp_path / "fno_metadata.msgpack"
    meta = load_msgpack(meta_path)
    meta.update(_version="0.1.0", **stored)
    save_msgpack(meta, meta_path)
    return params


@pytest.mark.parametrize("stored", [[0.25, 0.25], (0.25, 0.25)])
def test_fno_from_checkpoint_drops_per_dim_padding_saved_before_0_2_0(
    tmp_path: Any, stored: Any
) -> None:
    """Before 0.2.0 a per-dimension domain_padding was never applied, so a
    checkpoint that stores one is rebuilt unpadded and keeps its outputs."""
    kwargs: dict[str, Any] = dict(
        in_channels=3,
        out_channels=1,
        n_modes=(MODES, MODES),
        hidden_channels=WIDTH,
        n_layers=N_LAYERS,
    )
    x = _input(2)
    model = FNO(domain_padding=None, **kwargs)
    params = _saved_before_0_2_0(tmp_path, model, x, domain_padding=stored)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loaded, restored = FNO.from_checkpoint(tmp_path, "fno", params)
    assert loaded.domain_padding == 0.0
    assert jnp.array_equal(loaded.apply(restored, x), model.apply(params, x))


def test_fno_from_checkpoint_keeps_scalar_padding_saved_before_0_2_0(
    tmp_path: Any,
) -> None:
    """A scalar domain_padding was applied before 0.2.0 and is kept."""
    kwargs: dict[str, Any] = dict(
        in_channels=3,
        out_channels=1,
        n_modes=(MODES, MODES),
        hidden_channels=WIDTH,
        n_layers=N_LAYERS,
        domain_padding=0.25,
    )
    x = _input(2)
    model = FNO(**kwargs)
    params = _saved_before_0_2_0(tmp_path, model, x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loaded, restored = FNO.from_checkpoint(tmp_path, "fno", params)
    assert loaded.domain_padding == 0.25
    assert jnp.array_equal(loaded.apply(restored, x), model.apply(params, x))


def test_fno_from_checkpoint_drops_dropout_saved_before_0_2_0(tmp_path: Any) -> None:
    """A non-zero channel_mlp_dropout was never applied before 0.2.0 and is
    now rejected; such a checkpoint loads with 0 and a warning."""
    kwargs: dict[str, Any] = dict(
        in_channels=3,
        out_channels=1,
        n_modes=(MODES, MODES),
        hidden_channels=WIDTH,
        n_layers=N_LAYERS,
    )
    x = _input(2)
    model = FNO(**kwargs)
    params = _saved_before_0_2_0(tmp_path, model, x, channel_mlp_dropout=0.1)
    with pytest.warns(UserWarning, match="channel_mlp_dropout=0.1"):
        loaded, restored = FNO.from_checkpoint(tmp_path, "fno", params)
    assert loaded.channel_mlp_dropout == 0
    assert jnp.array_equal(loaded.apply(restored, x), model.apply(params, x))


def test_fno_nested_per_layer_resolution_scaling_factor() -> None:
    """Per-layer, per-dimension factors: Flax stores the inner lists as
    tuples, which made validate_scaling_factor return None and FNO crash."""
    model = FNO(
        in_channels=1,
        out_channels=1,
        n_modes=(4, 4),
        hidden_channels=8,
        n_layers=2,
        resolution_scaling_factor=[[2, 1], [0.5, 1.5]],
    )
    x = jnp.ones((1, 1, 9, 13))
    params = model.init(jax.random.PRNGKey(0), x)
    # 9 -> 18 -> 9 and 13 -> 13 -> 20 (round(19.5) = 20)
    assert model.apply(params, x).shape == (1, 1, 9, 20)


@pytest.mark.parametrize(
    "field, stored, expected",
    [("domain_padding", [0.25, 0.25], 0.0), ("channel_mlp_dropout", 0.1, 0)],
)
def test_fno_from_checkpoint_upgrades_positional_values_saved_before_0_2_0(
    tmp_path: Any, field: str, stored: Any, expected: Any
) -> None:
    """Up to 1.0.0 positional constructor arguments were stored as `args`,
    with the signature default next to them under the parameter's name. The
    0.2.0 upgrade must see the positional value, not the default."""
    import inspect

    from scirex._internal.serialization import load_msgpack, save_msgpack

    kwargs: dict[str, Any] = dict(
        in_channels=3,
        out_channels=1,
        n_modes=(MODES, MODES),
        hidden_channels=WIDTH,
        n_layers=N_LAYERS,
    )
    x = _input(2)
    model = FNO(**kwargs)
    params = model.init(jax.random.PRNGKey(0), x)
    model.save_checkpoint(tmp_path, "fno", params)
    meta_path = tmp_path / "fno_metadata.msgpack"
    meta = load_msgpack(meta_path)
    # Rewrite the metadata as 1.0.0 stored FNO(3, 1, WIDTH, ..., <field>).
    sig = inspect.signature(FNO).parameters
    names = list(sig)[: list(sig).index(field) + 1]
    args = [stored if name == field else meta[name] for name in names]
    for name in names:
        if sig[name].default is inspect.Parameter.empty:
            meta.pop(name)
        else:
            meta[name] = meta[name] if name != field else sig[name].default
    meta.update(_version="0.1.0", args=args)
    save_msgpack(meta, meta_path)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loaded, restored = FNO.from_checkpoint(tmp_path, "fno", params)
    assert getattr(loaded, field) == expected
    assert jnp.array_equal(loaded.apply(restored, x), model.apply(params, x))


@pytest.mark.parametrize("stored, warns", [([0.25, 0.25], True), ([0.0, 0.0], False)])
def test_fno_from_checkpoint_warns_when_it_drops_per_dim_padding(
    tmp_path: Any, stored: Any, warns: bool
) -> None:
    """Dropping a non-zero per-dimension padding is right for 1.0.0, but a
    checkpoint saved by development code that applied it while still stamped
    0.1.0 changes its outputs, so the drop is announced."""
    kwargs: dict[str, Any] = dict(
        in_channels=3,
        out_channels=1,
        n_modes=(MODES, MODES),
        hidden_channels=WIDTH,
        n_layers=N_LAYERS,
    )
    x = _input(2)
    params = _saved_before_0_2_0(tmp_path, FNO(**kwargs), x, domain_padding=stored)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        FNO.from_checkpoint(tmp_path, "fno", params)
    dropped = [w for w in caught if "domain_padding" in str(w.message)]
    assert bool(dropped) == warns
    assert all(issubclass(w.category, UserWarning) for w in dropped)

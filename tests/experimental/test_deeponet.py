# SPDX-FileCopyrightText: 2026 ZenteiQ AiTech Innovations Pvt. Ltd.
# SPDX-License-Identifier: LGPL-3.0-only

"""Unit tests for the experimental DeepONet (JAX/Flax).

The four tests the new-example guide requires of every model (output shape,
finite gradients, a tiny overfit, an unknown config key refused), plus the
two query layouts, the split-branch multi-output form against a hand-written
inner product, and a checkpoint round trip.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from zencfg.bunch import Bunch

from scirex.experimental.deeponet import DeepONet
from scirex.models import get_model_jax

TINY = dict(latent_dim=8, branch_layers=(16,), trunk_layers=(16,))


def _build(n_sensors: int = 6, coord_dim: int = 2, out_channels: int = 3, **kw):
    model = DeepONet(
        n_sensors=n_sensors,
        coord_dim=coord_dim,
        out_channels=out_channels,
        **TINY,
        **kw,
    )
    u = jnp.ones((1, n_sensors), jnp.float32)
    y = jnp.zeros((5, coord_dim), jnp.float32)
    params = model.init(jax.random.PRNGKey(0), u, y)
    return model, params


@pytest.mark.parametrize("coord_dim", [1, 2, 3])
@pytest.mark.parametrize("out_channels", [1, 3])
def test_output_shape_shared_queries(coord_dim: int, out_channels: int) -> None:
    model, params = _build(coord_dim=coord_dim, out_channels=out_channels)
    u = jax.random.normal(jax.random.PRNGKey(1), (4, 6))
    y = jax.random.uniform(jax.random.PRNGKey(2), (7, coord_dim))
    out = model.apply(params, u, y)
    assert out.shape == (4, 7, out_channels)
    assert out.dtype == jnp.float32


def test_per_sample_queries_match_shared_queries() -> None:
    model, params = _build()
    u = jax.random.normal(jax.random.PRNGKey(1), (3, 6))
    y = jax.random.uniform(jax.random.PRNGKey(2), (7, 2))
    shared = model.apply(params, u, y)
    per_sample = model.apply(params, u, jnp.broadcast_to(y, (3, 7, 2)))
    np.testing.assert_allclose(per_sample, shared, rtol=1e-6, atol=1e-6)


def test_split_branch_trunk_is_a_per_channel_inner_product() -> None:
    """Channel ``c`` is ``sum_k b[c, k] t[c, k] + b0[c]``, from the nets' outputs."""
    model, params = _build(out_channels=2)
    params = jax.tree_util.tree_map(lambda x: x, params)
    params["params"]["output_bias"] = jnp.array([0.5, -1.0])
    u = jax.random.normal(jax.random.PRNGKey(1), (2, 6))
    y = jax.random.uniform(jax.random.PRNGKey(2), (4, 2))
    p = params["params"]

    def dense(name, x):
        return x @ p[name]["kernel"] + p[name]["bias"]

    b = dense("branch_out", jnp.tanh(dense("branch_0", u))).reshape(2, 2, 8)
    t = jnp.tanh(dense("trunk_out", jnp.tanh(dense("trunk_0", y)))).reshape(4, 2, 8)
    expected = jnp.einsum("bcp,ncp->bnc", b, t) + p["output_bias"]
    np.testing.assert_allclose(
        model.apply(params, u, y), expected, rtol=1e-5, atol=1e-6
    )


def test_gradients_are_finite_and_reach_every_parameter() -> None:
    model, params = _build()
    u = jax.random.normal(jax.random.PRNGKey(1), (4, 6))
    y = jax.random.uniform(jax.random.PRNGKey(2), (9, 2))
    target = jax.random.normal(jax.random.PRNGKey(3), (4, 9, 3))
    grads = jax.grad(lambda q: jnp.mean((model.apply(q, u, y) - target) ** 2))(params)
    for path, g in jax.tree_util.tree_leaves_with_path(grads):
        assert bool(jnp.all(jnp.isfinite(g))), path
        assert float(jnp.abs(g).max()) > 0, f"no gradient reaches {path}"


def test_tiny_overfit() -> None:
    """Eight random linear functionals of ``u``, fitted at 16 points."""
    model, params = _build(n_sensors=4, out_channels=1)
    u = jax.random.normal(jax.random.PRNGKey(1), (8, 4))
    y = jnp.linspace(-1.0, 1.0, 16)[:, None] * jnp.ones((1, 2))
    target = (u @ jnp.array([1.0, -0.5, 0.25, 2.0]))[:, None, None] * jnp.sin(
        3 * y[None, :, :1]
    )
    tx = optax.adam(1e-2)
    state = tx.init(params)

    @jax.jit
    def step(params, state):
        loss, g = jax.value_and_grad(
            lambda q: jnp.mean((model.apply(q, u, y) - target) ** 2)
        )(params)
        updates, state = tx.update(g, state, params)
        return optax.apply_updates(params, updates), state, loss

    params, state, first = step(params, state)
    for _ in range(400):
        params, state, last = step(params, state)
    # Measured: 1.51 -> 5.0e-5 (CPU, seed 0).
    assert float(last) < 1e-3, f"loss {float(first):.3g} -> {float(last):.3g}"
    assert float(last) < float(first) / 100


def test_unknown_constructor_key_is_refused() -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument 'latent_dims'"):
        DeepONet(n_sensors=4, latent_dims=8)


def test_get_model_jax_builds_it_and_refuses_an_unknown_key() -> None:
    spec = dict(model_arch="deeponet", n_sensors=4, out_channels=3, **TINY)
    model = get_model_jax(Bunch(dict(model=spec)))
    assert isinstance(model, DeepONet) and model.out_channels == 3
    with pytest.raises(ValueError, match="trunk_layer"):
        get_model_jax(Bunch(dict(model=dict(spec, trunk_layer=(8,)))))


def test_wrong_input_shapes_are_refused() -> None:
    model, params = _build()
    with pytest.raises(ValueError, match="u must have shape"):
        model.apply(params, jnp.ones((2, 5)), jnp.zeros((3, 2)))
    with pytest.raises(ValueError, match="y must have shape"):
        model.apply(params, jnp.ones((2, 6)), jnp.zeros((3, 3)))


def test_unknown_activation_is_refused() -> None:
    model = DeepONet(n_sensors=2, activation="swish")
    with pytest.raises(ValueError, match="unknown activation 'swish'"):
        model.init(jax.random.PRNGKey(0), jnp.ones((1, 2)), jnp.zeros((3, 2)))


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    model, params = _build(activation="gelu")
    model.save_checkpoint(tmp_path, "deeponet", params)
    loaded, loaded_params = DeepONet.from_checkpoint(tmp_path, "deeponet", params)
    # The checkpoint metadata stores tuples as lists; the layer widths are the same.
    assert list(loaded.branch_layers) == list(model.branch_layers)
    assert loaded.activation == "gelu"
    u = jax.random.normal(jax.random.PRNGKey(1), (2, 6))
    y = jax.random.uniform(jax.random.PRNGKey(2), (5, 2))
    np.testing.assert_array_equal(
        np.asarray(model.apply(params, u, y)),
        np.asarray(loaded.apply(loaded_params, u, y)),
    )
    # The loaded model also compiles (jit reorders float ops, hence the tolerance).
    np.testing.assert_allclose(
        np.asarray(jax.jit(loaded.apply)(loaded_params, u, y)),
        np.asarray(model.apply(params, u, y)),
        rtol=1e-5,
        atol=1e-7,
    )

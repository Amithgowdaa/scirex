# SPDX-FileCopyrightText: 2026 ZenteiQ AiTech Innovations Pvt. Ltd.
# SPDX-License-Identifier: LGPL-3.0-only

"""Unit tests for the experimental DeepONet (JAX/Flax).

The four tests the new-example guide requires of every model (output shape,
finite gradients, a tiny overfit, an unknown config key refused), plus the
two query layouts, every multi-output strategy against a hand-written inner
product, the coordinate embedding, custom branch and trunk nets, dropout,
the refused options and a checkpoint round trip.
"""

from pathlib import Path

import flax.linen as nn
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


def _mlp_by_hand(p: dict, x: jnp.ndarray, last_act: bool) -> jnp.ndarray:
    """The built-in tanh MLP (one hidden layer), from its parameters."""
    h = jnp.tanh(x @ p["Dense_0"]["kernel"] + p["Dense_0"]["bias"])
    h = h @ p["Dense_1"]["kernel"] + p["Dense_1"]["bias"]
    return jnp.tanh(h) if last_act else h


@pytest.mark.parametrize(
    "strategy", ["split_both", "split_branch", "split_trunk", "independent"]
)
def test_multi_output_is_a_per_channel_inner_product(strategy: str) -> None:
    """Channel ``c`` is ``sum_k b[c, k] t[c, k] + b0[c]``, for every strategy."""
    model, params = _build(out_channels=2, multi_output=strategy)
    params["params"]["output_bias"] = jnp.array([0.5, -1.0])
    u = jax.random.normal(jax.random.PRNGKey(1), (2, 6))
    y = jax.random.uniform(jax.random.PRNGKey(2), (4, 2))
    p = params["params"]

    if strategy == "independent":
        b = jnp.stack([_mlp_by_hand(p[f"branch_{c}"], u, False) for c in (0, 1)], 1)
        t = jnp.stack([_mlp_by_hand(p[f"trunk_{c}"], y, True) for c in (0, 1)], 1)
    else:
        b = _mlp_by_hand(p["branch"], u, False)
        t = _mlp_by_hand(p["trunk"], y, True)
        # a net shared by the channels gives the same features to both
        b = b.reshape(2, 2, 8) if b.shape[-1] == 16 else jnp.stack([b, b], 1)
        t = t.reshape(4, 2, 8) if t.shape[-1] == 16 else jnp.stack([t, t], 1)
    expected = jnp.einsum("bcp,ncp->bnc", b, t) + p["output_bias"]
    np.testing.assert_allclose(
        model.apply(params, u, y), expected, rtol=1e-5, atol=1e-6
    )


def test_split_strategies_are_one_model_for_one_channel() -> None:
    u = jax.random.normal(jax.random.PRNGKey(1), (3, 6))
    y = jax.random.uniform(jax.random.PRNGKey(2), (7, 2))
    outs = []
    for strategy in ("split_both", "split_branch", "split_trunk"):
        model, params = _build(out_channels=1, multi_output=strategy)
        outs.append(np.asarray(model.apply(params, u, y)))
    np.testing.assert_array_equal(outs[0], outs[1])
    np.testing.assert_array_equal(outs[0], outs[2])


@pytest.mark.parametrize("embedding", ["nerf", "transformer"])
def test_coord_embedding_feeds_sine_features_to_the_trunk(embedding: str) -> None:
    model, params = _build(coord_embedding=embedding, num_frequencies=3)
    # y (2) + sin/cos of 3 frequencies per coordinate (12) go into the trunk
    assert params["params"]["trunk"]["Dense_0"]["kernel"].shape == (14, 16)
    u = jax.random.normal(jax.random.PRNGKey(1), (2, 6))
    y = jax.random.uniform(jax.random.PRNGKey(2), (5, 2))
    out = model.apply(params, u, y)
    assert out.shape == (2, 5, 3)
    assert bool(jnp.all(jnp.isfinite(out)))


class _ConvBranch(nn.Module):
    width: int

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        h = nn.tanh(nn.Conv(4, (3, 3))(x))
        return nn.Dense(self.width)(h.reshape(x.shape[0], -1))


def test_custom_branch_and_trunk_nets_replace_the_mlps() -> None:
    model = DeepONet(
        n_sensors=0,  # not checked with a custom branch net
        out_channels=3,
        latent_dim=8,
        branch_net=_ConvBranch(width=24),
        trunk_net=nn.Dense(24),
    )
    images = jnp.ones((2, 6, 6, 1))  # the input function as a 6 x 6 image
    y = jnp.zeros((5, 2))
    params = model.init(jax.random.PRNGKey(0), images, y)
    assert set(params["params"]) == {"branch_net", "trunk_net", "output_bias"}
    assert model.apply(params, images, y).shape == (2, 5, 3)


def test_a_custom_net_of_the_wrong_width_is_refused() -> None:
    model = DeepONet(n_sensors=6, out_channels=3, latent_dim=8, trunk_net=nn.Dense(8))
    with pytest.raises(
        ValueError, match=r"trunk net must return \(\.\.\., n_points, 24\)"
    ):
        model.init(jax.random.PRNGKey(0), jnp.ones((1, 6)), jnp.zeros((5, 2)))


def test_dropout_acts_only_when_not_deterministic() -> None:
    model, params = _build(dropout_rate=0.5)
    u = jax.random.normal(jax.random.PRNGKey(1), (2, 6))
    y = jax.random.uniform(jax.random.PRNGKey(2), (5, 2))
    off = model.apply(params, u, y)
    np.testing.assert_array_equal(off, model.apply(params, u, y))
    on = model.apply(
        params, u, y, deterministic=False, rngs={"dropout": jax.random.PRNGKey(3)}
    )
    assert not np.allclose(off, on)


def test_residual_mlps_build_and_run() -> None:
    model = DeepONet(
        n_sensors=6,
        latent_dim=8,
        branch_layers=(16, 16),
        trunk_layers=(16, 16),
        residual=True,
    )
    u, y = jnp.ones((2, 6)), jnp.zeros((5, 2))
    params = model.init(jax.random.PRNGKey(0), u, y)
    assert model.apply(params, u, y).shape == (2, 5, 1)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (dict(multi_output="shared"), "unknown multi_output 'shared'"),
        (dict(coord_embedding="fourier"), "unknown coord_embedding 'fourier'"),
        (
            dict(multi_output="independent", trunk_net=nn.Dense(8)),
            "cannot be combined with a custom",
        ),
    ],
)
def test_unknown_options_are_refused(options: dict, message: str) -> None:
    model = DeepONet(n_sensors=2, **options)
    with pytest.raises(ValueError, match=message):
        model.init(jax.random.PRNGKey(0), jnp.ones((1, 2)), jnp.zeros((3, 2)))


@pytest.mark.parametrize(
    "strategy", ["split_both", "split_branch", "split_trunk", "independent"]
)
def test_gradients_are_finite_and_reach_every_parameter(strategy: str) -> None:
    model, params = _build(multi_output=strategy)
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
    with pytest.raises(ValueError, match="per-sample y has batch 3"):
        model.apply(params, jnp.ones((2, 6)), jnp.zeros((3, 4, 2)))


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

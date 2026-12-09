# SPDX-FileCopyrightText: 2026 ZenteiQ AiTech Innovations Pvt. Ltd.
# SPDX-License-Identifier: LGPL-3.0-only

"""Run the Kirsch DeepONet tutorial on the CPU.

The page checks are in ``test_tutorial_pages.py``. Here the four tests that
the new-example guide requires (output shape, finite gradients, a tiny
overfit, an unknown config key refused) run on the tutorial's own functions,
followed by checks of the exact solution (equilibrium, a traction-free hole,
the far field, the stress concentration factor of 3), the checkpoint round
trip and the whole ``--smoke`` run within the two-minute CI budget. Nothing
is downloaded.
"""

import importlib.util
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.public_api_helpers import REPO

SCRIPT = REPO / "scripts" / "tutorials" / "kirsch_deeponet.py"

# A model small enough that each test takes about a second.
TINY = dict(n_sensors=8, n_radial=6, n_angular=12, latent_dim=8, width=16, depth=2)


def load_script():
    """Import ``scripts/tutorials/kirsch_deeponet.py`` as a module."""
    spec = importlib.util.spec_from_file_location("kirsch_deeponet_tutorial", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The four required tests of the guide ---------------------------------------


def test_output_shape() -> None:
    tutorial = load_script()
    config = tutorial.make_config(**TINY)
    model, params, _ = tutorial.build_model(config, seed=0)
    u = jnp.ones((3, 2 * config["n_sensors"]), jnp.float32)
    y = jnp.zeros((10, 2), jnp.float32)
    out = model.apply(params, u, y)
    assert out.shape == (3, 10, 3)
    assert out.dtype == jnp.float32


def test_gradients_are_finite() -> None:
    tutorial = load_script()
    config = tutorial.make_config(n_train=4, n_test=2, **TINY)
    data = tutorial.load_data(config, seed=0)
    model, params, _ = tutorial.build_model(config, seed=0)
    loss_fn = tutorial.make_loss(model, data["y"])
    grads = jax.grad(loss_fn)(params, data["u_train"], data["s_train"])
    leaves = jax.tree_util.tree_leaves(grads)
    assert leaves
    for g in leaves:
        assert bool(jnp.all(jnp.isfinite(g)))
    assert any(float(jnp.abs(g).max()) > 0 for g in leaves), "all gradients are zero"


def test_tiny_overfit() -> None:
    """Eight samples, one batch: the training loss must fall well below its start."""
    tutorial = load_script()
    # The stresses vary like (a / r)^4 at the hole, so even 8 samples need more
    # steps than a smooth field; each step is cheap, the test takes about 2 s.
    config = tutorial.make_config(
        n_train=8,
        n_test=8,
        batch_size=8,
        epochs=1500,
        learning_rate=1e-2,
        **{**TINY, "latent_dim": 16, "width": 32},
    )
    data = tutorial.load_data(config, seed=0)
    data["u_test"], data["s_test"] = data["u_train"], data["s_train"]
    model, params, key = tutorial.build_model(config, seed=0)
    _, history = tutorial.train(model, params, key, data, config)
    first, last = history[0]["train_loss"], history[-1]["train_loss"]
    # Measured: 1.094 -> 0.0196 (CPU, seed 0).
    assert last < 0.1, f"loss {first:.3f} -> {last:.3f}: the model cannot fit 8 samples"
    assert last < first / 20


def test_unknown_config_key_is_rejected() -> None:
    tutorial = load_script()
    with pytest.raises(ValueError, match=r"unknown config key\(s\) \['epoch'\]"):
        tutorial.make_config(epoch=3)
    with pytest.raises(ValueError, match="unknown config key"):
        tutorial.main(["--smoke", "--set", "epoch=3"])
    # The factory refuses a model argument the model does not declare.
    spec = tutorial.argparse.Namespace(
        model=dict(model_arch="deeponet", n_sensors=4, latent_dims=8)
    )
    with pytest.raises(ValueError, match="latent_dims"):
        tutorial.get_model_jax(spec)


# The exact solution ---------------------------------------------------------


def _stress_at(tutorial, x, y, loads):
    return tutorial.plate_stresses(np.array([[x, y]], float), loads, 1.0)[:, 0]


def test_exact_solution_is_in_equilibrium() -> None:
    """``div sigma = 0`` by central differences at points inside the annulus."""
    tutorial = load_script()
    loads = np.array([[0.7, -0.3, 0.4], [-1.0, 0.5, -0.2]])
    h = 1e-4
    for x, y in ((1.3, 0.4), (-2.0, 1.5), (0.2, -3.0)):
        dx = (
            _stress_at(tutorial, x + h, y, loads)
            - _stress_at(tutorial, x - h, y, loads)
        ) / (2 * h)
        dy = (
            _stress_at(tutorial, x, y + h, loads)
            - _stress_at(tutorial, x, y - h, loads)
        ) / (2 * h)
        np.testing.assert_allclose(dx[:, 0] + dy[:, 2], 0.0, atol=1e-6)
        np.testing.assert_allclose(dx[:, 2] + dy[:, 1], 0.0, atol=1e-6)


def test_hole_is_traction_free_and_far_field_is_the_load() -> None:
    tutorial = load_script()
    loads = np.array([[0.7, -0.3, 0.4]])
    theta = np.linspace(0.0, 2 * np.pi, 17)
    n = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    s = tutorial.plate_stresses(n, loads, 1.0)[0]
    np.testing.assert_allclose(s[:, 0] * n[:, 0] + s[:, 2] * n[:, 1], 0.0, atol=1e-12)
    np.testing.assert_allclose(s[:, 2] * n[:, 0] + s[:, 1] * n[:, 1], 0.0, atol=1e-12)
    far = tutorial.plate_stresses(np.array([[1e4, 3e3]]), loads, 1.0)[0, 0]
    np.testing.assert_allclose(far, loads[0], atol=1e-6)


def test_stress_concentration_factor_is_three() -> None:
    tutorial = load_script()
    top = tutorial.plate_stresses(np.array([[0.0, 1.0]]), np.array([[1.0, 0, 0]]), 1.0)
    assert top[0, 0, 0] == pytest.approx(3.0)


def test_boundary_tractions_match_sigma_n() -> None:
    """Far from the hole, a unit ``S_xx`` gives the traction ``(n_x, 0)``."""
    tutorial = load_script()
    t = tutorial.boundary_tractions(np.array([[1.0, 0.0, 0.0]]), 4, 1.0, 1e4)[0]
    np.testing.assert_allclose(t[:4], [1.0, 0.0, -1.0, 0.0], atol=1e-6)  # t_x
    np.testing.assert_allclose(t[4:], 0.0, atol=1e-6)  # t_y


def test_polar_grid_spans_the_annulus() -> None:
    tutorial = load_script()
    r = np.hypot(*tutorial.polar_grid(5, 8, 1.0, 4.0).T)
    assert r.min() == pytest.approx(1.0) and r.max() == pytest.approx(4.0)
    assert r.shape == (40,)


# The example's own checks ---------------------------------------------------


def test_train_and_test_loads_differ() -> None:
    tutorial = load_script()
    data = tutorial.load_data(tutorial.make_config(n_train=4, n_test=4, **TINY), 0)
    assert not np.allclose(data["u_train"], data["u_test"])


def test_rel_l2_matches_definition() -> None:
    tutorial = load_script()
    true = jnp.array([[3.0, 4.0]])
    assert float(tutorial.rel_l2_per_sample(true, true)[0]) == 0.0
    assert float(
        tutorial.rel_l2_per_sample(jnp.zeros((1, 2)), true)[0]
    ) == pytest.approx(1.0)


def test_parse_overrides() -> None:
    tutorial = load_script()
    assert tutorial.parse_overrides(["epochs=5", "learning_rate=1e-3"]) == dict(
        epochs=5, learning_rate=1e-3
    )


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    tutorial = load_script()
    config = tutorial.make_config(n_train=4, n_test=2, **TINY)
    data = tutorial.load_data(config, seed=0)
    model, params, _ = tutorial.build_model(config, seed=3)
    tutorial.save_run(model, params, config, 3, tmp_path)
    loaded, loaded_params, loaded_config, seed = tutorial.load_run(tmp_path)
    assert loaded_config == config and seed == 3
    np.testing.assert_array_equal(
        np.asarray(model.apply(params, data["u_test"], data["y"])),
        np.asarray(loaded.apply(loaded_params, data["u_test"], data["y"])),
    )


def test_smoke_run_then_infer_fits_the_ci_budget(tmp_path: Path) -> None:
    """The documented ``--smoke`` run, then ``--infer`` on its checkpoint."""
    tutorial = load_script()
    t0 = perf_counter()
    metrics = tutorial.main(["--smoke", "--out-dir", str(tmp_path)])
    seconds = perf_counter() - t0
    assert seconds < 120, f"the smoke run took {seconds:.0f}s, over the CI budget"
    assert np.isfinite(metrics["test_rel_l2"]) and metrics["test_rel_l2"] < 1.0
    assert np.isfinite(metrics["scf"])
    for name in ("deeponet_params.bytes", "deeponet_metadata.msgpack", "config.json"):
        assert (tmp_path / name).is_file(), name
    for name in ("loss.png", "fields.png", "hole_stress.png", "metrics.json"):
        assert (tmp_path / name).is_file(), name
    assert json.loads((tmp_path / "config.json").read_text())["config"]["epochs"] == 10

    again = tutorial.main(["--infer", "--out-dir", str(tmp_path)])
    assert again["test_rel_l2"] == pytest.approx(metrics["test_rel_l2"], rel=1e-6)

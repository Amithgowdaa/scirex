# SPDX-FileCopyrightText: 2026 ZenteiQ AiTech Innovations Pvt. Ltd.
# SPDX-License-Identifier: LGPL-3.0-only

"""
Stresses around a hole (Kirsch) with DeepONet
=============================================

**Problem.** A large elastic plate with a circular hole of radius ``a`` is
loaded at infinity by an arbitrary plane stress ``(S_xx, S_yy, S_xy)``. The
stress field around the hole is known in closed form (Kirsch 1898). We take
the annulus ``a <= r <= R`` and ask a DeepONet to map the traction that this
field puts on the outer circle ``r = R`` to the stresses
``(sigma_xx, sigma_yy, sigma_xy)`` anywhere in the annulus. The data are
exact and generated in a second; nothing is downloaded.

**What you will learn.**

1. How to write the Kirsch solution for any far-field load by superposing
   rotated uniaxial solutions.
2. How to pose it as an operator: boundary traction in, stress field out.
3. How to build the experimental ``DeepONet`` through the public factory
   ``scirex.models.get_model_jax`` and train it with optax.
4. How to check the trained network against the textbook result: the
   stress concentration factor of 3 at the edge of the hole.

Usage, from the repository root::

    python scripts/tutorials/kirsch_deeponet.py --smoke
    python scripts/tutorials/kirsch_deeponet.py
    python scripts/tutorials/kirsch_deeponet.py --infer
"""

# %%
# Setup
# -----
# The model is built by ``scirex.models.get_model_jax`` from the registry name
# ``"deeponet"``; the class itself lives in ``scirex.experimental``, whose
# interface may still change. The loop is plain JAX and optax.

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import flax
import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import optax

import scirex
from scirex.models import get_model_jax
from scirex.utils import count_model_params

matplotlib.use("Agg")  # write figures to files, no display needed
# Keep float32, also if float64 was enabled earlier in the process.
jax.config.update("jax_enable_x64", False)

SEED = 0

# Every setting of the example, in one place. ``make_config`` accepts only
# these keys, so a typo such as ``--set epoch=10`` fails instead of being
# ignored.
DEFAULT_CONFIG = dict(
    # problem
    hole_radius=1.0,  # a
    outer_radius=4.0,  # R, where the traction is read
    n_sensors=32,  # traction sensors on r = R, two components each
    n_radial=24,  # query grid: radii, log-spaced from a to R
    n_angular=64,  # query grid: angles
    max_load=1.0,  # S_xx, S_yy, S_xy ~ U(-max_load, max_load)
    n_train=1000,
    n_test=200,
    # model
    latent_dim=64,
    width=128,
    depth=3,  # hidden layers in the branch and in the trunk
    # training recipe
    learning_rate=1e-3,
    batch_size=50,
    epochs=300,
)

# The --smoke run: fewer samples and epochs, the same model.
SMOKE = dict(n_train=200, n_test=50, epochs=10)


def make_config(**overrides) -> dict:
    """``DEFAULT_CONFIG`` with ``overrides`` applied. Unknown keys are an error."""
    unknown = sorted(set(overrides) - set(DEFAULT_CONFIG))
    if unknown:
        raise ValueError(
            f"unknown config key(s) {unknown}; allowed keys: {sorted(DEFAULT_CONFIG)}"
        )
    return {**DEFAULT_CONFIG, **overrides}


def print_environment(seed: int) -> None:
    """Print the versions, the devices and the seed, so a run can be repeated."""
    print(f"python {platform.python_version()} | numpy {np.__version__}")
    print(f"scirex {scirex.__version__}")
    print(
        f"jax {jax.__version__} | flax {flax.__version__} | optax {optax.__version__}"
    )
    print(f"devices: {jax.devices()}")
    print(f"SEED = {seed}")


# %%
# The Kirsch solution
# -------------------
# For a uniaxial tension ``S = 1`` along ``x``, in polar coordinates
# ``(r, theta)`` and with ``q = (a / r)^2``:
#
#     sigma_rr = (1 - q) / 2 + (1 - 4 q + 3 q^2) cos(2 theta) / 2
#     sigma_tt = (1 + q) / 2 - (1 + 3 q^2) cos(2 theta) / 2
#     sigma_rt = -(1 + 2 q - 3 q^2) sin(2 theta) / 2
#
# A tension along the direction ``alpha`` is the same field with ``theta``
# replaced by ``theta - alpha``. Any far-field stress is a sum of such
# tensions: ``S_xx`` along 0, ``S_yy`` along 90 degrees, and the shear
# ``S_xy`` is a tension ``S_xy`` along 45 degrees plus a compression
# ``S_xy`` along 135 degrees. The polar components are then rotated to
# Cartesian ones.


def kirsch_polar(r, theta, hole_radius: float):
    """``(sigma_rr, sigma_tt, sigma_rt)`` for a unit tension along ``x``."""
    q = (hole_radius / r) ** 2
    c, s = np.cos(2 * theta), np.sin(2 * theta)
    s_rr = 0.5 * (1 - q) + 0.5 * (1 - 4 * q + 3 * q**2) * c
    s_tt = 0.5 * (1 + q) - 0.5 * (1 + 3 * q**2) * c
    s_rt = -0.5 * (1 + 2 * q - 3 * q**2) * s
    return s_rr, s_tt, s_rt


def plate_stresses(points, loads, hole_radius: float):
    """Cartesian stresses ``(n_samples, n_points, 3)`` for loads ``(n_samples, 3)``.

    ``points`` is ``(n_points, 2)``; the columns of the result and of
    ``loads`` are ``(xx, yy, xy)``.
    """
    x, y = points[:, 0], points[:, 1]
    r, theta = np.hypot(x, y), np.arctan2(y, x)
    s_xx, s_yy, s_xy = (loads[:, i : i + 1] for i in range(3))
    polar = np.zeros((3, loads.shape[0], points.shape[0]))
    for weight, alpha in (
        (s_xx, 0.0),
        (s_yy, np.pi / 2),
        (s_xy, np.pi / 4),
        (-s_xy, 3 * np.pi / 4),
    ):
        unit = np.stack(kirsch_polar(r, theta - alpha, hole_radius))  # (3, n_points)
        polar += weight[None] * unit[:, None, :]
    s_rr, s_tt, s_rt = polar
    c, s = np.cos(theta), np.sin(theta)
    sigma_xx = s_rr * c**2 + s_tt * s**2 - 2 * s_rt * s * c
    sigma_yy = s_rr * s**2 + s_tt * c**2 + 2 * s_rt * s * c
    sigma_xy = (s_rr - s_tt) * s * c + s_rt * (c**2 - s**2)
    return np.stack([sigma_xx, sigma_yy, sigma_xy], axis=-1)


# %%
# Pose it as an operator
# ----------------------
# The input function is the traction ``t = sigma n`` on the outer circle,
# read at ``n_sensors`` equally spaced angles; with its two components that
# is the branch input of length ``2 * n_sensors``. Because the traction
# problem of linear elasticity on the annulus has a unique stress solution,
# this traction (with the hole free of traction) fixes the stress field
# everywhere inside: the operator is well defined. The output is sampled on a
# polar grid whose radii are log-spaced, so that the steep gradients at the
# hole get more points.


def polar_grid(n_radial: int, n_angular: int, hole_radius: float, outer_radius: float):
    """Points ``(n_radial * n_angular, 2)``, log-spaced in ``r`` from ``a`` to ``R``."""
    r = hole_radius * (outer_radius / hole_radius) ** np.linspace(0.0, 1.0, n_radial)
    theta = np.linspace(0.0, 2 * np.pi, n_angular, endpoint=False)
    rr, tt = np.meshgrid(r, theta, indexing="ij")
    return np.stack([rr * np.cos(tt), rr * np.sin(tt)], axis=-1).reshape(-1, 2)


def boundary_tractions(loads, n_sensors: int, hole_radius: float, outer_radius: float):
    """Traction on ``r = R`` at the sensors, ``(n_samples, 2 n_sensors)``.

    The first ``n_sensors`` columns are ``t_x``, the last ``n_sensors`` ``t_y``.
    """
    theta = np.linspace(0.0, 2 * np.pi, n_sensors, endpoint=False)
    normal = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    sigma = plate_stresses(outer_radius * normal, loads, hole_radius)
    t_x = sigma[..., 0] * normal[:, 0] + sigma[..., 2] * normal[:, 1]
    t_y = sigma[..., 2] * normal[:, 0] + sigma[..., 1] * normal[:, 1]
    return np.concatenate([t_x, t_y], axis=1)


# %%
# Generate the data
# -----------------
# Every sample draws the three far-field stresses uniformly from
# ``[-max_load, max_load]``. Training and test loads come from different
# seeds. The query coordinates fed to the trunk are divided by ``R`` so that
# they are of order one.


def kirsch_dataset(n_samples: int, config: dict, seed: int) -> dict:
    """Loads, branch inputs ``u``, query points and exact stresses ``s``."""
    rng = np.random.default_rng(seed)
    loads = rng.uniform(-config["max_load"], config["max_load"], size=(n_samples, 3))
    a, big_r = config["hole_radius"], config["outer_radius"]
    points = polar_grid(config["n_radial"], config["n_angular"], a, big_r)
    return dict(
        loads=loads.astype(np.float32),
        u=boundary_tractions(loads, config["n_sensors"], a, big_r).astype(np.float32),
        points=points.astype(np.float32),
        s=plate_stresses(points, loads, a).astype(np.float32),
    )


def load_data(config: dict, seed: int) -> dict:
    """The train and test split of the example."""
    train = kirsch_dataset(config["n_train"], config, seed)
    test = kirsch_dataset(config["n_test"], config, seed + 1)
    print(
        f"samples: {config['n_train']} train / {config['n_test']} test | "
        f"{train['points'].shape[0]} query points | "
        f"{train['u'].shape[1]} branch inputs | "
        f"|sigma| max {np.abs(train['s']).max():.2f}"
    )
    return dict(
        points=train["points"],
        y=train["points"] / config["outer_radius"],
        u_train=train["u"],
        s_train=train["s"],
        u_test=test["u"],
        s_test=test["s"],
        loads_test=test["loads"],
    )


# %%
# Build the model
# ---------------
# ``get_model_jax`` reads ``config.model``: the registry name and the
# constructor arguments. A plain ``argparse.Namespace`` gives it that
# attribute. A misspelt argument is refused with a ``ValueError`` naming it.
# ``DeepONet`` takes point lists: ``u`` is ``(batch, n_sensors)``, ``y`` is
# ``(n_points, 2)`` shared by the batch, and the output is
# ``(batch, n_points, 3)``.


def build_model(config: dict, seed: int):
    """Build the DeepONet, initialise it and print the parameter count."""
    hidden = (config["width"],) * config["depth"]
    spec = argparse.Namespace(
        model=dict(
            model_arch="deeponet",
            n_sensors=2 * config["n_sensors"],
            coord_dim=2,
            out_channels=3,
            latent_dim=config["latent_dim"],
            branch_layers=hidden,
            trunk_layers=hidden,
        )
    )
    model = get_model_jax(spec)
    key, init_key = jax.random.split(jax.random.PRNGKey(seed))
    u = jnp.zeros((1, 2 * config["n_sensors"]), jnp.float32)
    y = jnp.zeros((4, 2), jnp.float32)
    params = model.init(init_key, u, y)
    print(f"DeepONet | parameters: {count_model_params(params):,}")
    return model, params, key


# %%
# Loss
# ----
# The loss of a batch is the mean over its samples of the relative L2 error
# over all points and all three stress components. It does not depend on the
# size of the load, so the targets need no normalisation. The metric is the
# same per-sample relative L2, averaged over the test samples.


def rel_l2_per_sample(pred, true):
    """``||pred - true|| / ||true||`` per sample, over all points and components."""
    b = pred.shape[0]
    diff = jnp.linalg.norm(pred.reshape(b, -1) - true.reshape(b, -1), axis=1)
    return diff / jnp.maximum(jnp.linalg.norm(true.reshape(b, -1), axis=1), 1e-12)


def make_loss(model, y):
    """Return ``loss_fn(params, u, s) -> mean relative L2`` at the points ``y``."""
    y = jnp.asarray(y)

    def loss_fn(params, u, s):
        return jnp.mean(rel_l2_per_sample(model.apply(params, u, y), s))

    return loss_fn


# %%
# Optimiser
# ---------
# Adam on a cosine decay of the learning rate to zero over the whole run.
# DeepONet's weights are all real, so optax's own Adam is enough.


def make_optimizer(config: dict, steps_per_epoch: int):
    """Adam on a cosine learning-rate decay."""
    schedule = optax.cosine_decay_schedule(
        init_value=config["learning_rate"],
        decay_steps=steps_per_epoch * config["epochs"],
    )
    return optax.adam(schedule)


# %%
# Train
# -----
# Batches in a new random order every epoch, one optimiser step per batch;
# the last incomplete batch is dropped. The test samples are scored at the
# end of every epoch to draw the error curve; no epoch is selected by it.


def train(model, params, key, data, config):
    """Train for ``config["epochs"]`` epochs. Return the parameters and the history."""
    u_train, s_train = jnp.asarray(data["u_train"]), jnp.asarray(data["s_train"])
    bs = config["batch_size"]
    n_train = u_train.shape[0]
    steps_per_epoch = max(n_train // bs, 1)
    tx = make_optimizer(config, steps_per_epoch)
    opt_state = tx.init(params)
    loss_fn = make_loss(model, data["y"])
    predict = jax.jit(model.apply)  # compiled once, reused every epoch

    @jax.jit
    def train_step(params, opt_state, u, s):
        loss, grads = jax.value_and_grad(loss_fn)(params, u, s)
        updates, opt_state = tx.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    history = []
    for epoch in range(config["epochs"]):
        t0 = perf_counter()
        key, sub = jax.random.split(key)
        perm = jax.random.permutation(sub, n_train)
        total = 0.0
        for b in range(steps_per_epoch):
            idx = perm[b * bs : (b + 1) * bs]
            params, opt_state, loss = train_step(
                params, opt_state, u_train[idx], s_train[idx]
            )
            total += float(loss)
        test = evaluate(predict, params, data)["test_rel_l2"]
        history.append(
            dict(epoch=epoch, train_loss=total / steps_per_epoch, test_rel_l2=test)
        )
        if epoch % max(config["epochs"] // 20, 1) == 0 or epoch == config["epochs"] - 1:
            print(
                f"epoch {epoch}: train_loss={total / steps_per_epoch:.4f} "
                f"test_rel_l2={test:.4f} epoch_time={perf_counter() - t0:.2f}s"
            )
    return params, history


# %%
# Evaluate
# --------
# The relative L2 error of every test sample: the mean is the example's
# number; the median, the 90th percentile and the worst sample show the
# spread. ``predict`` is ``jax.jit(model.apply)``, compiled once by the
# caller.


def evaluate(predict, params, data) -> dict:
    """Per-sample relative L2 on the test samples, and the predictions."""
    preds = np.asarray(
        predict(params, jnp.asarray(data["u_test"]), jnp.asarray(data["y"]))
    )
    errors = np.asarray(
        rel_l2_per_sample(jnp.asarray(preds), jnp.asarray(data["s_test"]))
    )
    return dict(
        test_rel_l2=float(errors.mean()),
        median=float(np.median(errors)),
        p90=float(np.percentile(errors, 90)),
        worst=float(errors.max()),
        errors=errors,
        predictions=preds,
    )


# %%
# The stress concentration factor
# -------------------------------
# The classic check: under a uniaxial tension ``S`` along ``x``, the hoop
# stress at the edge of the hole is ``sigma_tt(a, theta) = S (1 - 2 cos 2
# theta)``, which is ``3 S`` at the top and bottom of the hole and ``-S`` at
# its sides. The network has never seen this exact load; we give it the
# corresponding boundary traction and read its hoop stress on ``r = a``, at
# angles that are not on the training grid.


def hole_hoop_stress(predict, params, config: dict, n_angles: int = 361) -> dict:
    """Exact and predicted ``sigma_tt`` on ``r = a``, unit tension along ``x``."""
    a, big_r = config["hole_radius"], config["outer_radius"]
    load = np.array([[1.0, 0.0, 0.0]])
    theta = np.linspace(0.0, 2 * np.pi, n_angles)
    edge = a * np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    u = boundary_tractions(load, config["n_sensors"], a, big_r).astype(np.float32)
    pred = np.asarray(
        predict(params, jnp.asarray(u), jnp.asarray(edge / big_r, jnp.float32))
    )[0]
    c, s = np.cos(theta), np.sin(theta)
    hoop = pred[:, 0] * s**2 + pred[:, 1] * c**2 - 2 * pred[:, 2] * s * c
    exact = 1.0 - 2.0 * np.cos(2 * theta)
    return dict(theta=theta, exact=exact, predicted=hoop, scf=float(hoop.max()))


# %%
# Save and load a checkpoint
# --------------------------
# ``save_checkpoint`` writes the weights and the constructor arguments; the
# class method ``from_checkpoint`` of the same class rebuilds the model. The
# config is saved next to them as JSON, so inference regenerates exactly the
# same test split.


def save_run(model, params, config: dict, seed: int, folder: Path) -> None:
    """Write the checkpoint and the config of a run to ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    model.save_checkpoint(folder, "deeponet", params)
    (folder / "config.json").write_text(
        json.dumps(dict(config=config, seed=seed), indent=2)
    )


def load_run(folder: Path):
    """Return ``(model, params, config, seed)`` saved by ``save_run``."""
    saved = json.loads((folder / "config.json").read_text())
    config = make_config(**saved["config"])
    template_model, template, _ = build_model(config, saved["seed"])
    model, params = type(template_model).from_checkpoint(folder, "deeponet", template)
    params = jax.tree_util.tree_map(jnp.asarray, params)
    return model, params, config, saved["seed"]


# %%
# Plot
# ----
# One test sample on the query points: the exact stress, the prediction and
# the error for each component. Then the hoop stress around the hole, and the
# loss and test error per epoch.


def plot_fields(points, truth, pred, grid_shape, path: Path, title: str) -> None:
    """Save exact, predicted and error maps of the three stress components.

    The points are the polar grid ``(n_radial, n_angular)``; the first angle
    is repeated at the end so that the ring closes and the hole stays empty.
    """
    names = ("sigma_xx", "sigma_yy", "sigma_xy")

    def ring(values):
        values = values.reshape(grid_shape)
        return np.concatenate([values, values[:, :1]], axis=1)

    x, y = ring(points[:, 0]), ring(points[:, 1])
    fig, axes = plt.subplots(3, 3, figsize=(12, 11), constrained_layout=True)
    for i, name in enumerate(names):
        lim = np.abs(truth[:, i]).max()
        for j, (field, label) in enumerate(
            ((truth[:, i], "exact"), (pred[:, i], "DeepONet"))
        ):
            im = axes[i, j].pcolormesh(
                x, y, ring(field), shading="gouraud", cmap="RdBu_r", vmin=-lim, vmax=lim
            )
            axes[i, j].set_title(f"{name}: {label}")
        fig.colorbar(im, ax=axes[i, :2], shrink=0.8)
        err = axes[i, 2].pcolormesh(
            x, y, ring(pred[:, i] - truth[:, i]), shading="gouraud", cmap="viridis"
        )
        axes[i, 2].set_title(f"{name}: prediction - exact")
        fig.colorbar(err, ax=axes[i, 2], shrink=0.8)
    for ax in axes.flat:
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_hole_stress(hoop: dict, path: Path) -> None:
    """Save the exact and predicted hoop stress on the edge of the hole."""
    fig, ax = plt.subplots(figsize=(7, 4))
    deg = np.degrees(hoop["theta"])
    ax.plot(deg, hoop["exact"], linewidth=2, label="Kirsch: 1 - 2 cos(2 theta)")
    ax.plot(deg, hoop["predicted"], "--", label="DeepONet")
    ax.axhline(3.0, color="gray", linewidth=0.8, linestyle=":")
    ax.set_xlabel("theta (degrees)")
    ax.set_ylabel("sigma_tt / S on r = a")
    ax.set_title(
        f"Hoop stress at the hole, unit tension along x (SCF {hoop['scf']:.3f})"
    )
    ax.set_xticks(range(0, 361, 45))
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_loss(history: list[dict], path: Path) -> None:
    """Save the training loss and the test relative L2 per epoch."""
    epochs = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, [h["train_loss"] for h in history], label="train loss")
    ax.plot(epochs, [h["test_rel_l2"] for h in history], label="test")
    ax.set_xlabel("epoch")
    ax.set_ylabel("relative L2 (mean over samples)")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# %%
# Put it together
# ---------------
# Without ``--infer`` the script trains, saves the run to ``--out-dir``, loads
# it back and evaluates the loaded model, so the saved checkpoint is checked
# on every run. With ``--infer`` it only loads and evaluates. ``--set
# key=value`` overrides one config key; unknown keys are refused.


def parse_overrides(pairs: list[str]) -> dict:
    """Turn ``["epochs=5", "learning_rate=1e-3"]`` into a dict of numbers."""
    out = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        out[key] = float(value) if any(c in value for c in ".e") else int(value)
    return out


def main(argv: list[str] | None = None) -> dict:
    """Run the example end to end and return the final metrics."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--smoke", action="store_true", help="fewer samples and epochs")
    ap.add_argument("--infer", action="store_true", help="evaluate a saved run only")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument(
        "--out-dir", type=Path, default=Path("outputs/kirsch_deeponet_tutorial")
    )
    args = ap.parse_args(argv)

    t_start = perf_counter()
    print_environment(args.seed)
    out_dir = args.out_dir.expanduser()

    if args.infer:
        model, params, config, seed = load_run(out_dir)
        data = load_data(config, seed)
    else:
        overrides = {**(SMOKE if args.smoke else {}), **parse_overrides(args.set)}
        config = make_config(**overrides)
        data = load_data(config, args.seed)
        model, params, key = build_model(config, args.seed)
        params, history = train(model, params, key, data, config)
        save_run(model, params, config, args.seed, out_dir)
        plot_loss(history, out_dir / "loss.png")
        model, params, _, _ = load_run(out_dir)

    predict = jax.jit(model.apply)
    metrics = evaluate(predict, params, data)
    hoop = hole_hoop_stress(predict, params, config)
    print(
        f"test relative L2: mean {metrics['test_rel_l2']:.4f} | "
        f"median {metrics['median']:.4f} | p90 {metrics['p90']:.4f} | "
        f"worst {metrics['worst']:.4f}"
    )
    print(f"stress concentration factor: {hoop['scf']:.3f} (exact 3)")
    k = int(np.argsort(metrics["errors"])[len(metrics["errors"]) // 2])
    plot_fields(
        data["points"],
        data["s_test"][k],
        metrics["predictions"][k],
        (config["n_radial"], config["n_angular"]),
        out_dir / "fields.png",
        f"Kirsch plate, DeepONet: test sample with the median error "
        f"({metrics['errors'][k]:.2%}), load (S_xx, S_yy, S_xy) = "
        f"({', '.join(f'{v:.2f}' for v in data['loads_test'][k])})",
    )
    plot_hole_stress(hoop, out_dir / "hole_stress.png")
    result = {k: v for k, v in metrics.items() if k not in ("errors", "predictions")}
    result["scf"] = hoop["scf"]
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    print(f"outputs in {out_dir} | total time {perf_counter() - t_start:.1f}s")
    return result


if __name__ == "__main__":
    main()

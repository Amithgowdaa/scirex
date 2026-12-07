<!--
SPDX-FileCopyrightText: 2026 ZenteiQ AiTech Innovations Pvt. Ltd.
License notice: Documentation text and diagrams on this page are licensed
under CC BY 4.0. Source-code examples are licensed under LGPL-3.0-only
unless the example states otherwise.
-->

# Tutorial: Stresses Around a Hole (Kirsch) with DeepONet

In this tutorial you train a DeepONet [[1]](#ref1) on a classic problem of
solid mechanics: the stresses in a large elastic plate with a circular hole,
pulled at its far edges. Kirsch [[3]](#ref3) solved it in closed form in
1898, so the data are exact and generated in a second, and the trained
network can be checked against the textbook result: the hoop stress at the
edge of the hole is three times the applied tension. The whole tutorial is
one script, [`scripts/tutorials/kirsch_deeponet.py`](../../../scripts/tutorials/kirsch_deeponet.py). It uses the public
factory [`scirex.models.get_model_jax`](../../api/models.md#scirex.models.get_model_jax) to build the experimental
[`DeepONet`](../../api/experimental.md#scirex.experimental.deeponet.DeepONet), [`scirex.utils.count_model_params`](../../api/utils.md#scirex.utils.count_model_params), NumPy for the data and plain
JAX and optax for the training loop. The code on this page is copied from
that script.

DeepONet is experimental in ScireX: its interface may change in a minor
release (see the [API policy](../../dev_guide/api_policy.md)).

## Summary

| | |
|---|---|
| Problem | Plane linear elasticity in the annulus `a <= r <= R` around a traction-free hole, `R / a = 4`. Input: the traction on the outer circle, read at 32 sensors (64 numbers). Output: `sigma_xx, sigma_yy, sigma_xy` at any point of the annulus |
| Model | [`DeepONet`](../../api/experimental.md#scirex.experimental.deeponet.DeepONet): branch and trunk nets of 3 hidden layers of 128, `tanh`, 64 basis functions per stress component, 124,291 parameters |
| Data | Generated from the Kirsch solution: far-field loads `S_xx, S_yy, S_xy ~ U(-1, 1)`, 1000 train / 200 test (different seeds), on a polar grid of 24 log-spaced radii x 64 angles (1536 points) |
| Optimiser | Adam, learning rate 1e-3 with cosine decay to 0, 300 epochs, batch 50 |
| Metric | Relative L2 error per test sample over all points and the three components, averaged over the 200 test samples |
| Full-run values | 2.39% mean test relative L2; stress concentration factor 2.970 (exact 3). Measured on a CPU (AMD Ryzen 9 8940HX), about 25 s for the whole run |

## Setup

Install ScireX for development as in the
[contributing guide](../../dev_guide/contributing.md); nothing else is needed.
There is no data to download. The script prints its versions and the seed
when it starts; the values on this page come from Python 3.12.16, NumPy
1.26.4, JAX 0.6.2, Flax 0.10.7 and optax 0.2.9 on the CPU.

<!-- tutorial-snippet -->
```python
def print_environment(seed: int) -> None:
    """Print the versions, the devices and the seed, so a run can be repeated."""
    print(f"python {platform.python_version()} | numpy {np.__version__}")
    print(f"scirex {scirex.__version__}")
    print(
        f"jax {jax.__version__} | flax {flax.__version__} | optax {optax.__version__}"
    )
    print(f"devices: {jax.devices()}")
    print(f"SEED = {seed}")
```

## The problem

A plate much larger than its hole is loaded at infinity by a uniform plane
stress `(S_xx, S_yy, S_xy)`. The hole is free of traction. In polar
coordinates `(r, theta)` around the hole of radius `a`, a unit tension along
`x` gives, with `q = (a / r)^2`,

```text
sigma_rr = (1 - q) / 2 + (1 - 4 q + 3 q^2) cos(2 theta) / 2
sigma_tt = (1 + q) / 2 - (1 + 3 q^2) cos(2 theta) / 2
sigma_rt = -(1 + 2 q - 3 q^2) sin(2 theta) / 2
```

At the edge of the hole (`r = a`) the hoop stress is
`sigma_tt = 1 - 2 cos(2 theta)`: `3` at the top and bottom of the hole and
`-1` at its sides. This factor of 3, the *stress concentration factor*, is why
holes start cracks [[4]](#ref4).

**As an operator.** We keep the annulus `a <= r <= R` with `R = 4a`. The
traction `t = sigma n` that the Kirsch field puts on the outer circle is the
input function; the stress field inside is the output. Since the traction
problem of linear elasticity has a unique stress solution, this boundary
traction (with the free hole) fixes the field everywhere inside, so the map
is a well-defined operator. DeepONet reads the input at fixed sensors and
returns the output at any query point, which suits a domain with a hole: no
grid has to cover it.

The operator is linear in the load, and the three far-field stresses fix the
whole field. That makes this an easy problem for an operator network, which is
the point of a first example: the model, not the data, is what you are
checking.

## Step-by-step walkthrough

### 1. The config

Every setting is in one dictionary, and `make_config` refuses a key it does
not know, so that a typo fails instead of being ignored.

<!-- tutorial-snippet -->
```python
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
```

<!-- tutorial-snippet -->
```python
def make_config(**overrides) -> dict:
    """``DEFAULT_CONFIG`` with ``overrides`` applied. Unknown keys are an error."""
    unknown = sorted(set(overrides) - set(DEFAULT_CONFIG))
    if unknown:
        raise ValueError(
            f"unknown config key(s) {unknown}; allowed keys: {sorted(DEFAULT_CONFIG)}"
        )
    return {**DEFAULT_CONFIG, **overrides}
```

### 2. The Kirsch solution for any load

A tension along the direction `alpha` is the unit field with `theta` replaced
by `theta - alpha`. Any far-field stress is a sum of four such tensions:
`S_xx` along 0, `S_yy` along 90 degrees, and the shear `S_xy` as a tension
along 45 degrees plus a compression along 135 degrees. The polar components
are then rotated to Cartesian ones.

<!-- tutorial-snippet -->
```python
def kirsch_polar(r, theta, hole_radius: float):
    """``(sigma_rr, sigma_tt, sigma_rt)`` for a unit tension along ``x``."""
    q = (hole_radius / r) ** 2
    c, s = np.cos(2 * theta), np.sin(2 * theta)
    s_rr = 0.5 * (1 - q) + 0.5 * (1 - 4 * q + 3 * q**2) * c
    s_tt = 0.5 * (1 + q) - 0.5 * (1 + 3 * q**2) * c
    s_rt = -0.5 * (1 + 2 * q - 3 * q**2) * s
    return s_rr, s_tt, s_rt
```

<!-- tutorial-snippet -->
```python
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
```

The tests check this field: it is in equilibrium (`div sigma = 0` by central
differences), the hole is free of traction, the stress far away is the
applied load, and the hoop stress at the top of the hole under a unit
`S_xx` is exactly 3.

### 3. Branch input and query points

The input is the traction on `r = R` at `n_sensors` equally spaced angles,
`t_x` then `t_y`, so the branch reads `2 * n_sensors` numbers. The output is
asked on a polar grid whose radii are log-spaced, so that the steep
gradients at the hole get more points.

<!-- tutorial-snippet -->
```python
def polar_grid(n_radial: int, n_angular: int, hole_radius: float, outer_radius: float):
    """Points ``(n_radial * n_angular, 2)``, log-spaced in ``r`` from ``a`` to ``R``."""
    r = hole_radius * (outer_radius / hole_radius) ** np.linspace(0.0, 1.0, n_radial)
    theta = np.linspace(0.0, 2 * np.pi, n_angular, endpoint=False)
    rr, tt = np.meshgrid(r, theta, indexing="ij")
    return np.stack([rr * np.cos(tt), rr * np.sin(tt)], axis=-1).reshape(-1, 2)
```

<!-- tutorial-snippet -->
```python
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
```

### 4. The dataset

Each sample draws its three far-field stresses from `U(-1, 1)`. Training and
test loads come from different seeds. The trunk sees the coordinates divided
by `R`, so that they are of order one.

<!-- tutorial-snippet -->
```python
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
```

<!-- tutorial-snippet -->
```python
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
```

### 5. The model

`get_model_jax` reads `config.model`, a mapping with the registry name
`"deeponet"` and the constructor arguments, and refuses an argument the
model does not declare. A plain `argparse.Namespace` gives it the `model`
attribute it reads. The layout is point lists: `u` is `(batch, 64)`, `y` is
`(n_points, 2)` shared by the batch, and the output is `(batch, n_points,
3)`. Each stress component has its own block of 64 branch and 64 trunk
features (the "split" form of [[2]](#ref2)).

<!-- tutorial-snippet -->
```python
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
```

### 6. The loss

The loss is the mean over the batch of the per-sample relative L2 error over
all points and components. It does not depend on the size of the load, so
the stresses need no normalisation.

<!-- tutorial-snippet -->
```python
def rel_l2_per_sample(pred, true):
    """``||pred - true|| / ||true||`` per sample, over all points and components."""
    b = pred.shape[0]
    diff = jnp.linalg.norm(pred.reshape(b, -1) - true.reshape(b, -1), axis=1)
    return diff / jnp.maximum(jnp.linalg.norm(true.reshape(b, -1), axis=1), 1e-12)
```

<!-- tutorial-snippet -->
```python
def make_loss(model, y):
    """Return ``loss_fn(params, u, s) -> mean relative L2`` at the points ``y``."""
    y = jnp.asarray(y)

    def loss_fn(params, u, s):
        return jnp.mean(rel_l2_per_sample(model.apply(params, u, y), s))

    return loss_fn
```

### 7. The optimiser and the training loop

Adam with a cosine decay of the learning rate. The step is compiled once;
the test error is recorded every epoch for the curve, not to select an
epoch.

<!-- tutorial-snippet -->
```python
def make_optimizer(config: dict, steps_per_epoch: int):
    """Adam on a cosine learning-rate decay."""
    schedule = optax.cosine_decay_schedule(
        init_value=config["learning_rate"],
        decay_steps=steps_per_epoch * config["epochs"],
    )
    return optax.adam(schedule)
```

<!-- tutorial-snippet -->
```python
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
```

### 8. Evaluation and the stress concentration factor

`evaluate` scores the test samples. `hole_hoop_stress` then gives the
network the boundary traction of a pure unit tension along `x`, a load it has
not seen, and reads its hoop stress on the edge of the hole at 361 angles,
none of which is on the training grid.

<!-- tutorial-snippet -->
```python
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
```

<!-- tutorial-snippet -->
```python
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
```

### 9. Checkpoint

`save_checkpoint` writes the weights and the constructor arguments, and the
config goes next to them as JSON, so `--infer` regenerates exactly the same
test split. `load_run` rebuilds the model with `from_checkpoint` of the same
class.

<!-- tutorial-snippet -->
```python
def save_run(model, params, config: dict, seed: int, folder: Path) -> None:
    """Write the checkpoint and the config of a run to ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    model.save_checkpoint(folder, "deeponet", params)
    (folder / "config.json").write_text(
        json.dumps(dict(config=config, seed=seed), indent=2)
    )
```

<!-- tutorial-snippet -->
```python
def load_run(folder: Path):
    """Return ``(model, params, config, seed)`` saved by ``save_run``."""
    saved = json.loads((folder / "config.json").read_text())
    config = make_config(**saved["config"])
    template_model, template, _ = build_model(config, saved["seed"])
    model, params = type(template_model).from_checkpoint(folder, "deeponet", template)
    params = jax.tree_util.tree_map(jnp.asarray, params)
    return model, params, config, saved["seed"]
```

### 10. Plots and the command line

The field plot draws the polar grid directly, repeating the first angle so
that the ring closes and the hole stays empty.

<!-- tutorial-snippet -->
```python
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
```

<!-- tutorial-snippet -->
```python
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
```

<!-- tutorial-snippet -->
```python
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
```

<!-- tutorial-snippet -->
```python
def parse_overrides(pairs: list[str]) -> dict:
    """Turn ``["epochs=5", "learning_rate=1e-3"]`` into a dict of numbers."""
    out = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        out[key] = float(value) if any(c in value for c in ".e") else int(value)
    return out
```

`main` ties these together; it is in the complete script,
[`scripts/tutorials/kirsch_deeponet.py`](../../../scripts/tutorials/kirsch_deeponet.py).

## Run it

From the repository root:

```bash
python scripts/tutorials/kirsch_deeponet.py --smoke   # 200 / 50 samples, 10 epochs, about 2 s on a CPU
python scripts/tutorials/kirsch_deeponet.py           # the full run below, about 25 s on a CPU
python scripts/tutorials/kirsch_deeponet.py --infer   # evaluate the saved run again
```

Outputs go to `outputs/kirsch_deeponet_tutorial/` (change it with
`--out-dir`): the checkpoint, `config.json`, `metrics.json`, `loss.png`,
`fields.png` and `hole_stress.png`. Override any config key with `--set`,
for example `--set epochs=500 width=256`.

## Results

Full run, seed 0, on a CPU (AMD Ryzen 9 8940HX), about 25 s in total:

| Test relative L2 | Value |
|---|---|
| Mean (the metric) | 2.39% |
| Median | 2.50% |
| 90th percentile | 2.88% |
| Worst of 200 | 4.08% |

Stress concentration factor read from the network under a unit tension:
**2.970**, against 3 exactly (1.0% low). The `--smoke` run reaches only about
57% in its 10 epochs; it checks that the code runs, not that it learns.

![Hoop stress at the edge of the hole](../../assets/tutorials/Kirsch_DeepONet/hole_stress.png)

The network follows `1 - 2 cos(2 theta)` all around the hole and slightly
under-predicts the peaks at 90 and 270 degrees and the troughs at 0 and 180.

![Exact and predicted stresses for the test sample with the median error](../../assets/tutorials/Kirsch_DeepONet/fields.png)

The error is largest at the edge of the hole, where the stresses change
fastest, and is a few hundredths of the load elsewhere.

![Training loss and test error](../../assets/tutorials/Kirsch_DeepONet/loss.png)

The test error follows the training loss throughout: with exact data and a
linear operator there is little to overfit.

## Troubleshooting

- **`ValueError: unknown config key(s)`**: a misspelt `--set` key. The
  message lists the allowed keys.
- **`ValueError: config.model has key(s) [...] not accepted by 'deeponet'`**:
  a model argument that `DeepONet` does not declare.
- **`ValueError: u must have shape (batch, ...)`**: the branch input does not
  have `2 * n_sensors` numbers; build the model and the data from the same
  config.

## Next steps

- Feed the trunk extra features such as `a / r`, which carry the `1 / r^2`
  and `1 / r^4` decay of the solution; the error at the hole should fall.
- Vary the hole radius too, and give it to the branch as one more input.
- Replace the analytic data with finite-element solutions of a plate whose
  geometry has no closed-form solution, for example an elliptical hole or a
  finite plate.
- Read the [theory guide](../../theory_guide/operator_learning.md) for how
  DeepONet compares with the grid-based operators of ScireX.

## References

<a id="ref1"></a>[1] L. Lu, P. Jin, G. Pang, Z. Zhang, G. E. Karniadakis,
"Learning nonlinear operators via DeepONet based on the universal
approximation theorem of operators", *Nature Machine Intelligence* 3,
218-229 (2021).

<a id="ref2"></a>[2] L. Lu, X. Meng, S. Cai, Z. Mao, S. Goswami, Z. Zhang,
G. E. Karniadakis, "A comprehensive and fair comparison of two neural
operators (with practical extensions) based on FAIR data", *Computer Methods
in Applied Mechanics and Engineering* 393, 114778 (2022).

<a id="ref3"></a>[3] E. G. Kirsch, "Die Theorie der Elastizität und die
Bedürfnisse der Festigkeitslehre", *Zeitschrift des Vereines deutscher
Ingenieure* 42, 797-807 (1898).

<a id="ref4"></a>[4] S. P. Timoshenko, J. N. Goodier, *Theory of
Elasticity*, 3rd ed., McGraw-Hill (1970), Sec. 35.

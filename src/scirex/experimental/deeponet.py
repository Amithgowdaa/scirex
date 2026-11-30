# SPDX-FileCopyrightText: 2026 ZenteiQ AiTech Innovations Pvt. Ltd.
# SPDX-License-Identifier: LGPL-3.0-only

"""Deep Operator Network (DeepONet).

DeepONet (Lu et al. 2021) learns an operator ``G: u -> G(u)`` by writing
the output function at a point ``y`` as an inner product

.. math::

    G(u)(y) \\approx \\sum_{k=1}^{p} b_k(u) \\, t_k(y) + b_0,

where the *branch net* ``b`` reads the input function ``u`` at a fixed set
of sensors and the *trunk net* ``t`` reads the coordinates ``y`` of the
query point. Unlike the grid-based operators of ScireX (FNO, WNO), the
query points are free: the trained model can be evaluated at any ``y``.

Several output channels use the "split branch and trunk" form of Lu et al.
2022 (Sec. 3.1.2): both nets output ``out_channels * latent_dim`` features,
and channel ``c`` takes the inner product of its own block of ``latent_dim``.
"""

from collections.abc import Callable

import flax.linen as nn
import jax.numpy as jnp

from ..models.base import BaseModel

_ACTIVATIONS: dict[str, Callable[[jnp.ndarray], jnp.ndarray]] = {
    "tanh": jnp.tanh,
    "relu": nn.relu,
    "gelu": nn.gelu,
    "silu": nn.silu,
    "sin": jnp.sin,
}


def _activation(name: str) -> Callable[[jnp.ndarray], jnp.ndarray]:
    try:
        return _ACTIVATIONS[name]
    except KeyError:
        raise ValueError(
            f"unknown activation {name!r}; expected one of {sorted(_ACTIVATIONS)}"
        ) from None


class DeepONet(BaseModel, name="deeponet"):
    """Deep operator network: a branch net for the input, a trunk net for the query.

    Use it when the input function is known at a fixed set of sensors and the
    output is wanted at arbitrary points (an irregular domain, a hole, a
    boundary), where a grid-based operator does not apply directly.

    Parameters
    ----------
    n_sensors : int
        Length of the branch input: the input function sampled at its fixed
        sensors, flattened (``n_points * n_components``). Determined by the
        problem.
    coord_dim : int, optional
        Dimension of the query coordinates ``y``. Default: 2.
    out_channels : int, optional
        Number of output components (for example 3 for the plane stresses
        ``sigma_xx, sigma_yy, sigma_xy``). Default: 1.
    latent_dim : int, optional
        ``p``, the number of basis functions per output channel. Default: 64.
    branch_layers : tuple[int, ...], optional
        Widths of the hidden layers of the branch net. Default: ``(128, 128)``.
    trunk_layers : tuple[int, ...], optional
        Widths of the hidden layers of the trunk net. Default: ``(128, 128)``.
    activation : str, optional
        One of ``"tanh"``, ``"relu"``, ``"gelu"``, ``"silu"``, ``"sin"``.
        Default: ``"tanh"``, as in Lu et al. 2021.

    Other Parameters
    ----------------
    use_output_bias : bool, optional
        Add the trainable scalar ``b_0`` per output channel. Default: True.

    Notes
    -----
    Layout (point lists, channels last):

    - ``u``: ``(batch, n_sensors)``, the same sensors for every sample;
    - ``y``: ``(n_points, coord_dim)`` shared by the batch, or
      ``(batch, n_points, coord_dim)`` per sample;
    - output: ``(batch, n_points, out_channels)``, float32.

    The branch net ends with a linear layer; the trunk net applies the
    activation to its last layer too, as DeepXDE does. Inputs are not
    normalised inside the model: scale ``u`` and ``y`` to order one first.

    References
    ----------
    .. [1] Lu, L., Jin, P., Pang, G., Zhang, Z., Karniadakis, G. E. "Learning
       nonlinear operators via DeepONet based on the universal approximation
       theorem of operators", Nature Machine Intelligence 3, 218-229 (2021).
    .. [2] Lu, L., Meng, X., Cai, S., Mao, Z., Goswami, S., Zhang, Z.,
       Karniadakis, G. E. "A comprehensive and fair comparison of two neural
       operators (with practical extensions) based on FAIR data", Computer
       Methods in Applied Mechanics and Engineering 393, 114778 (2022).
    """

    n_sensors: int
    coord_dim: int = 2
    out_channels: int = 1
    latent_dim: int = 64
    branch_layers: tuple[int, ...] = (128, 128)
    trunk_layers: tuple[int, ...] = (128, 128)
    activation: str = "tanh"
    use_output_bias: bool = True

    @nn.compact
    def __call__(self, u: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
        """Map ``u (batch, n_sensors)`` and ``y`` to ``(batch, n_points, out_ch)``."""
        if u.ndim != 2 or u.shape[-1] != self.n_sensors:
            raise ValueError(
                f"u must have shape (batch, {self.n_sensors}), got {u.shape}"
            )
        if y.ndim not in (2, 3) or y.shape[-1] != self.coord_dim:
            raise ValueError(
                f"y must have shape (n_points, {self.coord_dim}) or "
                f"(batch, n_points, {self.coord_dim}), got {y.shape}"
            )
        act = _activation(self.activation)
        width = self.out_channels * self.latent_dim

        b = u
        for i, w in enumerate(self.branch_layers):
            b = act(nn.Dense(w, name=f"branch_{i}")(b))
        b = nn.Dense(width, name="branch_out")(b)
        b = b.reshape(b.shape[0], self.out_channels, self.latent_dim)

        t = y
        for i, w in enumerate(self.trunk_layers):
            t = act(nn.Dense(w, name=f"trunk_{i}")(t))
        t = act(nn.Dense(width, name="trunk_out")(t))
        t = t.reshape(*t.shape[:-1], self.out_channels, self.latent_dim)

        if y.ndim == 2:
            out = jnp.einsum("bcp,ncp->bnc", b, t)
        else:
            out = jnp.einsum("bcp,bncp->bnc", b, t)
        if self.use_output_bias:
            bias = self.param(
                "output_bias", nn.initializers.zeros, (self.out_channels,), jnp.float32
            )
            out = out + bias
        return out

# SPDX-FileCopyrightText: 2026 ZenteiQ AiTech Innovations Pvt. Ltd.
# SPDX-License-Identifier: LGPL-3.0-only

r"""Deep Operator Network (DeepONet).

DeepONet (Lu et al. 2021) learns an operator ``G: u -> G(u)`` by writing
the output function at a point ``y`` as an inner product

.. math::

    G(u)(y) \approx \sum_{k=1}^{p} b_k(u) \, t_k(y) + b_0,

where the *branch net* ``b`` reads the input function ``u`` at a fixed set
of sensors and the *trunk net* ``t`` reads the coordinates ``y`` of the
query point. Unlike the grid-based operators of ScireX (FNO, WNO), the
query points are free: the trained model can be evaluated at any ``y``.
"""

from collections.abc import Callable
from typing import Any

import flax.linen as nn
import jax.numpy as jnp

from scirex.layers.common.embeddings import SinusoidalEmbedding
from scirex.layers.common.mlp import MLP
from scirex.models.base import BaseModel

_ACTIVATIONS: dict[str, Callable[[jnp.ndarray], jnp.ndarray]] = {
    "tanh": jnp.tanh,
    "relu": nn.relu,
    "gelu": nn.gelu,
    "silu": nn.silu,
    "sin": jnp.sin,
}

MULTI_OUTPUT_STRATEGIES = ("split_both", "split_branch", "split_trunk", "independent")
COORD_EMBEDDINGS = ("nerf", "transformer")


def _activation(
    activation: str | Callable[[jnp.ndarray], jnp.ndarray],
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    if callable(activation):
        return activation
    try:
        return _ACTIVATIONS[activation]
    except KeyError:
        raise ValueError(
            f"unknown activation {activation!r}; expected one of "
            f"{sorted(_ACTIVATIONS)} or a callable"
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
        problem. Checked against ``u`` only when the built-in branch MLP is
        used.
    coord_dim : int, optional
        Dimension of the query coordinates ``y``. Default: 2.
    out_channels : int, optional
        Number of output components (for example 3 for the plane stresses
        ``sigma_xx, sigma_yy, sigma_xy``). Default: 1.
    latent_dim : int, optional
        ``p``, the number of basis functions per output channel. Default: 64.
    branch_layers : tuple[int, ...], optional
        Widths of the hidden layers of the branch MLP. Default: ``(128, 128)``.
    trunk_layers : tuple[int, ...], optional
        Widths of the hidden layers of the trunk MLP. Default: ``(128, 128)``.
    activation : str or Callable, optional
        ``"tanh"``, ``"relu"``, ``"gelu"``, ``"silu"``, ``"sin"``, or any
        function of one array. Default: ``"tanh"``, as in Lu et al. 2021. Use
        a name if the model is saved with `save_checkpoint`: a function such
        as ``jnp.tanh`` cannot be stored in the checkpoint metadata.

    Other Parameters
    ----------------
    multi_output : str, optional
        How ``out_channels > 1`` share the two nets (Lu et al. 2022,
        Sec. 3.1). Default: ``"split_both"``.

        - ``"split_both"``: both nets output ``out_channels * latent_dim``
          features; channel ``c`` uses its own block of each.
        - ``"split_branch"``: the branch outputs ``out_channels * latent_dim``,
          the trunk ``latent_dim`` basis functions shared by every channel.
        - ``"split_trunk"``: the trunk outputs ``out_channels * latent_dim``,
          the branch ``latent_dim`` coefficients shared by every channel.
        - ``"independent"``: one branch and one trunk net per channel.

        With ``out_channels=1`` the first three are the same model.
    coord_embedding : str or None, optional
        Sinusoidal features of ``y`` appended to ``y`` before the trunk
        (`scirex.layers.common.embeddings.SinusoidalEmbedding`): ``"nerf"``
        (frequencies ``2^k pi``, for coordinates of order one) or
        ``"transformer"``. Helps the trunk represent fields that vary quickly
        in space. Default: None.
    num_frequencies : int, optional
        Number of frequencies of ``coord_embedding``. Default: 4.
    trunk_last_activation : bool, optional
        Apply the activation to the trunk's last layer too, as DeepXDE does,
        so the basis functions are bounded. Default: True.
    residual : bool, optional
        Skip connections between the hidden layers of the built-in MLPs.
        They apply between consecutive hidden layers of equal width.
        Default: False.
    dropout_rate : float, optional
        Dropout after every layer of the built-in MLPs. It acts only when
        `__call__` gets ``deterministic=False`` and a ``"dropout"`` RNG.
        Default: 0.0.
    use_output_bias : bool, optional
        Add the trainable scalar ``b_0`` per output channel. Default: True.
    branch_net : flax.linen.Module, optional
        Replaces the branch MLP, for example a CNN when ``u`` is an image.
        It receives ``u`` as given and must return ``(batch, width)``, where
        ``width`` is ``out_channels * latent_dim`` for ``"split_both"`` and
        ``"split_branch"`` and ``latent_dim`` for ``"split_trunk"``. Not
        with ``"independent"``. A model with a custom net cannot store its
        metadata with `save_checkpoint`; save the parameters with
        `flax.serialization` instead. Default: None.
    trunk_net : flax.linen.Module, optional
        Replaces the trunk MLP. It receives ``y`` (after ``coord_embedding``)
        with shape ``(..., n_points, features)`` and must return
        ``(..., n_points, width)``, with ``width`` as for the branch the other
        way round. Same restrictions as ``branch_net``. Default: None.

    Notes
    -----
    Layout (point lists, channels last):

    - ``u``: ``(batch, n_sensors)``, the same sensors for every sample;
    - ``y``: ``(n_points, coord_dim)`` shared by the batch, or
      ``(batch, n_points, coord_dim)`` per sample;
    - output: ``(batch, n_points, out_channels)``.

    The branch net ends with a linear layer. Inputs are not normalised
    inside the model: scale ``u`` and ``y`` to order one first.

    Examples
    --------
    >>> import jax, jax.numpy as jnp
    >>> from scirex.experimental.deeponet import DeepONet
    >>> model = DeepONet(n_sensors=50, coord_dim=2, out_channels=3, latent_dim=32)
    >>> u = jnp.ones((4, 50))     # (batch, sensors)
    >>> y = jnp.ones((200, 2))    # (query points, coordinates), shared by the batch
    >>> params = model.init(jax.random.PRNGKey(0), u, y)
    >>> model.apply(params, u, y).shape
    (4, 200, 3)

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
    activation: str | Callable[[jnp.ndarray], jnp.ndarray] = "tanh"
    multi_output: str = "split_both"
    coord_embedding: str | None = None
    num_frequencies: int = 4
    trunk_last_activation: bool = True
    residual: bool = False
    dropout_rate: float = 0.0
    use_output_bias: bool = True
    branch_net: Any = None
    trunk_net: Any = None

    def _check_options(self) -> None:
        if self.multi_output not in MULTI_OUTPUT_STRATEGIES:
            raise ValueError(
                f"unknown multi_output {self.multi_output!r}; expected one of "
                f"{list(MULTI_OUTPUT_STRATEGIES)}"
            )
        if self.coord_embedding is not None and (
            self.coord_embedding not in COORD_EMBEDDINGS
        ):
            raise ValueError(
                f"unknown coord_embedding {self.coord_embedding!r}; expected "
                f"None or one of {list(COORD_EMBEDDINGS)}"
            )
        if self.multi_output == "independent" and (
            self.branch_net is not None or self.trunk_net is not None
        ):
            raise ValueError(
                "multi_output='independent' builds one MLP pair per channel; "
                "it cannot be combined with a custom branch_net or trunk_net"
            )

    def _widths(self) -> tuple[int, int]:
        """Output widths of the branch and the trunk for `multi_output`."""
        c, p = self.out_channels, self.latent_dim
        return {
            "split_both": (c * p, c * p),
            "split_branch": (c * p, p),
            "split_trunk": (p, c * p),
            "independent": (p, p),
        }[self.multi_output]

    def _mlp(
        self, hidden: tuple[int, ...], width: int, last_act: bool, name: str
    ) -> MLP:
        return MLP(
            features=[*hidden, width],
            activation=_activation(self.activation),
            dropout_rate=self.dropout_rate,
            activation_last=last_act,
            residual=self.residual,
            name=name,
        )

    @nn.compact
    def __call__(
        self, u: jnp.ndarray, y: jnp.ndarray, deterministic: bool = True
    ) -> jnp.ndarray:
        """Evaluate the operator.

        Parameters
        ----------
        u : jnp.ndarray
            Input function at the sensors, ``(batch, n_sensors)`` (any shape
            the custom ``branch_net`` accepts, if one is given).
        y : jnp.ndarray
            Query coordinates, ``(n_points, coord_dim)`` shared by the batch
            or ``(batch, n_points, coord_dim)``.
        deterministic : bool, optional
            False enables dropout (needs a ``"dropout"`` RNG). Default: True.

        Returns
        -------
        jnp.ndarray
            ``(batch, n_points, out_channels)``.
        """
        self._check_options()
        if self.branch_net is None and (u.ndim != 2 or u.shape[-1] != self.n_sensors):
            raise ValueError(
                f"u must have shape (batch, {self.n_sensors}), got {u.shape}"
            )
        if y.ndim not in (2, 3) or y.shape[-1] != self.coord_dim:
            raise ValueError(
                f"y must have shape (n_points, {self.coord_dim}) or "
                f"(batch, n_points, {self.coord_dim}), got {y.shape}"
            )
        batch = u.shape[0]
        if y.ndim == 3 and y.shape[0] != batch:
            raise ValueError(
                f"per-sample y has batch {y.shape[0]}, but u has batch {batch}"
            )

        if self.coord_embedding is not None:
            emb = SinusoidalEmbedding(
                in_channels=self.coord_dim,
                num_frequencies=self.num_frequencies,
                embedding_type=self.coord_embedding,
                name="coord_embedding",
            )
            y = jnp.concatenate([y, emb(y)], axis=-1)

        c, p = self.out_channels, self.latent_dim
        w_branch, w_trunk = self._widths()

        if self.multi_output == "independent":
            branches, trunks = [], []
            for ch in range(c):
                b = self._mlp(self.branch_layers, p, False, f"branch_{ch}")
                t = self._mlp(
                    self.trunk_layers, p, self.trunk_last_activation, f"trunk_{ch}"
                )
                branches.append(b(u, deterministic=deterministic))
                trunks.append(t(y, deterministic=deterministic))
            b = jnp.stack(branches, axis=-2)  # (batch, c, p)
            t = jnp.stack(trunks, axis=-2)  # (..., n_points, c, p)
        else:
            if self.branch_net is None:
                branch = self._mlp(self.branch_layers, w_branch, False, "branch")
                b = branch(u, deterministic=deterministic)
            else:
                b = self.branch_net(u)
            if self.trunk_net is None:
                trunk = self._mlp(
                    self.trunk_layers, w_trunk, self.trunk_last_activation, "trunk"
                )
                t = trunk(y, deterministic=deterministic)
            else:
                t = self.trunk_net(y)
            if b.shape != (batch, w_branch):
                raise ValueError(
                    f"the branch net must return (batch, {w_branch}) for "
                    f"multi_output={self.multi_output!r}, got {b.shape}"
                )
            if t.shape[-1] != w_trunk:
                raise ValueError(
                    f"the trunk net must return (..., n_points, {w_trunk}) for "
                    f"multi_output={self.multi_output!r}, got {t.shape}"
                )
            # One layout for every strategy: (batch, c, p) and (..., n_points, c, p).
            # A net shared by the channels is repeated over c.
            if w_branch == c * p:
                b = b.reshape(batch, c, p)
            else:
                b = jnp.broadcast_to(b[:, None, :], (batch, c, p))
            if w_trunk == c * p:
                t = t.reshape(*t.shape[:-1], c, p)
            else:
                t = jnp.broadcast_to(t[..., None, :], (*t.shape[:-1], c, p))

        if y.ndim == 2:
            out = jnp.einsum("bcp,ncp->bnc", b, t)
        else:
            out = jnp.einsum("bcp,bncp->bnc", b, t)
        if self.use_output_bias:
            bias = self.param("output_bias", nn.initializers.zeros, (c,), jnp.float32)
            out = out + bias
        return out

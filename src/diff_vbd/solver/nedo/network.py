"""The NeDO network (Zhou et al., "Neural Deformable Optimizer", Sec. 3.1).

Per vertex it reads the gradient of the incremental potential, the last ``k_his``
gradients and the last ``k_his`` applied updates -- nothing else: no positions, masses,
materials or Hessians. It returns an update *direction* per vertex and one log-scale
adjustment per body:

    v_i   = MLP_f->v(f_i)                                     (Eq. 4)
    v_i  += MLP_N->v(mean_{j in N(i)} v_j)                     (Eq. 5)
    d_i   = MLP_v->d(LayerNorm(v_i))                           (Eq. 7)
    l     = MLP_v->l(mean_i v_i)                               (Eq. 8)

The paper fixes the latent width (96), that the encoder and both heads are two-layer
MLPs, and that the aggregation block is a LayerNorm with a 4x-expanded two-layer MLP. It
does not name the activation or say exactly where that LayerNorm sits; this file uses
GELU and normalises the neighbour mean before its MLP. Under that reading the network
has 105,028 parameters at ``k_his = 3`` against the paper's 113,574, so some detail
differs -- the count is pinned in the tests so a change to it is at least deliberate.
"""

import equinox as eqx
import jax
import jax.numpy as jnp

from diff_vbd.solver.nedo.graph import MeshGraph

DEFAULT_HISTORY_LENGTH = 3
DEFAULT_WIDTH = 96


def feature_size(history_length: int) -> int:
    """Current gradient, ``k`` earlier gradients, ``k`` earlier updates: three each."""
    return 3 + 6 * history_length


class _TwoLayer(eqx.Module):
    first: eqx.nn.Linear
    second: eqx.nn.Linear

    def __init__(self, in_size: int, hidden: int, out_size: int, key):
        first_key, second_key = jax.random.split(key)
        self.first = eqx.nn.Linear(in_size, hidden, key=first_key)
        self.second = eqx.nn.Linear(hidden, out_size, key=second_key)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """Apply to a batch ``(N, in_size)``."""
        hidden = jax.nn.gelu(x @ self.first.weight.T + self.first.bias)
        return hidden @ self.second.weight.T + self.second.bias


def _layer_norm(norm: eqx.nn.LayerNorm, x: jnp.ndarray) -> jnp.ndarray:
    return jax.vmap(norm)(x)


class NedoNetwork(eqx.Module):
    encoder: _TwoLayer
    aggregate_norm: eqx.nn.LayerNorm
    aggregate: _TwoLayer
    direction_norm: eqx.nn.LayerNorm
    direction: _TwoLayer
    scale: _TwoLayer
    history_length: int = eqx.field(static=True)
    width: int = eqx.field(static=True)

    def __init__(
        self,
        key,
        history_length: int = DEFAULT_HISTORY_LENGTH,
        width: int = DEFAULT_WIDTH,
    ):
        if history_length < 1:
            # The paper's ablation: with no history at all the solver diverges.
            raise ValueError("history_length must be at least 1")
        keys = jax.random.split(key, 4)
        self.history_length = history_length
        self.width = width
        self.encoder = _TwoLayer(feature_size(history_length), width, width, keys[0])
        self.aggregate_norm = eqx.nn.LayerNorm(width)
        self.aggregate = _TwoLayer(width, 4 * width, width, keys[1])
        self.direction_norm = eqx.nn.LayerNorm(width)
        self.direction = _TwoLayer(width, width, 3, keys[2])
        scale = _TwoLayer(width, width, 1, keys[3])
        # Start with l = 0, i.e. a scale that neither grows nor shrinks: an untrained
        # scale head multiplying the step by exp(noise) every iteration is the fastest
        # way to overflow before the first gradient step has been taken.
        self.scale = eqx.tree_at(
            lambda m: (m.second.weight, m.second.bias),
            scale,
            (jnp.zeros_like(scale.second.weight), jnp.zeros_like(scale.second.bias)),
        )

    def __call__(
        self, features: jnp.ndarray, graph: MeshGraph
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Return ``(direction (V, 3), log_scale (B,))`` for ``features (V, F)``."""
        latent = self.encoder(features)
        neighbours = graph.neighbour_mean(latent)
        latent = latent + self.aggregate(_layer_norm(self.aggregate_norm, neighbours))
        direction = self.direction(_layer_norm(self.direction_norm, latent))
        log_scale = self.scale(graph.component_mean(latent))[:, 0]
        return direction, log_scale


def parameter_count(network) -> int:
    return sum(
        int(leaf.size) for leaf in jax.tree_util.tree_leaves(eqx.filter(network, eqx.is_array))
    )

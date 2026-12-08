"""The mesh as a graph: what the network's one aggregation step runs over."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np


class MeshGraph(eqx.Module):
    """Vertex adjacency and connected bodies, as fixed-shape arrays.

    ``senders``/``receivers`` list every mesh edge in both directions, so a mean over
    neighbours is one gather and one segment sum. ``component`` labels each vertex with
    its connected body, because the paper keeps one step scale *per object* and runs the
    network on each with shared weights. The body count is a static field: it sizes the
    scale array, and a traced integer cannot size anything.
    """

    senders: jnp.ndarray  # (2E,) int32
    receivers: jnp.ndarray  # (2E,) int32
    inverse_degree: jnp.ndarray  # (V,)
    component: jnp.ndarray  # (V,) int32
    inverse_component_size: jnp.ndarray  # (B,)
    num_components: int = eqx.field(static=True)

    @property
    def num_vertices(self) -> int:
        return self.component.shape[0]

    def neighbour_mean(self, values: jnp.ndarray) -> jnp.ndarray:
        """Mean of ``values`` over each vertex's mesh neighbours; zero if it has none."""
        total = jax.ops.segment_sum(
            values[self.senders], self.receivers, num_segments=self.num_vertices
        )
        return total * self.inverse_degree[:, None].astype(values.dtype)

    def component_mean(self, values: jnp.ndarray) -> jnp.ndarray:
        """Mean of per-vertex ``values`` over each body: ``(V, ...) -> (B, ...)``."""
        total = jax.ops.segment_sum(
            values, self.component, num_segments=self.num_components
        )
        weights = self.inverse_component_size.astype(values.dtype)
        return total * weights.reshape((-1,) + (1,) * (values.ndim - 1))


def _connected_components(edges: np.ndarray, num_vertices: int) -> np.ndarray:
    """Label connected components by repeated minimum-label propagation over edges."""
    labels = np.arange(num_vertices, dtype=np.int64)
    if edges.size:
        while True:
            low = np.minimum(labels[edges[:, 0]], labels[edges[:, 1]])
            updated = labels.copy()
            np.minimum.at(updated, edges[:, 0], low)
            np.minimum.at(updated, edges[:, 1], low)
            updated = updated[updated]  # pointer jumping: shortens long chains quickly
            if np.array_equal(updated, labels):
                break
            labels = updated
    _, compact = np.unique(labels, return_inverse=True)
    return compact.astype(np.int32)


def build_mesh_graph(tets, num_vertices: int, dtype=jnp.float32) -> MeshGraph:
    """Build the graph of a tetrahedral mesh: its edges, degrees and connected bodies."""
    tets = np.asarray(tets, dtype=np.int64).reshape(-1, 4)
    corners = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
    edges = np.sort(tets[:, corners].reshape(-1, 2), axis=1)
    edges = np.unique(edges, axis=0) if edges.size else edges.reshape(0, 2)

    senders = np.concatenate([edges[:, 0], edges[:, 1]])
    receivers = np.concatenate([edges[:, 1], edges[:, 0]])
    degree = np.bincount(receivers, minlength=num_vertices).astype(np.float64)
    component = _connected_components(edges, num_vertices)
    size = np.bincount(component).astype(np.float64)

    return MeshGraph(
        senders=jnp.asarray(senders, dtype=jnp.int32),
        receivers=jnp.asarray(receivers, dtype=jnp.int32),
        inverse_degree=jnp.asarray(
            np.where(degree > 0, 1.0 / np.maximum(degree, 1.0), 0.0), dtype=dtype
        ),
        component=jnp.asarray(component, dtype=jnp.int32),
        inverse_component_size=jnp.asarray(1.0 / size, dtype=dtype),
        num_components=int(size.shape[0]),
    )

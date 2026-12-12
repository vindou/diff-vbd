"""Saving and loading a trained NeDO network.

One file: a JSON line of hyperparameters, then Equinox's serialised leaves. The
hyperparameters come first because the leaves cannot be read without a network of the
right shape to read them into -- and a checkpoint that silently loads into the wrong
architecture is the failure this format exists to rule out.
"""

import json
import pathlib

import equinox as eqx
import jax
import jax.numpy as jnp

from diff_vbd.solver.nedo.network import NedoNetwork

FORMAT = "diff-vbd-nedo-1"


def save_network(path, network: NedoNetwork, metadata: dict | None = None) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "format": FORMAT,
        "history_length": network.history_length,
        "width": network.width,
        "dtype": str(network.encoder.first.weight.dtype),
        "metadata": metadata or {},
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "wb") as handle:
        handle.write((json.dumps(header) + "\n").encode())
        eqx.tree_serialise_leaves(handle, network)
    # Written whole or not at all: a training run killed mid-save must not leave a
    # truncated file where the last good checkpoint used to be.
    temporary.replace(path)


def read_header(path) -> dict:
    with open(path, "rb") as handle:
        try:
            header = json.loads(handle.readline().decode())
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"{path} is not a NeDO checkpoint") from error
    if not isinstance(header, dict) or header.get("format") != FORMAT:
        raise ValueError(f"{path} is not a NeDO checkpoint (expected format {FORMAT!r})")
    return header


def load_network(
    path, *, history_length: int | None = None, width: int | None = None
) -> NedoNetwork:
    """Load a network. ``history_length``/``width``, if given, must match the file."""
    header = read_header(path)
    for name, expected in (("history_length", history_length), ("width", width)):
        if expected is not None and header[name] != expected:
            raise ValueError(
                f"{path} was trained with {name}={header[name]}, but {name}={expected} "
                f"was requested"
            )
    skeleton = NedoNetwork(
        jax.random.PRNGKey(0),
        history_length=header["history_length"],
        width=header["width"],
    )
    # The leaves are read back in the precision they were trained in, whatever precision
    # this process runs at -- the usual case is float32 weights loaded into a float64
    # simulation, and Equinox (rightly) refuses to deserialise across dtypes. The solver
    # promotes at the point of use. Files from before the header recorded a dtype are
    # tried both ways.
    recorded = header.get("dtype")
    candidates = [recorded] if recorded else ["float32", "float64"]
    error = None
    for name in candidates:
        typed = jax.tree_util.tree_map(
            lambda leaf: leaf.astype(name) if eqx.is_inexact_array(leaf) else leaf,
            skeleton,
        )
        if jnp.dtype(typed.encoder.first.weight.dtype) != jnp.dtype(name):
            error = ValueError(
                f"{path} holds {name} weights, which this process cannot represent "
                f"(enable jax_enable_x64 to load float64 checkpoints)"
            )
            continue
        try:
            with open(path, "rb") as handle:
                handle.readline()
                return eqx.tree_deserialise_leaves(handle, typed)
        except RuntimeError as failure:
            error = failure
    raise error

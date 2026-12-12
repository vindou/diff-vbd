"""NeDO from a YAML config: solver selection, checkpoints, and the errors around them."""

import pathlib
import tempfile
import unittest

import jax
import numpy as np

from diff_vbd.config.loader import _parse_solver_config, build_solver, load_config
from diff_vbd.solver.nedo import NedoNetwork, NedoSolver
from diff_vbd.solver.nedo.checkpoint import load_network, read_header, save_network

EXAMPLES = pathlib.Path(__file__).resolve().parents[1] / "examples"
BASE = {"dt": 0.01, "num_iterations": 5}


class SolverConfigTests(unittest.TestCase):
    def test_vbd_is_the_default(self):
        config = _parse_solver_config(dict(BASE))
        self.assertEqual(config.type, "vbd")
        self.assertIsNone(config.nedo)

    def test_unknown_type_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "solver.type"):
            _parse_solver_config({**BASE, "type": "newton"})

    def test_nedo_needs_a_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            _parse_solver_config({**BASE, "type": "nedo", "nedo": {}})

    def test_nedo_block_without_the_type_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "solver.nedo"):
            _parse_solver_config({**BASE, "nedo": {"checkpoint": "x.eqx"}})

    def test_checkpoint_path_resolves_against_the_config_directory(self):
        config = _parse_solver_config(
            {**BASE, "type": "nedo", "nedo": {"checkpoint": "weights/a.eqx"}},
            pathlib.Path("/some/dir"),
        )
        self.assertEqual(config.nedo.checkpoint, pathlib.Path("/some/dir/weights/a.eqx"))
        self.assertEqual(config.nedo.relaxation, 0.85)

    def test_relaxation_must_be_a_proper_fraction(self):
        with self.assertRaisesRegex(ValueError, "relaxation"):
            _parse_solver_config(
                {**BASE, "type": "nedo", "nedo": {"checkpoint": "a", "relaxation": 1.0}}
            )

    def test_existing_example_builds_no_solver_object(self):
        """A VBD config must not touch the NeDO stack at all."""
        self.assertIsNone(build_solver(load_config(EXAMPLES / "cantilever_beam.yaml")))


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = pathlib.Path(self.directory.name) / "net.eqx"
        self.network = NedoNetwork(jax.random.PRNGKey(3), history_length=2, width=32)

    def test_round_trip_is_exact(self):
        save_network(self.path, self.network, metadata={"step": 7})
        loaded = load_network(self.path)
        self.assertEqual(loaded.history_length, 2)
        self.assertEqual(loaded.width, 32)
        for before, after in zip(
            jax.tree_util.tree_leaves(self.network), jax.tree_util.tree_leaves(loaded)
        ):
            np.testing.assert_array_equal(np.asarray(before), np.asarray(after))
        self.assertEqual(read_header(self.path)["metadata"]["step"], 7)

    def test_a_checkpoint_records_no_absolute_path(self):
        import argparse
        import json

        from diff_vbd.solver.nedo.train import recorded_arguments

        arguments = argparse.Namespace(out="/home/someone/runs/adam_seed1", resume="/data/x/latest.eqx", steps=5)
        self.assertEqual(recorded_arguments(arguments), {"out": "adam_seed1", "resume": "latest.eqx", "steps": 5})
        self.assertEqual(recorded_arguments(argparse.Namespace(out="runs", resume=None))["resume"], None)
        self.assertEqual(arguments.out, "/home/someone/runs/adam_seed1")  # the run itself keeps its path
        # The shipped checkpoint: nothing in its header names a home directory.
        shipped = pathlib.Path(__file__).resolve().parents[1] / "assets" / "nedo" / "nedo.eqx"
        if shipped.exists():
            header = json.dumps(read_header(shipped))
            for marker in ("/home/", "/Users/"):
                self.assertNotIn(marker, header)

    def test_resuming_continues_from_the_recorded_step(self):
        from diff_vbd.solver.nedo.train import resume_step

        save_network(self.path, self.network, metadata={"step": 7})
        self.assertEqual(resume_step(read_header(self.path), 10), 7)
        with self.assertRaisesRegex(ValueError, "nothing left to train"):
            resume_step(read_header(self.path), 7)
        save_network(self.path, self.network)  # a checkpoint that records no step starts at 0
        self.assertEqual(resume_step(read_header(self.path), 10), 0)
        with self.assertRaisesRegex(ValueError, "not a step count"):
            resume_step({"metadata": {"step": "7"}}, 10)

    def test_float32_weights_load_into_a_float64_process(self):
        """The normal deployment: trained in float32, simulated in float64."""
        jax.config.update("jax_enable_x64", True)
        single = jax.tree_util.tree_map(
            lambda leaf: leaf.astype("float32"), self.network
        )
        save_network(self.path, single)
        loaded = load_network(self.path)
        self.assertEqual(str(loaded.encoder.first.weight.dtype), "float32")
        np.testing.assert_array_equal(
            np.asarray(loaded.encoder.first.weight),
            np.asarray(single.encoder.first.weight),
        )

    def test_mismatched_architecture_is_rejected(self):
        save_network(self.path, self.network)
        with self.assertRaisesRegex(ValueError, "history_length"):
            load_network(self.path, history_length=3)
        with self.assertRaisesRegex(ValueError, "width"):
            load_network(self.path, width=96)

    def test_a_file_that_is_not_a_checkpoint_is_rejected(self):
        self.path.write_bytes(b"\x93NUMPY not a checkpoint\n")
        with self.assertRaisesRegex(ValueError, "not a NeDO checkpoint"):
            load_network(self.path)

    def test_config_builds_a_solver_from_a_checkpoint(self):
        save_network(self.path, self.network)
        source = (EXAMPLES / "cantilever_beam.yaml").read_text()
        source = source.replace(
            "solver:\n", f"solver:\n  type: nedo\n  nedo:\n    checkpoint: {self.path}\n", 1
        )
        for name in ("mesh:\n  path: ", "    path: "):
            source = source.replace(name, name + str(EXAMPLES) + "/", 1)
        config_path = pathlib.Path(self.directory.name) / "config.yaml"
        config_path.write_text(source)
        solver = build_solver(load_config(config_path))
        self.assertIsInstance(solver, NedoSolver)
        self.assertEqual(solver.network.history_length, 2)

    def test_missing_checkpoint_file_is_reported(self):
        source = (EXAMPLES / "cantilever_beam.yaml").read_text()
        source = source.replace(
            "solver:\n", "solver:\n  type: nedo\n  nedo:\n    checkpoint: nowhere.eqx\n", 1
        )
        for name in ("mesh:\n  path: ", "    path: "):
            source = source.replace(name, name + str(EXAMPLES) + "/", 1)
        config_path = pathlib.Path(self.directory.name) / "config.yaml"
        config_path.write_text(source)
        with self.assertRaises(FileNotFoundError):
            build_solver(load_config(config_path))


if __name__ == "__main__":
    unittest.main()

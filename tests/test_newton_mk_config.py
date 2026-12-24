"""The experimental megakernel solver from a config: selection, options, and the default staying VBD.

Nothing here needs a GPU or the CUDA libraries: selection and validation are pure Python.
"""

import dataclasses
import os
import pathlib
import subprocess
import sys
import unittest

from diff_vbd.config.loader import (
    _parse_solver_config,
    build_solver,
    load_config,
    override_solver_type,
)
from diff_vbd.solver.newton_mk import GRADIENT_TRUST_STOP_RATIO, NewtonMkOptions

EXAMPLES = pathlib.Path(__file__).resolve().parents[1] / "examples"
BASE = {"dt": 0.01, "num_iterations": 5}


class SelectionTests(unittest.TestCase):
    def test_vbd_is_the_default_and_carries_no_newton_options(self):
        config = _parse_solver_config(dict(BASE))
        self.assertEqual(config.type, "vbd")
        self.assertIsNone(config.newton_mk)

    def test_a_vbd_config_builds_no_solver_object(self):
        self.assertIsNone(build_solver(load_config(EXAMPLES / "cantilever_beam.yaml")))

    def test_opt_in_by_name_gives_the_table_settings(self):
        options = _parse_solver_config({**BASE, "type": "newton_mk"}).newton_mk
        self.assertEqual(options, NewtonMkOptions())
        self.assertEqual(
            (options.query_radius_factor, options.near_separations, options.probe_separations,
             options.gap_fraction, options.initial_guess, options.coarse_rebuild_interval,
             options.single_precision_pcg, options.stop_ratio, options.on_not_converged),
            (1.5, 0.1, 0.1, 0.99, "previous", 4, True, 1.0e-6, "raise"),
        )
        self.assertEqual(GRADIENT_TRUST_STOP_RATIO, 1.0e-6)

    def test_named_options_override_the_defaults(self):
        options = _parse_solver_config(
            {**BASE, "type": "newton_mk",
             "newton_mk": {"coarse_rebuild_interval": 1, "on_not_converged": "accept", "gap_fraction": 0.9}}
        ).newton_mk
        self.assertEqual(options.coarse_rebuild_interval, 1)
        self.assertEqual(options.on_not_converged, "accept")
        self.assertEqual(options.gap_fraction, 0.9)

    def test_block_without_the_type_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "solver.newton_mk"):
            _parse_solver_config({**BASE, "newton_mk": {}})

    def test_bad_options_are_rejected(self):
        for block, pattern in (
            ({"rebuild": 2}, "unknown keys"),
            ({"gap_fraction": 1.0}, "gap_fraction"),
            ({"initial_guess": "oracle"}, "initial_guess"),
            ({"on_not_converged": "ignore"}, "on_not_converged"),
            ({"coarse_rebuild_interval": 0}, "coarse_rebuild_interval"),
            ({"coarse_cells": 1.5}, "integer"),
            ({"coarse_cells": -1}, "coarse_cells"),
            ({"single_precision_pcg": 1}, "true or false"),
            ({"adaptive_radius_passes": -1.0}, "adaptive_radius_passes"),
            ({"adaptive_radius_passes": 4.0, "query_radius_max_factor": 1.0}, "query_radius_max_factor"),
            ({"cap_margin_factor": 1.5}, "cap_margin_factor"),
            ({"cap_mode": "body"}, "cap_mode"),
            ({"adaptive_radius_scope": "body"}, "adaptive_radius_scope"),
            ({"advance_moves": 8, "cap_mode": "uniform"}, "advance_moves"),
            ({"adaptive_radius_scope": "vertex", "cap_mode": "uniform"}, "cannot be combined"),
        ):
            with self.assertRaisesRegex(ValueError, pattern, msg=str(block)):
                _parse_solver_config({**BASE, "type": "newton_mk", "newton_mk": block})

    def test_the_example_config_loads_without_an_iteration_count(self):
        # The solver iterates to its tolerance; solver.num_iterations is VBD's and NeDO's.
        config = load_config(EXAMPLES / "block_on_plane_newton_mk.yaml")
        self.assertEqual(config.solver.type, "newton_mk")
        self.assertEqual(config.solver.newton_mk.coarse_rebuild_interval, 4)

    def test_only_time_independent_boundary_conditions_are_evaluated_once(self):
        from diff_vbd.model import DirichletSpec
        from diff_vbd.solver.newton_mk.solver import _targets_are_fixed

        class Conditions:
            def __init__(self, *specs):
                self.dirichlet_specs = specs

        self.assertTrue(_targets_are_fixed(Conditions()))
        self.assertTrue(_targets_are_fixed(Conditions(DirichletSpec("clamp", "position"))))
        self.assertTrue(_targets_are_fixed(Conditions(DirichletSpec("held", "array"))))
        self.assertTrue(_targets_are_fixed(Conditions(DirichletSpec("still", "velocity"))))
        self.assertTrue(_targets_are_fixed(Conditions(DirichletSpec("offset", "position", ("0.1", "0", "0")))))
        self.assertFalse(_targets_are_fixed(Conditions(DirichletSpec("pull", "position", ("0.1*t", "0", "0")))))
        self.assertFalse(_targets_are_fixed(Conditions(DirichletSpec("push", "velocity", ("0.1", "0", "0")))))
        self.assertFalse(_targets_are_fixed(Conditions(DirichletSpec("field", "position", ("x", "0", "0")))))

    def test_rigid_regions_are_refused(self):
        import types

        import numpy as np

        from diff_vbd.solver.newton_mk import NewtonMkSolver

        problem = types.SimpleNamespace(
            material=types.SimpleNamespace(law=None),
            boundary_conditions=types.SimpleNamespace(rigid_region_specs=("a region",)))
        state = types.SimpleNamespace(position=np.zeros((1, 3), np.float64))
        with self.assertRaisesRegex(ValueError, "rigid regions"):
            NewtonMkSolver().init_carry(problem, state)

    def test_leaving_newton_mk_needs_an_iteration_count(self):
        config = load_config(EXAMPLES / "block_on_plane_newton_mk.yaml")
        with self.assertRaisesRegex(ValueError, "num_iterations"):
            override_solver_type(config, "vbd")

    def test_the_initial_pair_buffer_cannot_exceed_its_limit(self):
        with self.assertRaisesRegex(ValueError, "pair_capacity_max"):
            NewtonMkOptions(pair_capacity=4096, pair_capacity_max=1024)

    def test_cli_override_and_back(self):
        config = load_config(EXAMPLES / "cantilever_beam.yaml")
        chosen = override_solver_type(config, "newton_mk")
        self.assertEqual(chosen.solver.type, "newton_mk")
        self.assertEqual(chosen.solver.newton_mk, NewtonMkOptions())
        self.assertEqual(override_solver_type(chosen, "vbd").solver, config.solver)
        self.assertIs(override_solver_type(config, "vbd"), config)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            override_solver_type(config, "nedo")

    def test_selecting_it_imports_no_solver_code(self):
        # In a fresh interpreter, so that other tests' imports do not decide the result.
        code = (
            "import sys\n"
            "from diff_vbd.config.loader import _parse_solver_config\n"
            "_parse_solver_config({'dt': 0.01, 'type': 'newton_mk'})\n"
            "print('diff_vbd.solver.newton_mk.solver' in sys.modules)\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, env={**os.environ, "JAX_PLATFORMS": "cpu"},
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip().splitlines()[-1], "False")

    def test_limits_are_reported_before_any_library_loads(self):
        config = override_solver_type(load_config(EXAMPLES / "cantilever_beam.yaml"), "newton_mk")
        barrier = dataclasses.replace(
            config, contact=dataclasses.replace(config.contact, enabled=True, model="barrier")
        )
        with self.assertRaisesRegex(ValueError, "cubic"):
            build_solver(barrier)


class LawRecordTests(unittest.TestCase):
    """What the kernels are told about the constitutive law (no GPU needed)."""

    def test_every_configured_model_has_a_kernel(self):
        import numpy as np

        from diff_vbd.solver import constitutive
        from diff_vbd.solver.newton_mk import laws

        parameters = {
            "mooney_rivlin": {"c10": 0.3, "c01": 0.1}, "yeoh": {"c10": 1.0, "c20": -0.05, "c30": 0.01},
            "polynomial": {"coefficients": [[0.0, 0.2], [0.5, 0.04]]}, "arruda_boyce": {"chain_segments": 8.0},
            "gent": {"limit": 30.0}, "ogden": {"moduli": [1.3, -0.02], "exponents": [1.3, -2.0]},
        }
        for model in constitutive.MODEL_NAMES:
            law = constitutive.build_law(model, constitutive.parse_model_parameters(model, parameters.get(model, {})))
            kind = laws.law_kind(law)
            record = np.asarray(laws.law_record(law))
            self.assertEqual(kind == 0, law is None, model)
            self.assertEqual(record[0], kind, model)
            self.assertTrue(np.all(np.isfinite(record)), model)

    def test_the_record_carries_the_constants_of_the_jax_energy(self):
        import types

        import jax.numpy as jnp
        import numpy as np

        from diff_vbd.solver import constitutive
        from diff_vbd.solver.newton_mk import laws

        law = constitutive.mooney_rivlin(0.3, 0.1)
        record = np.asarray(laws.law_record(law))
        mu, lam = 3.0e4, 7.0e4
        dtype = record.dtype
        constants = constitutive.model_constants(
            types.SimpleNamespace(mu=jnp.asarray(mu, dtype), lam=jnp.asarray(lam, dtype), law=law), dtype)
        scale, lam_model = mu * record[1], lam + mu * record[2]
        np.testing.assert_allclose(scale, float(constants.scale), rtol=1e-5)
        np.testing.assert_allclose(lam_model, float(constants.lam), rtol=1e-5)
        np.testing.assert_allclose(1.0 + mu * record[3] / lam_model, float(constants.alpha), rtol=1e-5)
        np.testing.assert_allclose(record[4], float(constants.origin), rtol=1e-5, atol=1e-7)

    def test_an_unknown_law_is_refused_by_name(self):
        import types

        from diff_vbd.solver.newton_mk import laws

        with self.assertRaisesRegex(NotImplementedError, "no CUDA kernel"):
            laws.law_kind(types.SimpleNamespace(name="fung"))

    def test_a_config_with_another_law_builds_the_solver(self):
        config = override_solver_type(load_config(EXAMPLES / "block_on_plane_newton_mk.yaml"), "newton_mk")
        material = dataclasses.replace(config.material, model="gent", parameters={"limit": 30.0, "fraction": 0.9})
        import jax

        if not jax.config.jax_enable_x64:
            self.skipTest("the solver is built only in float64")
        self.assertIsNotNone(build_solver(dataclasses.replace(config, material=material)))


class LawShapeTests(unittest.TestCase):
    """The static shape the kernels branch on, and the check of a record against it."""

    def test_the_shape_and_record_length_of_each_law(self):
        from diff_vbd.solver import constitutive
        from diff_vbd.solver.newton_mk import laws

        cases = [
            (None, (laws.STABLE_NEO_HOOKEAN, 0, 0)),
            (constitutive.mooney_rivlin(0.3, 0.1), (laws.POLYNOMIAL, 2, 2)),
            (constitutive.yeoh(1.0, -0.05, 0.01), (laws.POLYNOMIAL, 4, 1)),
            (constitutive.gent(30.0), (laws.GENT, 0, 0)),
            (constitutive.ogden([1.3, 0.012, -0.02], [1.3, 5.0, -2.0]), (laws.OGDEN, 3, 0)),
            (constitutive.st_venant_kirchhoff(), (laws.ST_VENANT_KIRCHHOFF, 0, 0)),
        ]
        for law, dims in cases:
            with self.subTest(law=type(law).__name__, dims=dims):
                self.assertEqual(laws.law_dims(law), dims)
                self.assertEqual(laws.law_record(law).shape, (laws.record_length(law),))

    def test_a_record_of_another_law_is_refused(self):
        from diff_vbd.solver import constitutive
        from diff_vbd.solver.newton_mk import laws

        gent, ogden = constitutive.gent(30.0), constitutive.ogden([1.3, 0.012], [1.3, 5.0])
        self.assertEqual(laws.checked_record(gent, None).shape, (laws.HEAD + 2,))
        self.assertIs(laws.checked_record(gent, record := laws.law_record(gent)), record)
        for law, stale in ((gent, laws.law_record(ogden)), (ogden, laws.law_record(gent)),
                           (None, laws.law_record(gent)), (ogden, laws.law_record(None))):
            with self.assertRaisesRegex(ValueError, "another constitutive law"):
                laws.checked_record(law, stale)


class CoarseSpaceTests(unittest.TestCase):
    """The coarse node lists, built without the dense node-by-vertex array (NumPy only)."""

    def test_the_sparse_lists_are_the_dense_weights(self):
        import numpy as np

        from diff_vbd.solver.newton_mk import coarse

        rng = np.random.default_rng(3)
        # Two bodies: a box of random points with its corners, and a flat sheet (one degenerate axis)
        # holding vertices exactly on grid nodes, edges and faces.
        box = np.concatenate([rng.uniform(0.0, 1.0, (200, 3)) * [2.0, 1.0, 0.5],
                              np.array(np.meshgrid([0.0, 2.0], [0.0, 1.0], [0.0, 0.5])).reshape(3, -1).T])
        sheet = np.array(np.meshgrid(np.linspace(0.0, 1.0, 5), np.linspace(0.0, 1.0, 5), [3.0])).reshape(3, -1).T
        rest = np.concatenate([box, sheet])
        component = np.concatenate([np.zeros(len(box), int), np.ones(len(sheet), int)])
        for cells in (1, 2, 4):
            with self.subTest(cells=cells):
                dense = coarse.coarse_weights(rest, component, 2, cells)
                nodes, values, count = coarse.vertex_nodes(rest, component, 2, cells)
                self.assertEqual(count, dense.shape[0])
                self.assertEqual(nodes.shape[1], int((dense > 0.0).sum(axis=0).max()))
                rebuilt = np.zeros_like(dense)
                np.add.at(rebuilt, (nodes, np.arange(rest.shape[0])[:, None]), values)
                np.testing.assert_allclose(rebuilt, dense, rtol=0.0, atol=1.0e-15)
                np.testing.assert_allclose(values.sum(axis=1), 1.0, rtol=0.0, atol=1.0e-14)  # partition of unity
                self.assertTrue(np.all(np.diff(values, axis=1) <= 0.0))  # largest weight first
                self.assertTrue(np.all(np.diff(np.sort(nodes, axis=1), axis=1) > 0))  # distinct nodes
                self.assertTrue(np.all((nodes >= 0) & (nodes < count)))
                # The same lists as the dense route gives, up to the order of equal weights.
                old_nodes, old_values = coarse.top_nodes(dense)
                np.testing.assert_allclose(old_values, values, rtol=0.0, atol=1.0e-15)
                self.assertTrue(np.all((old_nodes == nodes) | (np.abs(values) < 1.0e-15)
                                       | np.isclose(values, np.roll(values, 1, axis=1))
                                       | np.isclose(values, np.roll(values, -1, axis=1))))

    def test_automatic_cells_follow_body_size_shape_and_count(self):
        import numpy as np

        from diff_vbd.solver.newton_mk import coarse

        def block(n, aspect=1.0, at=0.0):
            axis = np.linspace(0.0, 1.0, n + 1)
            grid = np.array(np.meshgrid(np.linspace(0.0, aspect, int(aspect * n) + 1), axis, axis)).reshape(3, -1).T
            return grid + [at, 0.0, 0.0]

        def cells(*bodies):
            rest = np.concatenate(bodies)
            component = np.concatenate([np.full(len(b), i) for i, b in enumerate(bodies)])
            return coarse.auto_cells(rest, component, len(bodies)).tolist()

        # The sweep's choices (research/loop-log.md, iteration 150): cubes of 1K to 64K vertices take
        # 3 to 6 cells, an 8:1 bar takes more cells along its length, and many small bodies one each.
        self.assertEqual(cells(block(10)), [3])
        self.assertEqual(cells(block(40)), [6])
        self.assertGreater(cells(block(8, aspect=8.0))[0], cells(block(16))[0])
        self.assertEqual(cells(*[block(4, at=2.0 * i) for i in range(10)]), [1] * 10)
        # 0 means automatic wherever cells are taken, and the lists match the dense weights.
        rest, component = block(10), np.zeros(11 ** 3, int)
        nodes, values, count = coarse.vertex_nodes(rest, component, 1, 0)
        self.assertEqual(count, coarse.coarse_weights(rest, component, 1, [3]).shape[0])
        with self.assertRaisesRegex(ValueError, "per-body"):
            coarse.vertex_nodes(rest, component, 1, [0])

    def test_one_vertex_and_one_cell(self):
        import numpy as np

        from diff_vbd.solver.newton_mk import coarse

        nodes, values, count = coarse.vertex_nodes(np.zeros((1, 3)), np.zeros(1, int), 1, 1)
        self.assertEqual((nodes.tolist(), values.tolist(), count), ([[0]], [[1.0]], 1))


class HostLogicTests(unittest.TestCase):
    """What the solver and the gradient decide on the host from a step's numbers (no GPU)."""

    @staticmethod
    def _report(**changes):
        from diff_vbd.solver.newton_mk.solver import StepReport

        values = dict(converged=True, passes=3, cg_iterations=9, residual=1.0e-9, threshold=1.0e-8,
                      start_residual=1.0e-2, guess_residual=1.0e-2, pairs_found=0, rebuilt=False)
        return StepReport(**{**values, **changes})

    def test_the_gradient_is_trusted_on_the_residual_not_on_the_solvers_verdict(self):
        from diff_vbd.solver.newton_mk.gradient import step_is_trusted

        self.assertTrue(step_is_trusted(self._report()))
        # At the ratio: trusted. A stall the solver accepts on the rounding floor, above it: not.
        self.assertTrue(step_is_trusted(self._report(residual=GRADIENT_TRUST_STOP_RATIO * 1.0e-2)))
        self.assertFalse(step_is_trusted(self._report(residual=1.0e-7, stalled=True)))
        # Accepted by stop_absolute or the round-off floor of the stop test, above the ratio: not.
        self.assertFalse(step_is_trusted(self._report(residual=1.0e-3, threshold=1.0e-2)))
        self.assertFalse(step_is_trusted(self._report(converged=False)))
        self.assertFalse(step_is_trusted(self._report(residual=float("nan"))))
        self.assertTrue(step_is_trusted(self._report(residual=0.0, start_residual=0.0, passes=0)))

    def test_a_stall_counts_as_converged_only_with_sound_directions(self):
        import numpy as np

        from diff_vbd.solver.newton_mk.solver import _at_rounding_floor

        rows = np.zeros((8, 10))
        self.assertTrue(_at_rounding_floor(rows, 6))
        self.assertFalse(_at_rounding_floor(rows, 0))  # the exit is off
        self.assertFalse(_at_rounding_floor(rows[:5], 6))  # fewer passes than the exit needs
        rows[-1, 9] = 1.0  # one of the last passes had a bad direction
        self.assertFalse(_at_rounding_floor(rows, 6))
        rows[-1, 9], rows[0, 9] = 0.0, 1.0  # an early one does not count
        self.assertTrue(_at_rounding_floor(rows, 6))

    def test_a_step_takes_the_not_converged_policy_per_call(self):
        from diff_vbd.solver.newton_mk.solver import NewtonMkSolver

        with self.assertRaisesRegex(ValueError, "on_not_converged"):
            NewtonMkSolver().step(None, None, None, on_not_converged="ignore")

    def test_yaml_flags_must_be_booleans(self):
        from diff_vbd.config.loader import _parse_contact_config

        self.assertFalse(_parse_contact_config({"enabled": False}).enabled)
        self.assertTrue(_parse_contact_config({"self_collision": 1}).self_collision)
        for key in ("enabled", "use_barrier", "self_collision", "self_collision_ccd"):
            with self.assertRaisesRegex(ValueError, f"contact.{key} must be true or false"):
                _parse_contact_config({key: "false"})  # bool("false") is True

    def test_the_cli_needs_a_config_and_does_not_offer_nedo(self):
        from unittest import mock

        from diff_vbd import cli

        for arguments in (["diff-vbd"], ["diff-vbd", "--config", "scene.yaml", "--solver", "nedo"]):
            with mock.patch.object(sys, "argv", arguments), mock.patch.object(sys, "stderr"):
                with self.assertRaises(SystemExit):
                    cli.parse_args()
        with mock.patch.object(sys, "argv", ["diff-vbd", "--config", "scene.yaml", "--solver", "newton_mk"]):
            self.assertEqual(cli.parse_args().solver, "newton_mk")


class LibraryTests(unittest.TestCase):
    """The loader's error, which needs neither a GPU nor a compiler."""

    def test_a_missing_build_names_the_build_command(self):
        import os
        import tempfile
        from unittest import mock

        from diff_vbd.solver.newton_mk import library

        with tempfile.TemporaryDirectory() as empty, mock.patch.dict(os.environ, {library.BUILD_VARIABLE: empty}):
            with self.assertRaisesRegex(library.NewtonMkLibraryError, "diff_vbd.solver.newton_mk.build"):
                library.check()

    def test_a_stale_or_foreign_build_is_refused(self):
        import json
        import os
        import pathlib
        import tempfile
        from unittest import mock

        from diff_vbd.solver.newton_mk import library

        with tempfile.TemporaryDirectory() as directory:
            manifest = dict(source_hash="0" * 16, arch=library.DEFAULT_ARCH, defines=[], jaxlib="0.0.0", cuda_major=1)
            (pathlib.Path(directory) / "manifest.json").write_text(json.dumps(manifest))
            with mock.patch.dict(os.environ, {library.BUILD_VARIABLE: directory}), \
                    mock.patch.object(library, "jaxlib_cuda", return_value=("9.9.9", 13)):
                with self.assertRaises(library.NewtonMkLibraryError) as raised:
                    library.check()
        message = str(raised.exception)
        for part in ("built from other sources", "built against jaxlib 0.0.0, running 9.9.9", "CUDA 1", "missing libstep.so"):
            self.assertIn(part, message)

    def test_a_build_for_a_newer_gpu_is_refused(self):
        import json
        import os
        import pathlib
        import tempfile
        from unittest import mock

        from diff_vbd.solver.newton_mk import library

        with tempfile.TemporaryDirectory() as directory:
            for name in library.LIBRARIES:
                (pathlib.Path(directory) / f"lib{name}.so").write_bytes(b"")
            manifest = dict(source_hash=library.source_hash("sm_89", ()), arch="sm_89", defines=[], jaxlib="9.9.9",
                            cuda_major=13, libraries={name: library.file_hash(pathlib.Path(directory) / f"lib{name}.so")
                                                      for name in library.LIBRARIES})
            (pathlib.Path(directory) / "manifest.json").write_text(json.dumps(manifest))
            with mock.patch.dict(os.environ, {library.BUILD_VARIABLE: directory}), \
                    mock.patch.object(library, "jaxlib_cuda", return_value=("9.9.9", 13)):
                with mock.patch.object(library, "device_arch", return_value="sm_75"):
                    with self.assertRaisesRegex(library.NewtonMkLibraryError, "built for sm_89, this machine's GPU is sm_75"):
                        library.check()
                for device in ("sm_89", "sm_90", None):  # same, newer, or unknown: accepted
                    with mock.patch.object(library, "device_arch", return_value=device):
                        self.assertEqual(library.check()["arch"], "sm_89")

    def _valid_build(self, directory):
        import json
        import pathlib

        from diff_vbd.solver.newton_mk import library

        directory = pathlib.Path(directory)
        for name in library.LIBRARIES:
            (directory / f"lib{name}.so").write_bytes(name.encode())
        manifest = dict(source_hash=library.source_hash("sm_89", ()), arch="sm_89", defines=[], jaxlib="9.9.9",
                        cuda_major=13, libraries={name: library.file_hash(directory / f"lib{name}.so")
                                                  for name in library.LIBRARIES})
        (directory / "manifest.json").write_text(json.dumps(manifest))
        return manifest

    def test_a_library_that_is_not_the_one_built_is_refused(self):
        import json
        import pathlib
        import tempfile
        from unittest import mock

        from diff_vbd.solver.newton_mk import library

        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(library, "jaxlib_cuda", return_value=("9.9.9", 13)), \
                mock.patch.object(library, "device_arch", return_value="sm_89"):
            path = pathlib.Path(directory)
            manifest = self._valid_build(path)
            self.assertEqual(library.check(path)["arch"], "sm_89")
            # A library replaced after the build (a failed rebuild, a copy from another build).
            (path / "libstep.so").write_bytes(b"other")
            with self.assertRaisesRegex(library.NewtonMkLibraryError, "libstep.so is not the file the manifest records"):
                library.check(path)
            # A manifest from before the hashes were recorded.
            self._valid_build(path)
            del manifest["libraries"]
            (path / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(library.NewtonMkLibraryError, "records no library hashes"):
                library.check(path)
            # A manifest that is JSON but not a manifest.
            (path / "manifest.json").write_text("[]")
            with self.assertRaisesRegex(library.NewtonMkLibraryError, "not a build manifest"):
                library.check(path)

    @unittest.skipUnless(hasattr(os, "getuid"), "POSIX permissions")
    def test_a_build_others_can_write_to_is_refused(self):
        import pathlib
        import tempfile
        from unittest import mock

        from diff_vbd.solver.newton_mk import library

        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(library, "jaxlib_cuda", return_value=("9.9.9", 13)), \
                mock.patch.object(library, "device_arch", return_value="sm_89"):
            path = pathlib.Path(directory)
            self._valid_build(path)
            (path / "libpair.so").chmod(0o666)
            with self.assertRaisesRegex(library.NewtonMkLibraryError, "libpair.so is writable by every user"):
                library.check(path)
            (path / "libpair.so").chmod(0o644)
            path.chmod(0o777)
            with self.assertRaisesRegex(library.NewtonMkLibraryError, "writable by every user"):
                library.check(path)
            path.chmod(0o700)
            self.assertEqual(library.check(path)["arch"], "sm_89")

    def test_a_failed_build_leaves_no_valid_manifest(self):
        import pathlib
        import subprocess
        import tempfile
        from unittest import mock

        from diff_vbd.solver.newton_mk import build, library

        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(library, "jaxlib_cuda", return_value=("9.9.9", 13)), \
                mock.patch.object(library, "device_arch", return_value="sm_89"), \
                mock.patch.object(build, "find_nvcc", return_value="/nowhere/nvcc"), \
                mock.patch.object(build, "nvcc_version", return_value=("13.0.0", 13)):
            path = pathlib.Path(directory)
            self._valid_build(path)
            with mock.patch.object(build.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "nvcc")):
                with self.assertRaises(subprocess.CalledProcessError):
                    build.build(out=directory, arch="sm_89")
            self.assertFalse((path / "manifest.json").exists())
            with self.assertRaisesRegex(library.NewtonMkLibraryError, "no CUDA libraries"):
                library.check(path)

    def test_the_build_asks_for_an_architecture_it_cannot_detect(self):
        from unittest import mock

        from diff_vbd.solver.newton_mk import build, library

        with mock.patch.object(library, "jaxlib_cuda", return_value=("9.9.9", 13)), \
                mock.patch.object(build, "find_nvcc", return_value="/nowhere/nvcc"), \
                mock.patch.object(build, "nvcc_version", return_value=("13.0.0", 13)), \
                mock.patch.object(library, "device_arch", return_value=None):
            with self.assertRaisesRegex(library.NewtonMkLibraryError, "--arch"):
                build.build()

    def test_the_build_names_the_compilers_it_rejected(self):
        import os
        import tempfile
        from unittest import mock

        from diff_vbd.solver.newton_mk import build, library

        with tempfile.NamedTemporaryFile() as fake, mock.patch.dict(os.environ, {"NVCC": fake.name}), \
                mock.patch.object(build.shutil, "which", return_value=None), \
                mock.patch.object(build.glob, "glob", return_value=[]), \
                mock.patch.object(build, "nvcc_version", return_value=("12.4.0", 12)):
            with self.assertRaisesRegex(library.NewtonMkLibraryError, r"no nvcc for CUDA 13 .*\(CUDA 12\)"):
                build.find_nvcc(None, 13)
            self.assertEqual(build.find_nvcc(None, 12), fake.name)

    def test_the_pair_buffer_limit_is_an_option(self):
        from diff_vbd.solver.newton_mk import NewtonMkOptions

        self.assertEqual(NewtonMkOptions.from_mapping({"pair_capacity": 1024, "pair_capacity_max": 4096}).pair_capacity_max, 4096)
        with self.assertRaisesRegex(ValueError, "pair_capacity_max"):
            NewtonMkOptions(pair_capacity_max=0)


if __name__ == "__main__":
    unittest.main()

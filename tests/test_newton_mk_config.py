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
            ({"single_precision_pcg": 1}, "true or false"),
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
            manifest = dict(source_hash=library.source_hash("sm_89", ()), arch="sm_89", defines=[], jaxlib="9.9.9",
                            cuda_major=13)
            (pathlib.Path(directory) / "manifest.json").write_text(json.dumps(manifest))
            for name in library.LIBRARIES:
                (pathlib.Path(directory) / f"lib{name}.so").write_bytes(b"")
            with mock.patch.dict(os.environ, {library.BUILD_VARIABLE: directory}), \
                    mock.patch.object(library, "jaxlib_cuda", return_value=("9.9.9", 13)):
                with mock.patch.object(library, "device_arch", return_value="sm_75"):
                    with self.assertRaisesRegex(library.NewtonMkLibraryError, "built for sm_89, this machine's GPU is sm_75"):
                        library.check()
                for device in ("sm_89", "sm_90", None):  # same, newer, or unknown: accepted
                    with mock.patch.object(library, "device_arch", return_value=device):
                        self.assertEqual(library.check()["arch"], "sm_89")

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

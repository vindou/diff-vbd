"""Tests for the streaming visualisation export.

The load-bearing test here is ``test_every_xdmf_reference_resolves_into_the_hdf5``. The
artifact's whole purpose is to be opened by a viewer that is not installed on the machine that
writes it, so "it ran without raising" proves very little -- an XDMF whose ``Dimensions`` do
not match its HDF5, or which names a dataset that is not there, writes perfectly happily and
fails only when someone opens it. Cross-checking the index against the container is the part
that would otherwise be discovered by a person, later, on a different computer.
"""

import unittest
import tempfile
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from unittest import mock

import jax.numpy as jnp
import numpy as np

from diff_vbd import assemble_problem, initial_state, simulate
from diff_vbd.export import (
    XdmfTrajectorySink,
    compute_cell_fields,
    compute_point_fields,
    export_colliders_vtp,
    open_run_directory,
)
from diff_vbd.export.fields import build_body_ids
from diff_vbd.setup import build_lumped_masses
from diff_vbd.solver.kinematics import tet_volume

_UNIT_TET = jnp.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    dtype=jnp.float32,
)


def _make_problem(*, colliders=None, num_iterations=2):
    positions = jnp.concatenate([_UNIT_TET, _UNIT_TET + jnp.array([4.0, 0.0, 0.0])])
    tets = jnp.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=jnp.int32)
    free_mask = jnp.array([0.0] + [1.0] * 7, dtype=jnp.float32)
    problem = assemble_problem(
        positions,
        tets,
        free_mask,
        dt=0.01,
        external_acceleration=(0.0, 0.0, -9.81),
        num_iterations=num_iterations,
        mu=10.0,
        lam=10.0,
        eps=1.0e-5,
        colliders=colliders,
    )
    return problem, initial_state(problem)


def _uniform_grids(path):
    return ElementTree.parse(path).getroot().findall(".//Grid[@GridType='Uniform']")


class LumpedMassTests(unittest.TestCase):
    def test_vectorised_masses_match_an_explicit_per_tet_accumulation(self):
        """The scatter must accumulate duplicate vertex indices, not overwrite them."""
        positions = jnp.concatenate([_UNIT_TET, _UNIT_TET + jnp.array([0.5, 0.5, 0.5])])
        tets = jnp.array([[0, 1, 2, 3], [1, 2, 3, 4], [4, 5, 6, 7]], dtype=jnp.int32)

        expected = np.zeros(8, dtype=np.float64)
        for tet in np.asarray(tets):
            expected[tet] += float(tet_volume(positions[jnp.asarray(tet)])) / 4.0

        masses = np.asarray(build_lumped_masses(positions, tets))
        np.testing.assert_allclose(masses, expected, rtol=1e-6)

    def test_total_mass_equals_total_rest_volume(self):
        positions = jnp.concatenate([_UNIT_TET, _UNIT_TET + jnp.array([4.0, 0.0, 0.0])])
        tets = jnp.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=jnp.int32)
        masses = build_lumped_masses(positions, tets)
        volumes = sum(
            float(tet_volume(positions[jnp.asarray(tet)])) for tet in np.asarray(tets)
        )
        self.assertAlmostEqual(float(jnp.sum(masses)), volumes, places=5)


class XdmfExportTests(unittest.TestCase):
    _NUMPY_OF = {
        ("Float", 4): np.float32,
        ("Float", 8): np.float64,
        ("Int", 4): np.int32,
        ("Int", 8): np.int64,
    }

    def _run(self, directory, *, steps=6, **kwargs):
        problem, state = _make_problem()
        sink = open_run_directory(directory, **kwargs)
        simulate(problem, state, num_steps=steps, show_progress=False, sink=sink)
        return problem

    def test_every_xdmf_reference_resolves_into_the_hdf5(self):
        """Each DataItem must name a real dataset whose shape and dtype match the XML.

        A mismatch here is invisible at write time and fatal at open time, which is the worst
        possible split given the writer and the viewer run on different machines.
        """
        h5py = self._require_h5py()
        with tempfile.TemporaryDirectory() as directory:
            self._run(directory)
            checked = 0
            for index_path in sorted(Path(directory).glob("*.xdmf")):
                for grid in _uniform_grids(index_path):
                    for item in grid.iter("DataItem"):
                        container, _, dataset_path = item.text.strip().partition(":/")
                        self.assertTrue(
                            (Path(directory) / container).exists(),
                            f"{index_path.name} references {container}, which is not "
                            f"beside it -- the reference is relative to the index",
                        )
                        with h5py.File(Path(directory) / container) as handle:
                            self.assertIn(dataset_path, handle)
                            dataset = handle[dataset_path]
                            declared = tuple(
                                int(n) for n in item.get("Dimensions").split()
                            )
                            self.assertEqual(declared, dataset.shape, dataset_path)
                            self.assertEqual(
                                np.dtype(
                                    self._NUMPY_OF[
                                        (item.get("DataType"), int(item.get("Precision")))
                                    ]
                                ),
                                dataset.dtype,
                                dataset_path,
                            )
                        checked += 1
            self.assertGreater(checked, 0)

    def test_attribute_centering_matches_field_length(self):
        """A per-cell field declared Center="Node" renders against the wrong elements and
        does not complain, so the centring is derived from length and pinned here."""
        with tempfile.TemporaryDirectory() as directory:
            self._run(directory, volume_cell_fields=("jacobian",))
            grid = _uniform_grids(Path(directory) / "volume.xdmf")[0]
            points = int(
                grid.find("Geometry/DataItem").get("Dimensions").split()[0]
            )
            cells = int(grid.find("Topology").get("NumberOfElements"))
            centering = {
                attribute.get("Name"): attribute.get("Center")
                for attribute in grid.findall("Attribute")
            }
            self.assertEqual(centering["jacobian"], "Cell")
            self.assertEqual(centering["mass"], "Node")
            self.assertNotEqual(points, cells)  # otherwise the test proves nothing

    def test_streams_honour_independent_strides(self):
        with tempfile.TemporaryDirectory() as directory:
            self._run(directory, steps=6, surface_stride=1, volume_stride=3)
            self.assertEqual(len(_uniform_grids(Path(directory) / "surface.xdmf")), 6)
            self.assertEqual(len(_uniform_grids(Path(directory) / "volume.xdmf")), 2)

    def test_surface_indices_join_the_two_streams(self):
        """Surface triangles are stored in surface-local numbering because XDMF requires it;
        without the global lookup alongside them the correspondence would be unrecoverable."""
        h5py = self._require_h5py()
        with tempfile.TemporaryDirectory() as directory:
            self._run(directory, steps=2)
            with h5py.File(Path(directory) / "traj.h5") as handle:
                indices = handle["surface/vertex_indices"][:]
                np.testing.assert_array_equal(
                    handle["surface/rest"][:], handle["volume/rest"][:][indices]
                )
                np.testing.assert_array_equal(
                    handle["surface/frames/000001/points"][:],
                    handle["volume/frames/000001/points"][:][indices],
                )

    def test_volume_stream_can_be_disabled(self):
        with tempfile.TemporaryDirectory() as directory:
            self._run(directory, volume=False)
            self.assertTrue((Path(directory) / "surface.xdmf").exists())
            self.assertFalse((Path(directory) / "volume.xdmf").exists())

    def test_positions_are_downcast_to_float32_from_a_float64_solve(self):
        h5py = self._require_h5py()
        with tempfile.TemporaryDirectory() as directory:
            self._run(directory, steps=2)
            with h5py.File(Path(directory) / "traj.h5") as handle:
                self.assertEqual(
                    handle["surface/frames/000000/points"].dtype, np.float32
                )

    def _require_h5py(self):
        try:
            import h5py
        except ImportError:  # pragma: no cover
            self.skipTest("h5py is not installed; pip install 'diff-vbd[viz]'")
        return h5py


class SinkContractTests(unittest.TestCase):
    def test_a_mid_run_failure_still_leaves_a_readable_index(self):
        """``_audit_step`` raising is designed behaviour, not an exceptional path: a run that
        stops because the time of impact collapsed is the run you most want to open. The
        ``finally`` around ``close()`` is what makes that possible."""
        problem, state = _make_problem()
        real_audit = __import__(
            "diff_vbd.solver.vbd", fromlist=["_audit_step"]
        )._audit_step
        calls = {"count": 0}

        def failing_audit(*args, **kwargs):
            calls["count"] += 1
            if calls["count"] == 4:
                raise ValueError("time of impact collapsed")
            return real_audit(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            sink = open_run_directory(directory)
            with mock.patch("diff_vbd.solver.vbd._audit_step", failing_audit):
                with self.assertRaises(ValueError):
                    simulate(
                        problem, state, num_steps=20, show_progress=False, sink=sink
                    )

            self.assertEqual(len(_uniform_grids(Path(directory) / "surface.xdmf")), 3)
            rows = (Path(directory) / "diagnostics.csv").read_text().splitlines()
            self.assertEqual(len(rows), 4)  # header plus the three completed steps

    def test_close_is_idempotent_and_safe_without_open(self):
        with tempfile.TemporaryDirectory() as directory:
            sink = XdmfTrajectorySink(Path(directory) / "never-opened")
            sink.close()
            sink.close()

    def test_history_is_dropped_by_default_when_a_sink_is_attached(self):
        """Retaining the trajectory is the exact cost the sink exists to avoid, so attaching
        one flips the default rather than silently doing both."""
        problem, state = _make_problem()
        with tempfile.TemporaryDirectory() as directory:
            _final, history = simulate(
                problem,
                state,
                num_steps=3,
                show_progress=False,
                sink=open_run_directory(directory),
            )
            self.assertIsNone(history)

        with tempfile.TemporaryDirectory() as directory:
            _final, history = simulate(
                problem,
                state,
                num_steps=3,
                show_progress=False,
                sink=open_run_directory(directory),
                keep_history=True,
            )
            self.assertEqual(history.time.shape[0], 3)

    def test_sink_free_simulate_is_unchanged(self):
        problem, state = _make_problem()
        final, history = simulate(problem, state, num_steps=3, show_progress=False)
        self.assertEqual(history.time.shape[0], 3)
        self.assertAlmostEqual(float(final.time), 0.03, places=6)


class FieldTests(unittest.TestCase):
    def test_rest_state_has_unit_jacobian_and_zero_energy(self):
        problem, state = _make_problem()
        fields = compute_cell_fields(
            problem, state, ("jacobian", "energy_density"), dtype=np.float64
        )
        np.testing.assert_allclose(fields["jacobian"], 1.0, atol=1e-6)
        np.testing.assert_allclose(fields["energy_density"], 0.0, atol=1e-6)

    def test_unknown_field_names_are_rejected(self):
        problem, state = _make_problem()
        with self.assertRaises(ValueError):
            compute_cell_fields(problem, state, ("von_mises",))
        with self.assertRaises(ValueError):
            compute_point_fields(problem, state, ("acceleration",))

    def test_point_fields_subset_before_transfer(self):
        problem, state = _make_problem()
        indices = jnp.array([0, 2, 4], dtype=jnp.int32)
        subset = compute_point_fields(problem, state, ("velocity",), indices=indices)
        everything = compute_point_fields(problem, state, ("velocity",))
        self.assertEqual(subset["velocity"].shape, (3, 3))
        np.testing.assert_array_equal(
            subset["velocity"], everything["velocity"][np.asarray(indices)]
        )

    def test_disjoint_tets_get_distinct_body_ids(self):
        """``two_blocks`` is one mesh with two components whose tets interleave in index
        order, so no index range selects a body and a label is the only way in."""
        tets = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32)
        labels = build_body_ids(tets, 8)
        self.assertEqual(len(np.unique(labels)), 2)
        self.assertEqual(len(np.unique(labels[:4])), 1)
        self.assertEqual(len(np.unique(labels[4:])), 1)
        self.assertNotEqual(labels[0], labels[4])

    def test_connected_tets_share_one_body_id(self):
        tets = np.array([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=np.int32)
        self.assertEqual(len(np.unique(build_body_ids(tets, 5))), 1)


class ColliderExportTests(unittest.TestCase):
    def test_plane_and_sphere_are_written_as_polydata(self):
        problem, _state = _make_problem(
            colliders=[
                {"kind": "plane", "normal": (0.0, 0.0, 1.0), "offset": -1.0},
                {"kind": "sphere", "center": (0.0, 0.0, 5.0), "radius": 2.0},
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            path = export_colliders_vtp(Path(directory) / "colliders.vtp", problem)
            self.assertIsNotNone(path)
            root = ElementTree.parse(path).getroot()
            piece = root.find(".//Piece")
            num_points = int(piece.get("NumberOfPoints"))
            num_polys = int(piece.get("NumberOfPolys"))
            self.assertGreater(num_polys, 2)  # the plane's 2 plus a sphere's worth

            connectivity = np.fromstring(
                piece.find("Polys/DataArray[@Name='connectivity']").text, sep=" "
            ).astype(int)
            self.assertEqual(connectivity.size, 3 * num_polys)
            self.assertTrue((connectivity >= 0).all() and (connectivity < num_points).all())

            offsets = np.fromstring(
                piece.find("Polys/DataArray[@Name='offsets']").text, sep=" "
            ).astype(int)
            self.assertEqual(offsets[-1], 3 * num_polys)

            ids = np.fromstring(
                piece.find("CellData/DataArray[@Name='collider_id']").text, sep=" "
            ).astype(int)
            self.assertEqual(sorted(np.unique(ids).tolist()), [0, 1])

    def test_plane_patch_lies_on_the_plane_it_describes(self):
        """The patch is a finite stand-in for an infinite plane; if it does not satisfy
        dot(n, x) == offset it is drawn somewhere the barrier does not act."""
        normal, offset = (0.0, 0.0, 1.0), -1.0
        problem, _state = _make_problem(
            colliders=[{"kind": "plane", "normal": normal, "offset": offset}]
        )
        with tempfile.TemporaryDirectory() as directory:
            path = export_colliders_vtp(Path(directory) / "c.vtp", problem)
            points = np.fromstring(
                ElementTree.parse(path).getroot().find(".//Points/DataArray").text,
                sep=" ",
            ).reshape(-1, 3)
            np.testing.assert_allclose(points @ np.array(normal), offset, atol=1e-5)

    def test_no_colliders_writes_nothing(self):
        problem, _state = _make_problem()
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(
                export_colliders_vtp(Path(directory) / "colliders.vtp", problem)
            )


if __name__ == "__main__":
    unittest.main()

"""Validation against closed-form results.

Two distinct questions, kept apart because they fail for different reasons and are fixed in
different places:

**Verification** -- are the equations being solved correctly? Rigid-body invariance, the
kinematic patch test, mass conservation, and the constitutive model against its own textbook
statement. These hold to machine precision, are independent of how well the solver converges,
and are therefore the tests that stay meaningful while convergence is an open question.

**Validation** -- are they the right equations? Beam theory and the like. These need the
solver to actually reach equilibrium, so today they record a gap rather than confirm one.

The separation matters practically: a single "compare the final number" suite would report a
large error and send you looking for a constitutive or assembly bug, when the verification
tier says plainly that the constitutive model and assembly are exact and the problem is that
the solve has not finished.

Geometry for the physical validation cases is **authored, not generated**: surfaces are
modelled in CAD, tetrahedralised with fTetWild, and committed under ``assets/validation/``,
so the discretisation under test is one that was designed. ``assets.REQUIRED_ASSETS`` is the
specification for each mesh. The mesh is therefore an input that can itself be wrong, which
is why ``meshes`` is a set of quality checks rather than a generator.

The one deliberate exception is the MMS convergence study, which is geometry-agnostic and
needs a *controlled abscissa* more than a designed shape: ``seeds.kuhn_box`` plus
``subdivide.subdivision_family`` generate nested box families with exactly h/2 per level,
and ``equilibrium.polish_to_equilibrium`` removes the solver residual so the measured error
is discretisation-only. Each of those module docstrings carries the measurements behind the
choice.
"""

from diff_vbd.validation.analytical import (
    BeamReference,
    HangingBarReference,
    hanging_bar_reference,
    IndentationReference,
    LameThickCylinderReference,
    beam_reference,
    cone_reference,
    flat_punch_reference,
    hertz_sphere_reference,
    lame_thick_cylinder_reference,
    lame_to_youngs_poisson,
    linear_elastic_energy_density,
    stable_neo_hookean_reference,
    uniform_scaling_jacobian,
)
from diff_vbd.validation.assets import (
    REQUIRED_ASSETS,
    MeshAsset,
    MissingValidationAsset,
    asset_root,
    available_assets,
    case_root,
    load_manifest,
    load_mesh,
    load_refinement_family,
    refinement_levels,
    selector_path,
)
from diff_vbd.validation.equilibrium import (
    PolishedEquilibrium,
    polish_problem,
    polish_to_equilibrium,
)
from diff_vbd.validation.manufactured import (
    ManufacturedSolution,
    consistent_load_acceleration,
    fit_convergence_order,
    lumped_load_acceleration,
    manufactured_solution,
    mms_error_norms,
    per_interval_orders,
)
from diff_vbd.validation.seeds import kuhn_box
from diff_vbd.validation.subdivide import subdivide_once, subdivision_family
from diff_vbd.validation.meshes import (
    aspect_ratios,
    beam_dimensions,
    clamped_end_mask,
    face_at_extreme,
    surface_volume,
    tet_orientations,
    total_volume,
)

__all__ = [
    "REQUIRED_ASSETS",
    "BeamReference",
    "HangingBarReference",
    "IndentationReference",
    "LameThickCylinderReference",
    "ManufacturedSolution",
    "MeshAsset",
    "MissingValidationAsset",
    "PolishedEquilibrium",
    "aspect_ratios",
    "asset_root",
    "available_assets",
    "case_root",
    "beam_dimensions",
    "beam_reference",
    "clamped_end_mask",
    "cone_reference",
    "consistent_load_acceleration",
    "face_at_extreme",
    "fit_convergence_order",
    "flat_punch_reference",
    "hanging_bar_reference",
    "hertz_sphere_reference",
    "kuhn_box",
    "lumped_load_acceleration",
    "manufactured_solution",
    "mms_error_norms",
    "per_interval_orders",
    "polish_problem",
    "polish_to_equilibrium",
    "subdivide_once",
    "subdivision_family",
    "surface_volume",
    "lame_thick_cylinder_reference",
    "lame_to_youngs_poisson",
    "linear_elastic_energy_density",
    "load_manifest",
    "load_mesh",
    "load_refinement_family",
    "refinement_levels",
    "selector_path",
    "stable_neo_hookean_reference",
    "tet_orientations",
    "total_volume",
    "uniform_scaling_jacobian",
]

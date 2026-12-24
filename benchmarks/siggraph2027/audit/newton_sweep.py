"""Swept audit of the solver's accepted Newton updates: ``python -m benchmarks.siggraph2027.audit.newton_sweep CONFIG --out DIR``.

A validation run (``final.md`` §3.1), not a timing: it checks that the solver stays feasible along
the path it actually takes inside a step, not only at step ends.

The megakernel runs a step's whole Newton loop on the device and returns the last iterate only. Its
pass budget is an argument, though. For every step of a free rollout this script first takes the
step normally (P passes), then runs the same kernel call again from the same inputs with budgets
1, 2, ..., P, which gives the iterates x_1 ... x_P; x_0 is the step's start. Each move
x_(b-1) -> x_b is one accepted update: a straight line per vertex, already truncated by DAT and
scaled by the line search. Every move is audited with ``collision.audit_swept`` and every iterate's
analytic-collider distance is recorded.

Caveat, measured and reported: the kernel is not repeatable to the last bit (its assembly adds with
floating-point atomics in thread-arrival order), so the budget-b run is not bit-for-bit the first b
passes of the normal step. ``replay_gap`` is the largest difference between the budget-P replay and
the normal step's result; the audit's conclusions hold for moves perturbed by that much, which has to
be far below the separations observed for the audit to mean anything.

Two additions deal with that caveat where it bites (a step whose replays drift apart by more than the
separations, as on a collapsing stack). ``repeat_gap`` is the difference between two runs with the same
budget, recorded per update: a contact reported between x_(b-1) and x_b means nothing when the two came
from runs that had already drifted apart, because that pair is then not one move of any run. And with
``chain: true`` the script also audits a chained sequence y_0 = x_0, y_b = one kernel pass started at
y_(b-1): each of those moves is exactly one accepted update from the state the audit holds, whatever
the repeatability, though the sequence is not the normal step's path (each pass starts a fresh kernel
call). Rows carry ``mode``: ``replay`` or ``chain``.

``pair: true`` closes what those two leave open. The kernel's work buffer still holds the last pass's
trial and intended displacement when a call returns, and their difference is the iterate that pass
started from (``KernelResult.last_move``, ``debug=True``). So the budget-b run alone gives both ends of
its b-th update, x_(b-1) and x_b, from one run: a move the multi-pass kernel really made, repeatable or
not. ``pair_gap`` is the distance of that recovered x_(b-1) from the budget-(b-1) run's result, which
checks the recovery wherever the kernel repeats. A run that stopped before spending its budget is
skipped and counted (``short``). Rows of this mode also carry what the kernel reports of its own pass
(candidate pairs, share of vertices DAT cut, smallest truncation ratio) and of the step (smallest pair
distance it saw, detections, worst pair count against the buffer's capacity). Mode ``pair``.

``properties: true`` (with ``pair``) adds the two properties that feasibility does not imply
(``properties.py``): for every audited update the step's energy at both ends with complete pair sets
and at the end with the pair set the pass could see, the pairs that came within ``d_hat`` from beyond
the query radius, and for every step the reference residual at the final state with a pair set
detected there. Rows also carry the kernel's split of its truncation count (contact, radius only)
and the step's query radius.

Only ``initial_guess: previous`` is supported: there the first iterate is the step's start, so the
moves audited are all the moves made. Configuration: the runner's format (``scenes``, ``steps``,
``solver.options``, ``solver.scene_options``).
"""

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from benchmarks.siggraph2027 import manifest, scene as scene_module
from benchmarks.siggraph2027.adapters import newton_mk
from benchmarks.siggraph2027.audit import collision, properties


def audit_scene(config: dict, scene_id: str, out: Path) -> dict:
    import jax

    jax.config.update("jax_enable_x64", True)
    from diff_vbd.solver.newton_mk import NewtonMkOptions, NewtonMkSolver

    scene = scene_module.build(scene_id)
    values = {}
    if config["solver"].get("scene_options", "none") == "tuned":
        values.update(newton_mk.tuned_options(scene_id))
    values.update(config["solver"].get("options") or {})
    values["on_not_converged"] = "accept"
    options = NewtonMkOptions.from_mapping(values)
    if options.initial_guess != "previous":
        raise SystemExit("newton_sweep: only initial_guess 'previous' is supported (the first iterate must be the step's start)")
    solver = NewtonMkSolver(options)
    problem, state = newton_mk.build_problem(scene)
    carry = solver.init_carry(problem, state)
    mesh = collision.Surface(scene.tets)
    d_hat = float(scene.contact["d_hat"])
    radius = float(config.get("sweep_radius_dhat", 1.0)) * d_hat
    steps = int(config.get("steps", scene.steps))
    repeat, chain, pair = (bool(config.get(key, False)) for key in ("repeat", "chain", "pair"))
    evaluator = properties.Evaluator(problem, options) if config.get("properties", False) else None
    free = np.logical_not(np.asarray(problem.boundary_conditions.dirichlet_component_mask))
    free = np.broadcast_to(free if free.ndim == 2 else free[:, None], np.asarray(state.position).shape)
    short_runs = 0
    out.mkdir(parents=True, exist_ok=True)
    info = manifest.collect(precision="float64", seed=int(config.get("seed", 0)))
    info.update(scene=scene.summary(), kind="newton_sweep", resolved_options={name: getattr(options, name) for name in options.__dataclass_fields__})
    (out / f"{scene_id}.manifest.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
    rows, started = [], time.time()
    with open(out / f"{scene_id}.updates.jsonl", "w") as handle:
        for step in range(steps):
            result = solver.step(problem, state, carry)
            report = result.carry.report
            # The calls of the carry the step ended with (a grown pair buffer replaces them mid-step).
            used = dataclasses.replace(carry, detector=result.carry.detector, step_function=result.carry.step_function,
                                       detect_rebuild_function=result.carry.detect_rebuild_function,
                                       finish_function=result.carry.finish_function)
            setup = solver.prepare(problem, state, used)
            prescribed = np.asarray(setup.prescribed_position)

            def call(first, start, budget, debug=False, move_budget=0.0):
                return used.step_function(setup.problem, setup.space, first, setup.target, start,
                                          setup.prescribed_position, 0.0, budget=budget, guess=setup.guess,
                                          law=used.law, debug=debug, move_budget=move_budget, **setup.device)

            def kernel(first, start, budget):
                return np.asarray(call(first, start, budget).position)

            iterates, repeat_gaps, extra = [np.asarray(state.position)], [None], {}
            pair_moves, short = [], 0
            advancing = options.advance_moves > 0
            if advancing and not pair:
                raise SystemExit("newton_sweep: advance_moves needs pair: true (the moves of a pass are not straight lines)")
            # With advancing a pass is several moves; the kernel then ends a call after a given number
            # of moves and leaves the position its last move started from in ``last_move[0]``.
            for budget in range(1, (report.passes + report.advances if advancing else report.passes) + 1):
                if advancing:
                    run = call(setup.first, state.position, options.max_newton_passes, debug=True, move_budget=float(budget))
                    after = np.asarray(run.position)
                    iterates.append(after)
                    if int(run.moves) != budget:
                        short += 1
                        continue
                    before = np.asarray(run.last_move)[0]
                    pair_moves.append(("pair", budget, before, after))
                    kernel_row = np.asarray(run.rows)[int(run.passes) - 1]
                    extra[budget] = dict(
                        pair_gap=float(np.abs(before - iterates[budget - 1]).max()), kernel_pass=int(run.passes),
                        kernel_pairs=int(kernel_row[8]), kernel_truncated_fraction=float(kernel_row[5]),
                        kernel_contact_truncated_fraction=float(kernel_row[10]),
                        kernel_radius_truncated_fraction=float(kernel_row[11]), kernel_advances=int(kernel_row[12]),
                        kernel_min_ratio=float(kernel_row[6]), kernel_step_length=float(kernel_row[3]),
                        kernel_min_distance=float(np.sqrt(max(float(run.min_sq), 0.0))) if np.isfinite(float(run.min_sq)) else None,
                        kernel_detections=int(run.detections), kernel_found=int(run.found),
                        kernel_capacity=int(used.detector.capacity) if used.detector is not None else 0)
                    continue
                if not pair:
                    iterates.append(kernel(setup.first, state.position, budget))
                else:
                    run = call(setup.first, state.position, budget, debug=True)
                    after = np.asarray(run.position)
                    iterates.append(after)
                    if int(run.passes) != budget:
                        short += 1
                    else:
                        if budget == 1:
                            before = iterates[0]
                        else:
                            trial, displacement = np.asarray(run.last_move)
                            before = np.where(free, trial, prescribed) - displacement
                        pair_moves.append(("pair", budget, before, after))
                        kernel_row = np.asarray(run.rows)[budget - 1]
                        extra[budget] = dict(
                            pair_gap=float(np.abs(before - iterates[budget - 1]).max()),
                            kernel_pairs=int(kernel_row[8]), kernel_truncated_fraction=float(kernel_row[5]),
                            kernel_contact_truncated_fraction=float(kernel_row[10]),
                            kernel_radius_truncated_fraction=float(kernel_row[11]),
                            kernel_min_ratio=float(kernel_row[6]), kernel_step_length=float(kernel_row[3]),
                            kernel_min_distance=float(np.sqrt(max(float(run.min_sq), 0.0))) if np.isfinite(float(run.min_sq)) else None,
                            kernel_detections=int(run.detections), kernel_found=int(run.found),
                            kernel_capacity=int(used.detector.capacity) if used.detector is not None else 0)
                repeat_gaps.append(float(np.abs(kernel(setup.first, state.position, budget) - iterates[-1]).max()) if repeat else None)
            final = np.asarray(result.state.position)
            replay_gap = float(np.abs(iterates[-1] - final).max()) if report.passes else 0.0
            moves = [("replay", index, iterates[index - 1], iterates[index]) for index in range(1, len(iterates))]
            if pair:
                moves = pair_moves  # the replay pairs add nothing once both ends come from one run
                short_runs += short
            if chain:
                current = iterates[0]
                for index in range(1, report.passes + 1):
                    following = kernel(current, current, 1)
                    moves.append(("chain", index, current, following))
                    current = following
            for mode, index, before, after in moves:
                swept = collision.audit_swept(before, after, scene.tets, colliders=scene.colliders,
                                              radius=radius, surface_data=mesh)
                row = dict(scene_id=scene_id, step=step, mode=mode, update=index, passes=int(report.passes), converged=bool(report.converged),
                           replay_gap=replay_gap if mode != "chain" and index == len(iterates) - 1 else None,
                           repeat_gap=repeat_gaps[index] if mode == "replay" else None,
                           **(extra.get(index, {}) if mode == "pair" else {}),
                           collider_start=[c["start"] for c in swept["colliders"]], collider_end=[c["end"] for c in swept["colliders"]],
                           **{key: swept[key] for key in ("largest_vertex_move", "vertex_triangle_pairs", "edge_edge_pairs", "contacts",
                                                          "first_contact_time", "uncertified_pairs", "minimum_distance_observed",
                                                          "minimum_distance_certified", "iterations")})
                if evaluator is not None and mode == "pair":
                    used_radius = float(setup.device["query_radius"])
                    row.update(properties.activation_entries(before, after, mesh, d_hat, used_radius))
                    row.update(evaluator.energies(before, after, setup.target, state.position, used_radius))
                rows.append(row)
                handle.write(json.dumps(row) + "\n")
                handle.flush()
            # The step's own result, as a static check of the state the rollout continues from.
            static = collision.audit_static(final, scene.tets, rest_positions=scene.rest_positions, colliders=scene.colliders,
                                            radius=radius, surface_data=mesh)
            rows.append(dict(scene_id=scene_id, step=step, update=None, mode="step_end", passes=int(report.passes),
                             converged=bool(report.converged), static_intersections=static["intersections"],
                             static_inverted=static["inverted_tets"], minimum_jacobian=static["minimum_jacobian"],
                             largest_step_move=float(np.abs(final - iterates[0]).max()),
                             largest_speed_after=float(np.abs(np.asarray(result.state.velocity)).max()),
                             query_radius=float(report.query_radius), residual=float(report.residual),
                             threshold=float(report.threshold), start_residual=float(report.start_residual),
                             stalled=bool(report.stalled), contact_limited_passes=int(report.contact_limited_passes),
                             radius_limited_passes=int(report.radius_limited_passes), advances=int(report.advances),
                             **(evaluator.residuals(final, setup.target, state.position, float(setup.device["query_radius"]))
                                if evaluator is not None else {})))
            handle.write(json.dumps(rows[-1]) + "\n")
            state, carry = result.state, result.carry

    chained = [row for row in rows if row.get("mode") == "chain"]
    updates = [row for row in rows if row.get("mode") == ("pair" if pair else "replay")]
    observed = [row["minimum_distance_observed"] for row in updates if row["minimum_distance_observed"] is not None]
    collider = [value for row in updates for value in row["collider_start"] + row["collider_end"]]
    gaps = [row["replay_gap"] for row in updates if row["replay_gap"] is not None]
    summary = dict(
        scene_id=scene_id, solver_commit=info["repository"]["commit"], steps=steps, updates=len(updates), d_hat=d_hat, sweep_radius=radius,
        updates_with_contact=sum(row["contacts"] > 0 for row in updates), contacts=sum(row["contacts"] for row in updates),
        uncertified_pairs=sum(row["uncertified_pairs"] for row in updates),
        minimum_distance_observed=min(observed) if observed else None,
        minimum_distance_certified=0.5 * min(observed) if observed else None,
        collider_minimum_signed_distance=min(collider) if collider else None,
        updates_with_collider_penetration=sum(any(v < 0.0 for v in row["collider_start"] + row["collider_end"]) for row in updates),
        largest_vertex_move=max((row["largest_vertex_move"] for row in updates), default=None),
        replay_gap_max=max(gaps) if gaps else None,
        repeat_gap_max=max((row["repeat_gap"] for row in updates if row["repeat_gap"] is not None), default=None),
        mode="pair" if pair else "replay", short_runs=short_runs,
        pair_gap_max=max((row["pair_gap"] for row in updates if row.get("pair_gap") is not None), default=None),
        kernel_min_distance=min((row["kernel_min_distance"] for row in updates if row.get("kernel_min_distance") is not None), default=None),
        kernel_found_max=max((row["kernel_found"] for row in updates if "kernel_found" in row), default=None),
        kernel_capacity=max((row["kernel_capacity"] for row in updates if "kernel_capacity" in row), default=None),
        chain_updates=len(chained), chain_updates_with_contact=sum(row["contacts"] > 0 for row in chained),
        chain_contacts=sum(row["contacts"] for row in chained),
        chain_uncertified_pairs=sum(row["uncertified_pairs"] for row in chained),
        chain_minimum_distance_observed=min((row["minimum_distance_observed"] for row in chained
                                             if row["minimum_distance_observed"] is not None), default=None),
        chain_collider_minimum_signed_distance=min((v for row in chained for v in row["collider_start"] + row["collider_end"]), default=None),
        chain_largest_vertex_move=max((row["largest_vertex_move"] for row in chained), default=None),
        step_end_intersections=sum(row["static_intersections"] for row in rows if row["update"] is None),
        step_end_inverted=sum(row["static_inverted"] for row in rows if row["update"] is None),
        steps_not_converged=sum(not row["converged"] for row in rows if row["update"] is None),
        steps_with_inverted=sum(row["static_inverted"] > 0 for row in rows if row["update"] is None),
        minimum_jacobian=min(row["minimum_jacobian"] for row in rows if row["update"] is None),
        passes_total=sum(row["passes"] for row in rows if row["update"] is None),
        passes_max=max(row["passes"] for row in rows if row["update"] is None),
        query_radius_max=max(row["query_radius"] for row in rows if row["update"] is None),
        contact_limited_passes=sum(row["contact_limited_passes"] for row in rows if row["update"] is None),
        radius_limited_passes=sum(row["radius_limited_passes"] for row in rows if row["update"] is None),
        **_property_summary(rows, updates),
        seconds=time.time() - started)
    (out / f"{scene_id}.summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("SWEEP " + json.dumps(summary), flush=True)
    return summary


def _property_summary(rows, updates) -> dict:
    """Descent and convergence counts (empty without ``properties``)."""
    measured = [row for row in updates if "energy_before" in row]
    if not measured:
        return {}
    # An update raised the energy when the rise exceeds the rounding the line search itself allows.
    rounding = lambda row: 64.0 * np.finfo(float).eps * abs(row["energy_before"])
    rose = [row for row in measured if row["energy_after"] > row["energy_before"] + rounding(row)]
    rose_seen = [row for row in measured if row["energy_after_seen"] > row["energy_before"] + rounding(row)]
    ends = [row for row in rows if row["update"] is None and "reference_free_residual" in row]
    converged = [row for row in ends if row["converged"] and row["passes"] > 0 and row["threshold"] > 0.0]
    ratios = [row["reference_free_residual"] / row["threshold"] for row in converged]
    return dict(
        property_updates=len(measured),
        updates_entered_unseen=sum(row["entered_unseen"] > 0 for row in measured),
        pairs_entered_unseen=sum(row["entered_unseen"] for row in measured),
        unseen_minimum_distance=min((row["unseen_minimum_distance"] for row in measured
                                     if row["unseen_minimum_distance"] is not None), default=None),
        updates_energy_rose=len(rose), updates_energy_rose_with_unseen=sum(row["entered_unseen"] > 0 for row in rose),
        updates_seen_energy_rose=len(rose_seen),
        largest_relative_energy_rise=max(((row["energy_after"] - row["energy_before"]) / max(abs(row["energy_before"]), 1e-300)
                                          for row in rose), default=0.0),
        largest_missing_energy=max((row["energy_after"] - row["energy_after_seen"] for row in measured), default=0.0),
        converged_steps_checked=len(converged),
        converged_steps_above_threshold=sum(ratio > 1.0 for ratio in ratios),
        converged_steps_above_10x_threshold=sum(ratio > 10.0 for ratio in ratios),
        largest_reference_residual_over_threshold=max(ratios, default=None))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--out", required=True)
    parser.add_argument("--scenes", nargs="*")
    arguments = parser.parse_args(argv)
    config = yaml.safe_load(Path(arguments.config).read_text())
    for scene_id in arguments.scenes or config["scenes"]:
        audit_scene(config, scene_id, Path(arguments.out).expanduser())
    return 0


if __name__ == "__main__":
    sys.exit(main())

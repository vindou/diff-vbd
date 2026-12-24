"""The StiffGIPC adapter: a canonical scene to the authors' solver, through the headless driver.

The solver is the authors' release (github.com/KemengHuang/Stiff-GIPC, pinned in the manifest) built
with their compile definitions; ``stiffgipc_driver.py`` derives a driver without OpenGL from their
``app/gl_main.cu`` and adds counters to a copy of their PCG file. None of their files is edited.

Translation (``export``). The canonical frame is z up with the floor at z = 0. StiffGIPC is y up
inside a fixed box: floor y = -1, walls x = +-1 and z = +-1, gravity 9.8 along -y, all hard-coded.
A point p maps to R p + t with the proper rotation R: (x, y, z) -> (x, z, -y), which keeps tet
orientation. Bodies with Dirichlet vertices are centred on the origin; free bodies are centred in
x and z with the floor at y = -1. What StiffGIPC cannot express is refused, not approximated:
analytic colliders other than the floor plane z = 0, a Dirichlet set that is not "all vertices
below a coordinate", per-tet materials, a start away from the rest shape or with velocity.

What differs from the canonical scene and cannot be removed is returned as ``declared_differences``
and written into the package: the contact energy (their log barrier with adaptive stiffness; the
scene's cubic stiffness is not used), the box walls, and gravity when the scene's is not 9.8.
The barrier width is matched to the scene's ``d_hat`` unless ``contact_width: authors_default``.

Protocol (``free_rollout``). Every repetition is one process of the driver from the initial state.
Repetition -1 also dumps the state after every step (for the trajectory and Jacobians); the timed
ones do not. ``wall_time_ms`` is the driver's own figure for one ``IPC_Solver`` call with the device
synchronised after it. ``newton_iterations`` is the number of linear solves of the step and
``pcg_iterations`` their PCG iterations. The driver does not report why a step ended, so the status
is ``not_reported``; a non-finite state ends the run as ``invalid_geometry``.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from benchmarks.siggraph2027 import records
from benchmarks.siggraph2027.scene import CanonicalScene, tet_jacobians

SOLVER_ID = "stiffgipc"
R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
#: The authors' settings in app/gl_main.cu (LoadSettings).
AUTHORS_DEFAULTS = dict(newton_tol=1e-2, pcg_tol=1e-4, relative_dhat=1e-3)


def _binary(config: dict) -> Path:
    path = config["solver"].get("binary") or os.environ.get("GIPC_BIN")
    if not path:
        raise SystemExit("stiffgipc: set solver.binary in the configuration or GIPC_BIN")
    path = Path(os.path.expandvars(os.path.expanduser(str(path))))
    if not path.exists():
        raise SystemExit(f"stiffgipc: no binary at {path}")
    return path


def baseline_info(config: dict) -> dict:
    """Revision and build of the baseline, for the manifest."""
    binary = _binary(config)
    info = dict(name="Stiff-GIPC", url="https://github.com/KemengHuang/Stiff-GIPC", binary=str(binary),
                binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
    root = binary.resolve().parents[2]  # <clone>/headless/<build>/gipc_headless
    for key, command in (("commit", ["git", "rev-parse", "HEAD"]), ("dirty", ["git", "status", "--porcelain", "--untracked-files=no"])):
        try:
            out = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=20)
            info[key] = out.stdout.strip() if out.returncode == 0 else None
        except OSError:
            info[key] = None
    cache = binary.parent / "CMakeCache.txt"
    if cache.exists():
        wanted = ("CMAKE_CUDA_COMPILER:", "CMAKE_CUDA_ARCHITECTURES:", "CMAKE_BUILD_TYPE:", "CMAKE_CUDA_FLAGS:", "CMAKE_CXX_COMPILER:")
        info["cmake"] = {line.split(":", 1)[0]: line.split("=", 1)[1].strip() for line in cache.read_text().splitlines()
                         if line.startswith(wanted)}
    info["compile_definitions"] = "USE_SNK1 ADAPTIVE_KAPPA USE_FRICTION USE_QUADRATIC_BENDING (the authors' CMakeLists)"
    return info


def export(scene: CanonicalScene, out: Path, options: dict) -> dict:
    """Write ``<scene id>.msh`` and ``scene.txt`` for the driver; returns the frame and the declared differences."""
    differences = ["contact energy: StiffGIPC's log barrier with adaptive stiffness (the scene's cubic stiffness is not used)",
                   "domain: StiffGIPC's box has walls at x = +-1 and z = +-1 in its frame (checked: the body starts inside)"]
    if np.ndim(scene.mu) != 0:
        raise NotImplementedError(f"{scene.scene_id}: per-tet materials are not exported to StiffGIPC")
    if scene.law != "stable_neo_hookean":
        raise NotImplementedError(f"{scene.scene_id}: law {scene.law!r} is not exported to StiffGIPC")
    if not np.array_equal(scene.initial_position, scene.rest_positions) or np.any(scene.initial_velocity != 0.0):
        raise NotImplementedError(f"{scene.scene_id}: StiffGIPC starts from the rest shape at rest")
    gravity = np.asarray(scene.gravity, dtype=float)
    if gravity[0] != 0.0 or gravity[1] != 0.0 or gravity[2] >= 0.0:
        raise NotImplementedError(f"{scene.scene_id}: gravity {gravity} is not along -z")
    if abs(-gravity[2] - 9.8) > 1e-12:
        differences.append(f"gravity: StiffGIPC uses 9.8 m/s^2 (hard-coded); the scene has {-gravity[2]:g}")
    for collider in scene.colliders:
        plane = collider.get("kind") == "plane" and tuple(collider["normal"]) == (0.0, 0.0, 1.0) and float(collider["offset"]) == 0.0
        if not plane:
            raise NotImplementedError(f"{scene.scene_id}: StiffGIPC has no collider for {collider}")
    mu, lam = float(scene.mu), float(scene.lam)
    young, poisson = mu * (3.0 * lam + 2.0 * mu) / (lam + mu), lam / (2.0 * (lam + mu))

    rotated = scene.rest_positions @ R.T
    shift = -0.5 * (rotated.min(axis=0) + rotated.max(axis=0))
    pin = {}
    if scene.dirichlet_mask.any():
        axis = None
        for candidate in range(3):  # the Dirichlet set as "coordinate below a threshold", in StiffGIPC's frame
            values = rotated[:, candidate]
            inside, outside = values[scene.dirichlet_mask], values[~scene.dirichlet_mask]
            if inside.max() < outside.min():
                axis, below = candidate, 0.5 * (inside.max() + outside.min())
                break
        if axis is None:
            raise NotImplementedError(f"{scene.scene_id}: the Dirichlet set is not a half-space; StiffGIPC's driver cannot pin it")
        pin = {"pin_axis": axis, "pin_below": float(below + shift[axis])}
        if scene.colliders:
            raise NotImplementedError(f"{scene.scene_id}: a pinned body over a floor is not exported")
        differences.append("colliders: StiffGIPC's floor and walls exist although the scene has none (checked: the body starts inside)")
    else:
        shift[1] = -1.0  # canonical floor z = 0 -> StiffGIPC floor y = -1
    placed = rotated + shift
    if np.abs(placed[:, [0, 2]]).max() >= 1.0 or placed[:, 1].min() <= -1.0:
        raise NotImplementedError(f"{scene.scene_id}: does not fit inside StiffGIPC's box")

    out.mkdir(parents=True, exist_ok=True)
    # StiffGIPC caches its METIS-sorted copy under the file's stem, so the stem carries the scene's hash.
    mesh = out / f"{scene.scene_id}-{scene.content_hash()[:12]}.msh"
    with open(mesh, "w") as handle:
        handle.write(f"$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{len(placed)}\n")
        for index, (x, y, z) in enumerate(placed, 1):
            handle.write(f"{index} {x:.17g} {y:.17g} {z:.17g}\n")
        handle.write(f"$EndNodes\n$Elements\n{len(scene.tets)}\n")
        for index, tet in enumerate(scene.tets.astype(np.int64) + 1, 1):
            handle.write(f"{index} 4 0 {tet[0]} {tet[1]} {tet[2]} {tet[3]}\n")
        handle.write("$EndElements\n")
    entries = dict(mesh=str(mesh.resolve()), young=young, poisson=poisson, density=float(scene.density), dt=float(scene.dt), **pin)
    width = options.get("contact_width", "match_scene")
    if scene.colliders or scene.self_collision:
        entries["friction"] = float(scene.contact["friction"])
        if width == "match_scene":
            entries["relative_dhat"] = float(scene.contact["d_hat"]) / float(np.linalg.norm(np.ptp(placed, axis=0)))
        elif width != "authors_default":
            raise ValueError(f"contact_width must be match_scene or authors_default, got {width!r}")
    for key in ("newton_tol", "pcg_tol"):
        if options.get(key) is not None:
            entries[key] = float(options[key])
    (out / "scene.txt").write_text("".join(f"{key} {value!r}\n" if isinstance(value, float) else f"{key} {value}\n"
                                           for key, value in entries.items()))
    return dict(entries=entries, shift=shift, placed=placed, declared_differences=differences)


def _to_canonical(states: np.ndarray, placed: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Dumped states (solver vertex order, solver frame) in canonical order and frame. Frame 0 is the rest shape."""
    def order(points):
        return np.lexsort(np.round(points, 9).T[::-1])
    theirs, ours = order(states[0]), order(placed)
    mapping = np.empty(len(placed), dtype=np.int64)
    mapping[ours] = theirs
    gap = float(np.abs(states[0][mapping] - placed).max())
    if gap > 1e-9:
        raise RuntimeError(f"rest positions do not match after sorting (largest gap {gap:.3e})")
    return (states[:, mapping] - shift) @ R  # p = R^T (q - t)


def free_rollout(scene: CanonicalScene, config: dict, run_id: str, emit, trajectory=None, workdir=None) -> dict:
    solver_config = config["solver"]
    options = dict(AUTHORS_DEFAULTS, contact_width="match_scene")
    options.update(solver_config.get("options") or {})
    binary = _binary(config)
    work = Path(workdir)
    exported = export(scene, work, options)
    steps = int(config.get("steps", scene.steps))
    environment = dict(os.environ, GIPC_SUITE_SCENE=str(work / "scene.txt"), GIPC_STEPS=str(steps))
    if solver_config.get("ld_library_path"):
        environment["LD_LIBRARY_PATH"] = os.path.expandvars(str(solver_config["ld_library_path"])) + ":" + environment.get("LD_LIBRARY_PATH", "")
    facts = dict(resolved_options=dict(options, scene_file=exported["entries"]), repetitions=[],
                 declared_differences=exported["declared_differences"])
    count = len(scene.rest_positions)

    for repetition in range(-1, int(config.get("repetitions", 5))):
        run_environment = dict(environment)
        dump = work / "state.bin"
        if repetition < 0:
            run_environment["GIPC_DUMP_STATE"] = str(dump)
        log = work / f"run{repetition}.log"
        start = time.perf_counter()
        with open(log, "w") as handle:
            try:
                code = subprocess.run([str(binary)], cwd=work, env=run_environment, stdout=handle, stderr=subprocess.STDOUT,
                                      timeout=float(solver_config.get("timeout_s", 3600))).returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        process_ms = 1e3 * (time.perf_counter() - start)
        lines = [line.split() for line in open(log, errors="replace") if line.startswith("GIPC_STEP ")]
        states = None
        if repetition < 0 and dump.exists() and code == 0:
            raw = np.fromfile(dump, dtype=np.float64).reshape(-1, count, 3)
            states = _to_canonical(raw, exported["placed"], exported["shift"])
            if trajectory is not None:
                trajectory.extend(states)
            dump.unlink()
        setup_ms = process_ms - sum(float(line[2]) for line in lines)
        for index, line in enumerate(lines):
            record = dict(run_id=run_id, scene_id=scene.scene_id, solver_id=SOLVER_ID, repetition=repetition, step=index,
                          simulation_time=(index + 1) * scene.dt, status="not_reported", wall_time_ms=float(line[2]),
                          setup_time_ms=setup_ms if index == 0 else 0.0, pcg_iterations=int(line[4]), newton_iterations=int(line[6]))
            if states is not None and index + 1 < len(states):
                jacobians = tet_jacobians(scene.rest_positions, scene.tets, states[index + 1])
                record.update(minimum_jacobian=float(jacobians.min()), inverted_tet_count=int((jacobians <= 0.0).sum()))
            emit(records.timestep(**record))
        ended = "completed"
        if code != 0 or len(lines) != steps:
            status = "invalid_geometry" if code == 3 else "error"
            emit(records.timestep(run_id=run_id, scene_id=scene.scene_id, solver_id=SOLVER_ID, repetition=repetition,
                                  step=len(lines), status=status, wall_time_ms=None,
                                  error=f"driver exit {code} after {len(lines)} of {steps} steps; see work/{log.name}"))
            ended = f"failed at step {len(lines)}: {status} (exit {code})"
        facts["repetitions"].append(dict(repetition=repetition, setup_time_ms=setup_ms, process_ms=process_ms, ended=ended))
    return facts

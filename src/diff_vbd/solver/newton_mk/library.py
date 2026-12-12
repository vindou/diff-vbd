"""Locating, checking and loading the solver's CUDA libraries.

The libraries are built from ``cuda/*.cu`` by ``python -m diff_vbd.solver.newton_mk.build`` into a
directory outside the repository, with a ``manifest.json`` that records what was built: a hash of
the sources and flags, the compiler, and the jaxlib the FFI header came from. ``register`` refuses
a directory whose manifest is missing or does not match the running process, and says how to build.

Directory: ``$DIFF_VBD_NEWTON_MK_BUILD`` if set, else ``~/.cache/diff_vbd/newton_mk/<source hash>``.
"""

import ctypes
import hashlib
import importlib.metadata
import json
import os
import pathlib
import subprocess

SOURCES = pathlib.Path(__file__).resolve().parent / "cuda"
BUILD_VARIABLE = "DIFF_VBD_NEWTON_MK_BUILD"
BUILD_COMMAND = "python -m diff_vbd.solver.newton_mk.build"

#: Library name -> (source file, fused multiply-add). FMA is on where the kernel is bound by
#: double-precision throughput and stays at round-off against the JAX reference (the megakernel and
#: the element and pair blocks); it is off where iteration counts are compared bit for bit.
LIBRARIES = {
    "step": ("step.cu", True),
    "detect": ("detect.cu", False),
    "elastic": ("elastic.cu", True),
    "pair": ("pair.cu", True),
    "galerkin": ("galerkin.cu", False),
    "pcgb": ("pcgb.cu", False),
    "pcgs": ("pcgs.cu", False),
}
COMMON_FLAGS = ("-O3", "-std=c++17", "--shared", "-Xcompiler", "-fPIC")
DEFAULT_ARCH = "sm_89"


class NewtonMkLibraryError(RuntimeError):
    """The CUDA libraries are missing, stale, or built for another jaxlib or CUDA."""


def source_hash(arch: str = DEFAULT_ARCH, defines: tuple = ()) -> str:
    """Hash of every kernel source and of the flags they are compiled with."""
    digest = hashlib.sha256()
    for path in sorted(SOURCES.glob("*.cu")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    digest.update(repr((sorted(LIBRARIES.items()), COMMON_FLAGS, arch, tuple(defines))).encode())
    return digest.hexdigest()[:16]


def jaxlib_cuda() -> tuple[str, int | None]:
    """``(jaxlib version, CUDA major of the installed JAX CUDA plugin or None)``."""
    try:
        version = importlib.metadata.version("jaxlib")
    except importlib.metadata.PackageNotFoundError:
        version = "missing"
    for major in (13, 12, 11):
        try:
            importlib.metadata.version(f"jax-cuda{major}-plugin")
            return version, major
        except importlib.metadata.PackageNotFoundError:
            continue
    return version, None


def device_arch() -> str | None:
    """``sm_NN`` of the least capable CUDA device ``nvidia-smi`` lists, or ``None`` if it cannot be read."""
    try:
        text = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                              check=True, capture_output=True, text=True, timeout=20).stdout
        capabilities = [tuple(int(part) for part in line.strip().split(".")) for line in text.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if not capabilities:
        return None
    major, minor = min(capabilities)
    return f"sm_{major}{minor}"


def _arch_number(arch: str) -> int | None:
    digits = arch.removeprefix("sm_")
    return int(digits) if digits.isdigit() else None


def cache_dir() -> pathlib.Path:
    """The default build directory: keyed by the sources and flags, not by the target architecture."""
    return pathlib.Path("~/.cache/diff_vbd/newton_mk").expanduser() / source_hash("", ())


def build_dir() -> pathlib.Path:
    override = os.environ.get(BUILD_VARIABLE)
    if override:
        return pathlib.Path(override).expanduser()
    return cache_dir()


def check(directory: pathlib.Path | None = None) -> dict:
    """The manifest of ``directory`` if it matches this process, else ``NewtonMkLibraryError``."""
    directory = build_dir() if directory is None else pathlib.Path(directory)
    how = f"Build them on a machine with nvcc: `{BUILD_COMMAND}` (set {BUILD_VARIABLE} to choose the directory)."
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        raise NewtonMkLibraryError(f"solver 'newton_mk': no CUDA libraries in {directory}. {how}")
    try:
        manifest = json.loads(manifest_path.read_text())
    except ValueError as error:
        raise NewtonMkLibraryError(f"solver 'newton_mk': {manifest_path} cannot be read ({error}). {how}") from None
    version, major = jaxlib_cuda()
    if major is None:
        raise NewtonMkLibraryError(
            "solver 'newton_mk': this environment has no JAX CUDA plugin (jax-cudaNN-plugin); "
            "the solver runs on a CUDA device only."
        )
    problems = []
    current = source_hash(manifest.get("arch", DEFAULT_ARCH), tuple(manifest.get("defines", ())))
    if manifest.get("source_hash") != current:
        problems.append(f"built from other sources (manifest {manifest.get('source_hash')}, current {current})")
    if manifest.get("jaxlib") != version:
        problems.append(f"built against jaxlib {manifest.get('jaxlib')}, running {version}")
    if manifest.get("cuda_major") != major:
        problems.append(f"built with CUDA {manifest.get('cuda_major')}, jaxlib uses CUDA {major}")
    built_for, device = _arch_number(manifest.get("arch", DEFAULT_ARCH)), device_arch()
    if built_for is not None and device is not None and _arch_number(device) < built_for:
        problems.append(f"built for {manifest.get('arch')}, this machine's GPU is {device}")
    missing = [name for name in LIBRARIES if not (directory / f"lib{name}.so").exists()]
    if missing:
        problems.append(f"missing {', '.join(f'lib{name}.so' for name in missing)}")
    if problems:
        raise NewtonMkLibraryError(
            f"solver 'newton_mk': the CUDA libraries in {directory} do not match this process: "
            f"{'; '.join(problems)}. {how}"
        )
    return manifest


_registered = set()
_checked = {}


def register(library: str, symbol: str, target: str) -> None:
    """Register FFI ``target`` (handler ``symbol`` of ``lib<library>.so``) with JAX, once."""
    if target in _registered:
        return
    import jax

    directory = build_dir()
    if directory not in _checked:
        _checked[directory] = check(directory)
    handle = ctypes.cdll.LoadLibrary(str(directory / f"lib{library}.so"))
    jax.ffi.register_ffi_target(target, jax.ffi.pycapsule(getattr(handle, symbol)), platform="CUDA")
    _registered.add(target)

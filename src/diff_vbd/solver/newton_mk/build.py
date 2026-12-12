"""Build the solver's CUDA libraries: ``python -m diff_vbd.solver.newton_mk.build``.

Compiles ``cuda/*.cu`` with nvcc against the FFI header of the installed jaxlib and writes
``manifest.json`` beside the libraries (source hash, flags, nvcc and CUDA version, jaxlib version,
and the SHA-256 of every library). The old manifest is removed before the first compile and the new
one appears only after the last, so an interrupted or failed build leaves a directory the loader refuses.
Refuses to build when nvcc's CUDA major differs from the one jaxlib's CUDA plugin was built for.

  --nvcc PATH      compiler (default: $NVCC, nvcc on PATH, /usr/local/cuda*/bin/nvcc; the first one whose
                   CUDA major matches the JAX plugin)
  --out DIR        output directory (default: $DIFF_VBD_NEWTON_MK_BUILD, else the cache directory)
  --arch sm_NN     target architecture (default: the least capable GPU nvidia-smi lists on this machine;
                   required when building on a machine without the GPU the libraries will run on)
  --define NAME    extra -D define, repeatable (NEWTON_MK_PHASES: per-phase clocks in the kernel's statistics)
"""

import argparse
import datetime
import glob
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

from diff_vbd.solver.newton_mk import library


def nvcc_version(nvcc: str) -> tuple[str, int]:
    text = subprocess.run([nvcc, "--version"], check=True, capture_output=True, text=True).stdout
    match = re.search(r"release (\d+)\.(\d+), V([\d.]+)", text)
    if not match:
        raise library.NewtonMkLibraryError(f"cannot read the version of {nvcc}")
    return match.group(3), int(match.group(1))


def find_nvcc(explicit: str | None, cuda_major: int) -> str:
    """``explicit`` if given; otherwise the first nvcc found whose CUDA major is ``cuda_major``."""
    if explicit:
        if not pathlib.Path(explicit).exists():
            raise library.NewtonMkLibraryError(f"no nvcc at {explicit}")
        return str(explicit)
    candidates = [os.environ.get("NVCC"), shutil.which("nvcc"),
                  *sorted(glob.glob("/usr/local/cuda*/bin/nvcc"), reverse=True)]
    seen = []
    for candidate in candidates:
        if not candidate or candidate in seen or not pathlib.Path(candidate).exists():
            continue
        seen.append(candidate)
        if nvcc_version(candidate)[1] == cuda_major:
            return str(candidate)
    found = ", ".join(f"{path} (CUDA {nvcc_version(path)[1]})" for path in seen) or "none"
    raise library.NewtonMkLibraryError(
        f"no nvcc for CUDA {cuda_major} (the JAX plugin's version) found; looked at: {found}. Pass --nvcc or set NVCC."
    )


def build(nvcc: str | None = None, out: str | None = None, arch: str | None = None,
          defines: tuple = ()) -> pathlib.Path:
    jaxlib, plugin_major = library.jaxlib_cuda()
    if plugin_major is None:
        raise library.NewtonMkLibraryError("no JAX CUDA plugin installed: nothing to build against")
    nvcc = find_nvcc(nvcc, plugin_major)
    version, cuda_major = nvcc_version(nvcc)
    if arch is None:
        arch = library.device_arch()
        if arch is None:
            raise library.NewtonMkLibraryError(
                "cannot read this machine's GPU architecture (nvidia-smi): pass --arch sm_NN for the GPU "
                "the libraries will run on (for example sm_89 for an RTX 4090)"
            )
    if plugin_major != cuda_major:
        raise library.NewtonMkLibraryError(
            f"{nvcc} is CUDA {cuda_major} but jaxlib {jaxlib} uses CUDA {plugin_major}: build with a "
            f"CUDA {plugin_major} toolkit"
        )
    from jax import ffi

    include = ffi.include_dir()
    digest = library.source_hash(arch, tuple(defines))
    if out:
        directory = pathlib.Path(out).expanduser()
    elif os.environ.get(library.BUILD_VARIABLE):
        directory = pathlib.Path(os.environ[library.BUILD_VARIABLE]).expanduser()
    elif defines:
        # The default directory is what the solver loads; a build with extra defines must not replace it.
        raise library.NewtonMkLibraryError(
            f"a build with --define needs its own directory: pass --out or set {library.BUILD_VARIABLE}")
    else:
        directory = library.cache_dir()
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    manifest_path.unlink(missing_ok=True)  # until this build finishes, the directory holds no valid build
    commands = {}
    for name, (source, fmad) in library.LIBRARIES.items():
        command = [nvcc, *library.COMMON_FLAGS, f"-fmad={'true' if fmad else 'false'}", f"-arch={arch}",
                   *[f"-D{define}" for define in defines], f"-I{include}",
                   str(library.SOURCES / source), "-o", str(directory / f"lib{name}.so")]
        print(" ".join(command), flush=True)
        subprocess.run(command, check=True)
        commands[name] = " ".join(command)
    manifest = dict(source_hash=digest, arch=arch, defines=list(defines), nvcc=version, cuda_major=cuda_major,
                    jaxlib=jaxlib, built=datetime.datetime.now().isoformat(timespec="seconds"), commands=commands,
                    libraries={name: library.file_hash(directory / f"lib{name}.so") for name in library.LIBRARIES})
    partial = directory / "manifest.json.partial"
    partial.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(partial, manifest_path)
    print(f"built {len(commands)} libraries in {directory} (sources {digest}, {arch}, nvcc {version}, jaxlib {jaxlib})")
    return directory


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the newton_mk CUDA libraries.")
    parser.add_argument("--nvcc")
    parser.add_argument("--out")
    parser.add_argument("--arch")
    parser.add_argument("--define", action="append", default=[])
    arguments = parser.parse_args(argv)
    try:
        build(arguments.nvcc, arguments.out, arguments.arch, tuple(arguments.define))
    except library.NewtonMkLibraryError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as error:
        print(f"error: the compiler failed ({error}); no manifest was written", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

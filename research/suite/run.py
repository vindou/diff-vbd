"""Launch suite experiments on the linbox hosts and bring the results back.

Runs on the laptop and does nothing heavy there: it shells out to ``ssh`` and ``rsync``.

    python research/suite/run.py preflight                 GPU memory and disk on every host
    python research/suite/run.py sync HOST                 copy the tree, build the environment
    python research/suite/run.py stage                     copy calibration checkpoints to where they run
    python research/suite/run.py launch NAME [--force]     preflight, sync, start detached
    python research/suite/run.py chain NAME [NAME ...]     the same for several, back to back
    python research/suite/run.py train NAME [NAME ...]     stage 2 trainings, side by side on one host
    python research/suite/run.py after RUNNING NAME [NAME ...]   queue behind a running experiment
    python research/suite/run.py status [NAME]             what is running; tail of a log
    python research/suite/run.py fetch NAME                results into research/results/NAME
    python research/suite/run.py list                      the experiments in manifest.py

The GPUs are shared with other users. ``launch`` refuses to start when the GPU has less
than ``--min-free-gb`` free or the disk less than ``--min-disk-gb``, and gives JAX only
part of what is free (``XLA_PYTHON_CLIENT_MEM_FRACTION``) instead of JAX's default of
three quarters of the whole card.
"""

from __future__ import annotations

import argparse
import pathlib
import shlex
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from research.suite import manifest  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
UV = "~/.local/bin/uv"
UV_RUN = f"{UV} run --locked --extra cuda --extra train --extra dev"
EXCLUDES = (
    ".git",
    ".venv",
    "external",
    "__pycache__",
    ".pytest_cache",
    "*.pdf",
    "research/results",
    "runs",
    ".DS_Store",
)


def ssh(host: str, command: str, *, check=True, capture=True, timeout=120) -> str:
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", manifest.HOSTS[host], command],
        capture_output=capture,
        text=True,
        timeout=timeout,
    )
    if check and result.returncode != 0:
        raise SystemExit(f"ssh {host} failed ({result.returncode}): {(result.stderr or '').strip()[:500]}")
    return (result.stdout or "").strip()


def expand(text: str, name: str) -> str:
    return text.replace("{runs}", manifest.REMOTE_RUNS).replace("{name}", name)


# ---- preflight -------------------------------------------------------------------------


def gpu_state(host: str) -> dict:
    out = ssh(
        host,
        "nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits; "
        "df -BG --output=avail ~ | tail -1",
    )
    lines = out.splitlines()
    used, total, utilization = (float(v) for v in lines[0].split(","))
    return dict(
        used_gb=used / 1024.0,
        total_gb=total / 1024.0,
        free_gb=(total - used) / 1024.0,
        utilization=utilization,
        disk_gb=float(lines[1].strip().rstrip("G")),
    )


def preflight(host: str, min_free_gb: float, min_disk_gb: float) -> tuple[bool, dict]:
    state = gpu_state(host)
    ok = state["free_gb"] >= min_free_gb and state["disk_gb"] >= min_disk_gb
    print(
        f"{host}: GPU {state['free_gb']:.1f} of {state['total_gb']:.1f} GB free, "
        f"{state['utilization']:.0f}% busy; disk {state['disk_gb']:.0f} GB free -> {'ok' if ok else 'NOT OK'}"
    )
    return ok, state


# ---- sync --------------------------------------------------------------------------------


def version() -> str:
    def git(*arguments):
        return subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    dirty = "dirty" if git("status", "--porcelain") else "clean"
    return f"{git('rev-parse', 'HEAD')} {dirty} synced {time.strftime('%Y-%m-%dT%H:%M:%S%z')}"


def sync(host: str, *, environment=True) -> None:
    ssh(host, f"mkdir -p {manifest.REMOTE_TREE} {manifest.REMOTE_RUNS}")
    (ROOT / "SUITE_VERSION").write_text(version() + "\n")
    try:
        command = ["rsync", "-az", "--delete"]
        for pattern in EXCLUDES:
            command += ["--exclude", pattern]
        command += [f"{ROOT}/", f"{manifest.HOSTS[host]}:{manifest.REMOTE_TREE}/"]
        subprocess.run(command, check=True)
    finally:
        (ROOT / "SUITE_VERSION").unlink()
    print(f"{host}: tree synced to {manifest.REMOTE_TREE}")
    if environment:
        # A no-op once the environment exists; the first time it links packages from uv's cache.
        out = ssh(
            host,
            f"cd {manifest.REMOTE_TREE} && {UV} sync --locked --extra cuda --extra train --extra dev 2>&1 | tail -2",
            timeout=1800,
        )
        print(f"{host}: environment ready ({out.splitlines()[-1] if out else 'no output'})")


# ---- stage: checkpoints for the calibration --------------------------------------------------


def stage() -> None:
    """Copy the calibration checkpoints to ``{runs}/checkpoints`` on the host that runs it.

    Checkpoints are about 400 kB each, so one that lives on another host is relayed
    through this machine.
    """
    target = manifest.EXPERIMENTS["calibration"]["host"]
    for run, (host, directory) in manifest.CHECKPOINT_RUNS.items():
        destination = f"{manifest.REMOTE_RUNS}/checkpoints/{run}"
        ssh(target, f"mkdir -p {destination}")
        names = [f"step_{step:07d}.eqx" for step in manifest.CALIBRATION_STEPS] + ["arguments.json"]
        if host == target:
            sources = " ".join(f"{directory}/{name}" for name in names)
            ssh(target, f"cp -u {sources} {destination}/")
        else:
            relay = ROOT / "research" / "results" / "_relay" / run
            relay.mkdir(parents=True, exist_ok=True)
            sources = [f"{manifest.HOSTS[host]}:{directory}/{name}" for name in names]
            subprocess.run(["rsync", "-az", *sources, f"{relay}/"], check=True)
            subprocess.run(
                ["rsync", "-az", f"{relay}/", f"{manifest.HOSTS[target]}:{destination}/"], check=True
            )
        print(f"{run}: staged on {target}")


# ---- launch ------------------------------------------------------------------------------


def _shell(name: str, fraction: float) -> str:
    """The remote shell line that runs one experiment and records its exit status."""
    experiment = manifest.EXPERIMENTS[name]
    out = experiment.get("out", f"{{runs}}/{name}")
    arguments = expand(experiment["args"], name)
    if out:
        arguments += f" --out {expand(out, name)}"
    log = f"{manifest.REMOTE_RUNS}/{name}.log"
    return (
        f"cd {manifest.REMOTE_TREE} && "
        f"XLA_PYTHON_CLIENT_MEM_FRACTION={fraction:.2f} "
        f"{UV_RUN} python -m research.suite.cli {experiment['command']} {arguments} "
        f"> {log} 2>&1; echo SUITE_EXIT $? >> {log}"
    )


def launch(names, *, force: bool, min_free_gb: float, min_disk_gb: float, fraction_of_free: float) -> None:
    """Start one experiment, or several on one host back to back, detached.

    A chain keeps going when a link fails: each experiment has its own log and exit
    status, and later links that need an earlier one's output fail on their own.
    """
    names = [names] if isinstance(names, str) else list(names)
    hosts = {manifest.EXPERIMENTS[name]["host"] for name in names}
    if len(hosts) != 1:
        raise SystemExit(f"a chain runs on one host; these span {sorted(hosts)}")
    host = hosts.pop()
    ok, state = preflight(host, min_free_gb, min_disk_gb)
    if not ok and not force:
        raise SystemExit("preflight failed; free the GPU or disk, or pass --force")

    running = ssh(host, "pgrep -af '[r]esearch.suite.cli' || true")
    for name in names:
        if f"suite/{name} " in running + " " and not force:
            raise SystemExit(f"{name} already appears to be running on {host}:\n{running}")

    sync(host)
    for name in names:
        for needed in manifest.EXPERIMENTS[name].get("needs", []):
            path = expand(needed, name)
            if ssh(host, f"test -e {path} && echo yes || echo no") != "yes":
                raise SystemExit(f"{host} is missing {path}; run `run.py stage` first")

    # Take a share of what is free now, never more than 90% of the card.
    fraction = min(0.9, fraction_of_free * state["free_gb"] / state["total_gb"])
    # Clear old exit markers so `wait` cannot return on a previous run's status.
    logs = " ".join(f"{manifest.REMOTE_RUNS}/{name}.log" for name in names)
    inner = "; ".join(_shell(name, fraction) for name in names)
    ssh(
        host,
        f"mkdir -p {manifest.REMOTE_RUNS}; rm -f {logs}; ( nohup sh -c {shlex.quote(inner)} > /dev/null 2>&1 & ) ; exit 0",
    )
    print(f"{' -> '.join(names)}: started on {host} with {fraction:.0%} of GPU memory; logs {manifest.REMOTE_RUNS}/<name>.log")


def after(previous: str, names, fraction: float) -> None:
    """Queue experiments on a host behind one already running there (no preflight)."""
    host = manifest.EXPERIMENTS[previous]["host"]
    if {manifest.EXPERIMENTS[name]["host"] for name in names} != {host}:
        raise SystemExit(f"queued experiments must run on {host}, where {previous} runs")
    sync(host, environment=False)
    logs = " ".join(f"{manifest.REMOTE_RUNS}/{name}.log" for name in names)
    waiting = f"until grep -qa SUITE_EXIT {manifest.REMOTE_RUNS}/{previous}.log; do sleep 30; done; "
    inner = waiting + "; ".join(_shell(name, fraction) for name in names)
    ssh(host, f"rm -f {logs}; ( nohup sh -c {shlex.quote(inner)} > /dev/null 2>&1 & ) ; exit 0")
    print(f"{' -> '.join(names)}: queued on {host} behind {previous}")


def train(names, *, force: bool, min_free_gb: float, min_disk_gb: float) -> None:
    """Start stage 2 trainings side by side, detached, under ``{runs}/stage2/NAME``.

    They do not preallocate GPU memory, so each takes only what it needs and the card
    stays usable by others.
    """
    host = manifest.TRAINING_HOST
    ok, _state = preflight(host, min_free_gb, min_disk_gb)
    if not ok and not force:
        raise SystemExit("preflight failed; free the GPU or disk, or pass --force")
    root = f"{manifest.REMOTE_RUNS}/stage2"
    running = ssh(host, "pgrep -af '[n]edo.train' || true")
    for name in names:
        if f"stage2/{name} " in running + " ":
            raise SystemExit(f"{name} is already training on {host}")
        if ssh(host, f"test -e {root}/{name} && echo yes || echo no") == "yes" and not force:
            raise SystemExit(f"{root}/{name} exists on {host}; pass --force to train over it")
    sync(host)
    ssh(host, f"mkdir -p {root}")
    for name in names:
        line = (
            f"cd {manifest.REMOTE_TREE} && XLA_PYTHON_CLIENT_PREALLOCATE=false "
            f"{UV_RUN} python -m diff_vbd.solver.nedo.train {manifest.TRAININGS[name]} --out {root}/{name} "
            f"> {root}/{name}.log 2>&1; echo SUITE_EXIT $? >> {root}/{name}.log"
        )
        ssh(host, f"( nohup sh -c {shlex.quote(line)} > /dev/null 2>&1 & ) ; exit 0")
        print(f"{name}: training on {host}; log {root}/{name}.log")


# ---- status and fetch ----------------------------------------------------------------------


def status(name: str | None, lines: int) -> None:
    hosts = [manifest.EXPERIMENTS[name]["host"]] if name else list(manifest.HOSTS)
    for host in hosts:
        preflight(host, 0.0, 0.0)
        running = ssh(host, "pgrep -af '[r]esearch.suite.cli' | cut -c1-220 || true", check=False)
        print(f"{host}: running:\n{running or '  nothing'}")
    if name:
        host = manifest.EXPERIMENTS[name]["host"]
        print(f"--- {name} log (last {lines} lines)")
        print(ssh(host, f"tail -n {lines} {manifest.REMOTE_RUNS}/{name}.log 2>/dev/null || echo 'no log yet'"))


def wait(name: str, poll: float, timeout: float) -> int:
    """Block until the experiment's log records its exit status; return it."""
    host = manifest.EXPERIMENTS[name]["host"]
    deadline = time.time() + timeout
    while time.time() < deadline:
        out = ssh(host, f"grep -a SUITE_EXIT {manifest.REMOTE_RUNS}/{name}.log 2>/dev/null | tail -1 || true", check=False)
        if out.startswith("SUITE_EXIT"):
            return int(out.split()[1])
        time.sleep(poll)
    raise SystemExit(f"{name} did not finish within {timeout:.0f}s")


def fetch(name: str, *, everything: bool) -> pathlib.Path:
    experiment = manifest.EXPERIMENTS[name]
    host = experiment["host"]
    destination = ROOT / "research" / "results" / name
    destination.mkdir(parents=True, exist_ok=True)
    source = expand(experiment.get("out") or f"{{runs}}/{name}", name)
    command = ["rsync", "-az"]
    if not everything:
        command += ["--exclude", "*.npz"]  # reference trajectories stay on the host
    command += [f"{manifest.HOSTS[host]}:{source}/", f"{destination}/"]
    subprocess.run(command, check=False)
    subprocess.run(
        ["rsync", "-az", f"{manifest.HOSTS[host]}:{manifest.REMOTE_RUNS}/{name}.log", f"{destination}/run.log"],
        check=False,
    )
    print(f"{name}: fetched into {destination}")
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    check = commands.add_parser("preflight")
    check.add_argument("hosts", nargs="*", default=list(manifest.HOSTS))
    syncer = commands.add_parser("sync")
    syncer.add_argument("host", choices=list(manifest.HOSTS))
    commands.add_parser("stage")
    launcher = commands.add_parser("launch")
    launcher.add_argument("name", choices=list(manifest.EXPERIMENTS))
    launcher.add_argument("--force", action="store_true")
    launcher.add_argument("--wait", action="store_true", help="Block until it finishes, then fetch.")
    for command in (check, launcher):
        command.add_argument("--min-free-gb", type=float, default=6.0)
        command.add_argument("--min-disk-gb", type=float, default=20.0)
    launcher.add_argument("--fraction-of-free", type=float, default=0.8)
    chainer = commands.add_parser("chain", help="Run a named chain, or several experiments on one host, in order.")
    chainer.add_argument("names", nargs="+", help="A name from manifest.CHAINS, or experiment names.")
    chainer.add_argument("--force", action="store_true")
    chainer.add_argument("--min-free-gb", type=float, default=6.0)
    chainer.add_argument("--min-disk-gb", type=float, default=20.0)
    chainer.add_argument("--fraction-of-free", type=float, default=0.8)
    trainer = commands.add_parser("train", help="Start stage 2 trainings from manifest.TRAININGS.")
    trainer.add_argument("names", nargs="+", choices=list(manifest.TRAININGS))
    trainer.add_argument("--force", action="store_true")
    trainer.add_argument("--min-free-gb", type=float, default=12.0)
    trainer.add_argument("--min-disk-gb", type=float, default=20.0)
    queuer = commands.add_parser("after", help="Queue experiments behind a running one on the same host.")
    queuer.add_argument("previous", choices=list(manifest.EXPERIMENTS))
    queuer.add_argument("names", nargs="+", choices=list(manifest.EXPERIMENTS))
    queuer.add_argument("--fraction", type=float, default=0.28, help="Share of GPU memory for each.")
    reporter = commands.add_parser("status")
    reporter.add_argument("name", nargs="?", choices=list(manifest.EXPERIMENTS))
    reporter.add_argument("--lines", type=int, default=15)
    waiter = commands.add_parser("wait")
    waiter.add_argument("name", choices=list(manifest.EXPERIMENTS))
    waiter.add_argument("--poll", type=float, default=30.0)
    waiter.add_argument("--timeout", type=float, default=6 * 3600.0)
    fetcher = commands.add_parser("fetch")
    fetcher.add_argument("name", choices=list(manifest.EXPERIMENTS))
    fetcher.add_argument("--all", action="store_true", help="Include reference trajectories (.npz).")
    arguments = parser.parse_args(argv)

    if arguments.command == "list":
        for name, experiment in manifest.EXPERIMENTS.items():
            print(f"{name:18s} {experiment['host']:9s} {experiment['about']}")
    elif arguments.command == "preflight":
        results = [preflight(host, arguments.min_free_gb, arguments.min_disk_gb)[0] for host in arguments.hosts]
        sys.exit(0 if all(results) else 1)
    elif arguments.command == "sync":
        sync(arguments.host)
    elif arguments.command == "stage":
        stage()
    elif arguments.command == "launch":
        launch(
            arguments.name,
            force=arguments.force,
            min_free_gb=arguments.min_free_gb,
            min_disk_gb=arguments.min_disk_gb,
            fraction_of_free=arguments.fraction_of_free,
        )
        if arguments.wait:
            code = wait(arguments.name, 30.0, 6 * 3600.0)
            fetch(arguments.name, everything=False)
            print(f"{arguments.name}: exit status {code}")
            sys.exit(code)
    elif arguments.command == "chain":
        names = []
        for name in arguments.names:
            names += manifest.CHAINS.get(name, [name])
        unknown = [name for name in names if name not in manifest.EXPERIMENTS]
        if unknown:
            raise SystemExit(f"unknown experiments: {unknown}")
        launch(
            names,
            force=arguments.force,
            min_free_gb=arguments.min_free_gb,
            min_disk_gb=arguments.min_disk_gb,
            fraction_of_free=arguments.fraction_of_free,
        )
    elif arguments.command == "train":
        train(arguments.names, force=arguments.force, min_free_gb=arguments.min_free_gb, min_disk_gb=arguments.min_disk_gb)
    elif arguments.command == "after":
        after(arguments.previous, arguments.names, arguments.fraction)
    elif arguments.command == "status":
        status(arguments.name, arguments.lines)
    elif arguments.command == "wait":
        sys.exit(wait(arguments.name, arguments.poll, arguments.timeout))
    elif arguments.command == "fetch":
        fetch(arguments.name, everything=arguments.all)


if __name__ == "__main__":
    main()

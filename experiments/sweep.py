"""Seeded sweeps: one Hydra multirun per run, parallelized with the joblib launcher.

A sweep is a flat mapping of runs keyed by name::

    runs:
      pen: {config: pen.yaml, label: Penalty, sweep: {method.rho: [0.01, 0.1, 1]}}
      nsv: {config: nsv.yaml, label: NSV, sweep: {+geometry: [sigma_inf, sigma_1], method.rho: [1, 10]}}
    seeds: [47, 48]

Each sweep entry is an override swept by the multirun; named variants that set several values at
once are config groups next to the run configs (``+geometry=sigma_1``).
Child runs land in ``jobs/<key>/<override_dirname>/seed_<n>/``, named by the run script's
``hydra.sweep.subdir``.
A sweep resumes with ``experiment.py --resume <output dir>`` (see :func:`resume_argv`); sweeps launched
separately, for example over further seeds, are read together with :func:`merge`.
Its run configs and search path are copied to ``configs/`` at the first launch, and every launch and
:func:`compose_run` reads them from there, so a sweep's runs keep the configs they started with.
"""

import argparse
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml
from hydra.core.override_parser.overrides_parser import OverridesParser

log = logging.getLogger(__name__)


def resume_argv(argv: list[str]) -> list[str]:
    """Translate ``--resume <output dir>`` into Hydra arguments that recompose that sweep from its saved
    ``.hydra/config.yaml`` into the same directory; other arguments are kept as overrides.

    The multirun expands the full grid again, so the children land in their previous directories.
    Sets ``SWEEP_SKIP_FINISHED`` in the environment, which the children inherit, so that the run script
    skips the children that finished without the flag entering any config. Hydra rewrites the sweep's
    ``.hydra`` with the resumed configuration, so a later resume starts from it.
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--resume", type=Path)
    args, rest = parser.parse_known_args(argv[1:])
    if args.resume is None:
        return argv
    output_dir = args.resume.resolve()
    os.environ["SWEEP_SKIP_FINISHED"] = "1"
    hydra_args = ["--config-path", str(output_dir / ".hydra"), "--config-name", "config", f"hydra.run.dir={output_dir}"]
    return [argv[0], *hydra_args, *rest]


def launch(script: Path, config_dir: Path, search_path: list[Path], runs: dict, seed_sweep: str, overrides: list[str], output_dir: Path, n_jobs: int) -> None:
    """Run one multirun of ``script`` per run with ``n_jobs`` single threaded joblib workers.

    ``config`` entries of ``runs`` are run configs in ``config_dir``, the primary config path;
    ``search_path`` holds the directories of the configs their defaults draw on. Both are copied to
    ``output_dir/configs`` at the first launch; the children read them from that copy.
    ``seed_sweep`` sweeps the seeds in the experiment's layout; ``overrides`` apply to every run.
    """
    configs = output_dir / "configs"
    if not configs.exists():
        shutil.copytree(config_dir, configs / "run")
        for i, directory in enumerate(search_path):
            shutil.copytree(directory, configs / f"search_{i}")
    env = os.environ | {"OMP_NUM_THREADS": "1"}
    for key, run in runs.items():
        sweep = [f"{path}={','.join('null' if v is None else str(v) for v in values)}" for path, values in run.get("sweep", {}).items()]
        log.info("Multirun %s", key)
        subprocess.run(
            [
                sys.executable, str(script),
                "--config-path", str(configs / "run"), "--config-name", Path(run["config"]).stem,
                "--multirun",
                _search_path(configs),
                *sweep, seed_sweep, *overrides,
                "hydra/launcher=joblib", f"hydra.launcher.n_jobs={n_jobs}",
                f"hydra.sweep.dir={output_dir / 'jobs' / key}",
            ],
            env=env,
            check=True,
        )


def _search_path(configs: Path) -> str:
    return f"hydra.searchpath=[{','.join(f'file://{d}' for d in sorted(configs.glob('search_*')))}]"


def compose_run(script: Path, output_dir: Path, key: str, overrides: list[str]) -> str:
    """The config of run ``key`` of a sweep with ``overrides``, as YAML, composed by ``script`` from the
    sweep's copy of its configs.

    A subprocess, because callers run inside a Hydra app, which cannot initialize Hydra a second time.
    """
    sweep = yaml.safe_load((output_dir / ".hydra" / "config.yaml").read_text())
    configs = output_dir / "configs"
    command = [
        sys.executable, str(script),
        "--config-path", str(configs / "run"), "--config-name", Path(sweep["runs"][key]["config"]).stem,
        _search_path(configs), *overrides, "--cfg", "job",
    ]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def collect(output_dir: Path) -> pd.DataFrame:
    """One row per child run: ``key``, ``seed``, ``run_dir`` and the value of every other override,
    keyed by its path (``method.rho``) or config group (``geometry``)."""
    parser = OverridesParser.create()
    rows = []
    for metrics in sorted(Path(output_dir).glob("jobs/*/**/seed_*/metrics.csv")):
        run_dir = metrics.parent
        row = {"key": run_dir.relative_to(output_dir).parts[1], "seed": int(run_dir.name.removeprefix("seed_")), "run_dir": run_dir}
        for override in parser.parse_overrides(yaml.safe_load((run_dir / ".hydra" / "overrides.yaml").read_text())):
            if override.key_or_group != "seed":
                row[override.key_or_group] = override.value()
        rows.append(row)
    return pd.DataFrame(rows)


def merge(output_dirs: list[Path]) -> pd.DataFrame:
    """:func:`collect` over several separately launched sweeps, as one frame with a column ``setting``.

    The setting of a run is its folder below ``jobs/`` without the seed folder, i.e. its key and its
    overrides; a setting and seed present in two sweeps raises. Runs of one setting must have the same
    saved config up to ``seed``, so that seeds launched separately are known to follow one protocol.
    """
    runs = pd.concat(
        [collect(d).assign(setting=lambda f, d=d: [str(r.relative_to(d / "jobs").parent) for r in f["run_dir"]]) for d in output_dirs],
        ignore_index=True,
    )
    runs.set_index(["setting", "seed"], verify_integrity=True)  # raises if a setting and seed appear twice
    for setting, group in runs.groupby("setting", sort=False):
        configs = [yaml.safe_load((d / ".hydra" / "config.yaml").read_text()) for d in group["run_dir"]]
        for config in configs:
            del config["seed"]
        if any(config != configs[0] for config in configs):
            raise ValueError(f"runs {list(group['run_dir'])} of {setting} differ in more than their seed")
    return runs


def endpoints(output_dir: Path) -> pd.DataFrame:
    """:func:`collect` joined with the last row of every child's ``metrics.csv``."""
    runs = collect(output_dir)
    last = pd.DataFrame([pd.read_csv(d / "metrics.csv").iloc[-1] for d in runs["run_dir"]])
    return pd.concat([runs, last.reset_index(drop=True)], axis=1)

"""Run and fingerprint the DynaTrust working experiment pipeline."""
import argparse
from datetime import datetime, timezone
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import subprocess
import sys

from audit_oulad import TABLE_KEYS
from audit_splits import LANDMARKS, SEEDS

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "xgboost", "lightgbm", "torch")


def fingerprint(path):
    with path.open("rb") as file:
        return dict(bytes=path.stat().st_size, sha256=file_digest(file, "sha256").hexdigest())


def files_under(root, exclude=()):
    return {
        path.relative_to(root).as_posix(): fingerprint(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts and path.name not in exclude
    }


def environment():
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return dict(python=sys.version.split()[0], packages=packages)


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def commands(config, data, output, through):
    if tuple(config["landmarks"]) != LANDMARKS or tuple(config["seeds"]) != SEEDS:
        raise ValueError("Configuration disagrees with shared source constants")
    ids = [item["id"] for item in config["steps"]]
    if len(set(ids)) != len(ids) or (through is not None and through not in ids):
        raise ValueError(f"Invalid step selection. Available steps: {', '.join(ids)}")
    limit = len(ids) if through is None else ids.index(through) + 1
    for step in config["steps"][:limit]:
        source = ROOT / "src" / step["script"]
        if not source.is_file():
            raise ValueError(f"Missing pipeline script: {source}")
        args = [item.format(data=data, output=output) for item in step["args"]]
        yield step["id"], [sys.executable, "-B", str(source), *args]


def run(data, output, config_path, through, dry):
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    tasks = list(commands(config, data, output, through))
    if dry:
        for name, command in tasks:
            print(f"{name}: {subprocess.list2cmdline(command)}")
        return
    # Require a new destination to avoid mixing results from different runs.
    output.mkdir(parents=True, exist_ok=False)
    run_log = dict(
        status="running", created_utc=datetime.now(timezone.utc).isoformat(),
        configuration=config, environment=environment(),
        inputs={f"{table}.csv": fingerprint(data / f"{table}.csv") for table in TABLE_KEYS},
        scripts=files_under(ROOT / "src"), steps=[],
    )
    record = output / "run_manifest.json"
    dump(record, run_log)
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2")
    for name, command in tasks:
        print(f"Running {name}", flush=True)
        entry = dict(id=name, status="running", command=command)
        run_log["steps"].append(entry)
        dump(record, run_log)
        completed = subprocess.run(command, cwd=ROOT, env=env, check=False)
        entry["exit_code"] = completed.returncode
        entry["status"] = "complete" if completed.returncode == 0 else "failed"
        if completed.returncode:
            run_log["status"] = "failed"
            dump(record, run_log)
            raise SystemExit(completed.returncode)
        dump(record, run_log)
    run_log["status"] = "complete"
    run_log["outputs"] = files_under(output, exclude=("run_manifest.json",))
    dump(record, run_log)


def snapshot(data, results, destination):
    dump(destination, dict(
        status="exploratory_archive_snapshot",
        inputs={f"{table}.csv": fingerprint(data / f"{table}.csv") for table in TABLE_KEYS},
        configuration=fingerprint(ROOT / "experiment_config.json"),
        scripts=files_under(ROOT / "src"),
        outputs=files_under(results, exclude=("synthetic_tests.txt", "results_snapshot.json")),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="action", required=True)
    runner = command.add_parser("run")
    runner.add_argument("data", type=Path)
    runner.add_argument("output", type=Path)
    runner.add_argument("--config", type=Path, default=ROOT / "experiment_config.json")
    runner.add_argument("--through")
    runner.add_argument("--dry-run", action="store_true")
    archive = command.add_parser("snapshot")
    archive.add_argument("data", type=Path)
    archive.add_argument("results", type=Path)
    archive.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        run(args.data.resolve(), args.output.resolve(), args.config.resolve(), args.through, args.dry_run)
    else:
        snapshot(args.data.resolve(), args.results.resolve(), args.destination.resolve())


"""Regenerate the references the golden and wrapper tests compare with.

    python -B tests/make_reference.py exact          tiny runs at the test seed (~3 min)
    python -B tests/make_reference.py tasks          wrapper task lists (~2 min)
    python -B tests/make_reference.py stat [--seeds-vmc 40] [--seeds-dmc 24] [--workers 4]
                                                     many-seed spreads (~20 min on 4
                                                     workers, below-normal priority)
    python -B tests/make_reference.py all            all three

Only regenerate from an engine you trust: the references define "unchanged".
Each section records the commit it was made at and the environment. Writes
tests/reference/golden.json and tests/reference/tasks.json and nothing else.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import tempfile
import time

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(TESTS_DIR)
sys.path[:0] = [PROJECT_DIR, TESTS_DIR]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402

import adapter as A  # noqa: E402
import qmc.sweep as sweeps  # noqa: E402
from test_golden import EXACT_ENGINE, environment  # noqa: E402

REF_DIR = os.path.join(TESTS_DIR, "reference")
GOLDEN = os.path.join(REF_DIR, "golden.json")
TASKS = os.path.join(REF_DIR, "tasks.json")
STAT_SEED0 = 1000        # reference seeds STAT_SEED0, STAT_SEED0 + 1, ...; the test uses 1


def provenance():
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=PROJECT_DIR, capture_output=True,
                                  text=True, check=True).stdout.strip()
        except Exception:
            return None
    # tracked modules edited since the commit (the tests themselves may be untracked)
    dirty = git("status", "--porcelain", "--untracked-files=no", "--", "qmc_*.py", "qmc")
    return dict(commit=git("rev-parse", "HEAD"), modules_modified=bool(dirty), engine=EXACT_ENGINE,
                date=datetime.datetime.now().isoformat(timespec="seconds"), **environment())


def _load(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def _save(path, data):
    os.makedirs(REF_DIR, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def make_exact():
    ref = _load(GOLDEN)
    ref["exact"], ref["exact_env"], ref["exact_made"] = {}, environment(), provenance()
    for name in A.GOLDEN_CASES:
        t = time.time()
        r = A.run_golden_case(name)
        ref["exact"][name] = dict(fields={k: A._plain(r[k]) for k in A.GOLDEN_EXACT_FIELDS
                                          if k in r and r[k] is not None})
        print(f"  exact {name:24s} {time.time() - t:6.1f}s", flush=True)
        _save(GOLDEN, ref)


def make_tasks():
    out = dict(made=provenance(), wrappers={})
    with tempfile.TemporaryDirectory() as tmp:
        for name in A.WRAPPER_CALLS:
            t = time.time()
            out["wrappers"][name] = A.wrapper_tasks(name, os.path.join(tmp, name + ".json"))
            print(f"  tasks {name:34s} {len(out['wrappers'][name]):4d}  {time.time() - t:5.1f}s",
                  flush=True)
    _save(TASKS, out)


def make_stat(seeds_vmc, seeds_dmc, workers):
    """Every (case, seed) as one sweep on a worker pool, at the sweeps' own
    below-normal priority; the parent folds each record into the reference
    as it arrives."""
    ref = _load(GOLDEN)
    ref["stat_made"] = provenance()
    ref["stat_made"].update(seeds_vmc=seeds_vmc, seeds_dmc=seeds_dmc, seed0=STAT_SEED0)
    values = {name: [] for name in A.GOLDEN_CASES}
    structure, failures = {}, {name: 0 for name in A.GOLDEN_CASES}
    tasks = []
    for name, (_, method, _) in A.GOLDEN_CASES.items():
        n = seeds_vmc if method == "vmc" else seeds_dmc
        for k in range(n):
            seed = STAT_SEED0 + k
            tasks.append(sweeps.SweepTask(
                A.run_golden_case, dict(name=name, seed=seed), key=(name, seed),
                cost_hint=sweeps.cost_hint(method, 14),
                on_result=lambda r, name=name: fold(name, r),
                on_skip=lambda e, name=name: failures.__setitem__(name, failures[name] + 1)))

    def fold(name, r):
        method = A.GOLDEN_CASES[name][1]
        values[name].append({k: r[k] for k in A.GOLDEN_STAT_FIELDS[method]})
        structure[name] = {k: A._plain(r[k]) for k in A.GOLDEN_STRUCTURE_FIELDS if k in r}

    def save():
        stat = {}
        for name, vals in values.items():
            if len(vals) < 2:
                continue
            fields = {}
            for k in vals[0]:
                x = np.array([v[k] for v in vals], dtype=float)
                fields[k] = dict(mean=float(x.mean()), std=float(x.std(ddof=1)),
                                 min=float(x.min()), max=float(x.max()), n=int(len(x)))
            stat[name] = dict(structure=structure[name], fields=fields, failures=failures[name])
        ref["stat"] = stat
        _save(GOLDEN, ref)
        done = sum(len(v) for v in values.values())
        print(f"  stat: {done}/{len(tasks)} runs", flush=True)

    print(f"  stat: {len(tasks)} runs on {workers} workers", flush=True)
    sweeps.run_sweep_tasks(tasks, [], save, parallel=workers, verbose=False)
    save()


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("what", choices=("exact", "tasks", "stat", "all"))
    p.add_argument("--seeds-vmc", type=int, default=40)
    p.add_argument("--seeds-dmc", type=int, default=24)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    os.chdir(tempfile.gettempdir())       # nothing lands in the project by accident
    if a.what in ("exact", "all"):
        make_exact()
    if a.what in ("tasks", "all"):
        make_tasks()
    if a.what in ("stat", "all"):
        make_stat(a.seeds_vmc, a.seeds_dmc, a.workers)


if __name__ == "__main__":
    main(sys.argv[1:])

"""Shared test setup.

Runs before any engine import: one BLAS thread (so fixed-seed runs repeat bit
for bit), a headless matplotlib backend, and no bytecode. Every test runs in
its own temporary directory, plt.show is a no-op, and a session guard fails
the run if the project's own file listing changed, so a driver that writes
beside the modules cannot pass silently.
"""
import os
import sys

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(TESTS_DIR)
for _p in (PROJECT_DIR, TESTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

# directories whose listing the suite must leave unchanged
GUARDED_DIRS = ("", "data", "docs", "plots", "tests")
PACKAGE_DIR = "qmc"     # guarded with every directory below it
IGNORED_NAMES = {"__pycache__", ".pytest_cache", ".claude", ".git"}   # .claude: the app's worktrees


def _guarded_dirs():
    out = list(GUARDED_DIRS)
    for d, subs, _ in os.walk(os.path.join(PROJECT_DIR, PACKAGE_DIR)):
        subs[:] = sorted(s for s in subs if s not in IGNORED_NAMES)
        out.append(os.path.relpath(d, PROJECT_DIR))
    return out


def _listing():
    """name -> (size, mtime) of every entry in the guarded directories, so a
    rewritten cache counts as a change, not only a new file."""
    out = {}
    for sub in _guarded_dirs():
        d = os.path.join(PROJECT_DIR, sub)
        if os.path.isdir(d):
            entries = {}
            for n in os.listdir(d):
                if n in IGNORED_NAMES:
                    continue
                st = os.stat(os.path.join(d, n))
                entries[n] = (st.st_size, st.st_mtime_ns) if os.path.isfile(
                    os.path.join(d, n)) else None
            out[sub] = entries
    return out


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", help="also run tests marked slow")
    parser.addoption("--runexamples", action="store_true",
                     help="also run the worked examples (tests marked examples)")
    parser.addoption("--golden", choices=("exact", "stat"), default="exact",
                     help="golden comparison: 'exact' (same values to roundoff; the "
                          "default while the engine's arithmetic is unchanged) or 'stat' "
                          "(within the many-seed spread, for an engine that changes the "
                          "random streams)")


def pytest_configure(config):
    config._project_listing = _listing()


def pytest_collection_modifyitems(config, items):
    skips = {
        "slow": (config.getoption("--runslow"), "slow: pass --runslow"),
        "examples": (config.getoption("--runexamples"), "example: pass --runexamples"),
    }
    for item in items:
        for mark, (enabled, why) in skips.items():
            if mark in item.keywords and not enabled:
                item.add_marker(pytest.mark.skip(reason=why))


def pytest_sessionfinish(session, exitstatus):
    before = getattr(session.config, "_project_listing", None)
    if before is None:
        return
    after = _listing()
    changes = []
    for sub in sorted(set(before) | set(after)):
        b, a = before.get(sub, {}), after.get(sub, {})
        where = sub or "."
        changes += [f"  added    {where}/{n}" for n in sorted(set(a) - set(b))]
        changes += [f"  removed  {where}/{n}" for n in sorted(set(b) - set(a))]
        changes += [f"  modified {where}/{n}" for n in sorted(set(a) & set(b)) if a[n] != b[n]]
    if changes:
        tr = session.config.pluginmanager.get_plugin("terminalreporter")
        msg = "the test run changed the project's file listing:\n" + "\n".join(changes)
        if tr is not None:
            tr.write_sep("=", "PROJECT TREE CHANGED", red=True)
            tr.write_line(msg)
        else:
            print(msg)
        session.exitstatus = 1


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    """Each test in its own empty working directory, figures never shown."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    yield
    plt.close("all")


@pytest.fixture
def golden_mode(request):
    return request.config.getoption("--golden")

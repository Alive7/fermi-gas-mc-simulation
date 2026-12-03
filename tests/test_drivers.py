"""The drivers as a user calls them: the four general sweep-and-plot drivers
end to end on tiny runs, their shared interface, the figure wrappers' task
lists (what each would run, captured without running it), and every plot
function headless."""
import inspect
import json
import os
import pickle

import matplotlib.pyplot as plt
import pytest

import adapter as A
import qmc_balanced_fermi_gas as bal
import qmc_polarized_fermi_gas as core
import qmc_polarized_quasi2d_fermi_gas as slab

GENERAL = {
    "polarized": core.sweep_and_plot_polarized,
    "slab": slab.sweep_and_plot_q2d,
    "balanced": bal.sweep_and_plot_balanced,
    "bcs": bal.sweep_and_plot_bcs,
}
SHARED_ARGS = ("methods", "save_path", "vmc_kwargs", "dmc_kwargs", "dmc_pp_kwargs", "parallel",
               "seed_base", "verbose", "plot", "plot_path", "show", "title", "xlim", "ylim",
               "theory")
TASKS_REF = os.path.join(os.path.dirname(__file__), "reference", "tasks.json")


# ---- interface -----------------------------------------------------------------

@pytest.mark.parametrize("gas", list(GENERAL))
def test_general_drivers_share_one_interface(gas):
    params = inspect.signature(GENERAL[gas]).parameters
    missing = [a for a in SHARED_ARGS if a not in params]
    assert not missing, f"{gas}: missing {missing}"
    assert params["plot_path"].default is None


def test_no_figure_is_saved_by_default():
    """Every figure argument defaults to None: shown, never written."""
    fns = [core.plot_figure1, core.plot_figure4, bal.plot_figure3, bal.plot_bcs, bal.plot_eos_bcs,
           bal.plot_pairing_function, slab.plot_gamma_q2d, slab.plot_alpha_q2d,
           *GENERAL.values(), *(fn for fn, _ in [(core.reproduce_bertaina_figure1, 0),
                                                 (bal.reproduce_bertaina_figure3, 0),
                                                 (bal.reproduce_gc10_figure3, 0),
                                                 (slab.crossover_q2d, 0)])]
    for fn in fns:
        params = inspect.signature(fn).parameters
        for name in ("plot_path",) if "plot_path" in params else ("save_path",):
            assert params[name].default is None, f"{fn.__name__}({name}=...)"


# ---- the general drivers end to end ----------------------------------------------

def _end_to_end(tmp_path, call):
    path = str(tmp_path / "cache.json")
    df = call(path)
    assert len(df) >= 1 and df["err"].gt(0).all()
    assert plt.get_fignums(), "no figure drawn"
    assert os.listdir(tmp_path) == ["cache.json"], "something besides the cache was written"
    return df


def test_polarized_general_driver(tmp_path):
    _end_to_end(tmp_path, lambda p: core.sweep_and_plot_polarized(
        [0.3], potentials=("HS",), methods=("vmc",), N_vmc=7, vmc_kwargs=A.QUICK_VMC,
        save_path=p, parallel=False, verbose=False, show=False))


def test_slab_general_driver(tmp_path):
    df = _end_to_end(tmp_path, lambda p: slab.sweep_and_plot_q2d(
        [0.1], [1.0], x="gamma", potentials=("HS",), methods=("vmc",), vmc_kwargs=A.QUICK_VMC,
        save_path=p, parallel=False, verbose=False, show=False))
    assert df["gamma"].tolist() == [1.0]


def test_balanced_general_driver(tmp_path):
    _end_to_end(tmp_path, lambda p: bal.sweep_and_plot_balanced(
        [0.5], include_same_species_options=(True,), methods=("vmc",), N_vmc=7,
        vmc_kwargs=A.QUICK_VMC_BAL, save_path=p, parallel=False, verbose=False, show=False))


def test_bcs_general_driver(tmp_path):
    _end_to_end(tmp_path, lambda p: bal.sweep_and_plot_bcs(
        [-5.0], models=("neutron",), methods=("vmc",), N_up=7, vmc_kwargs=A.QUICK_VMC_BCS,
        save_path=p, parallel=False, verbose=False, show=False))


def test_method_plan(tmp_path):
    """methods={method: couplings} runs each method at its own couplings."""
    with A.SweepTaskLog() as log:
        core.sweep_and_plot_polarized([0.1, 0.3], potentials=("HS", "SS12"),
                                      methods={"vmc": [0.1, 0.3], "dmc_pp": [0.3]},
                                      save_path=str(tmp_path / "c.json"), parallel=False,
                                      verbose=False, plot=False)
    runs = sorted((t.kwargs["potential"], float(t.kwargs["alpha"]), t.key[-1]) for t in log.tasks)
    assert runs == sorted([(p, a, "vmc") for p in ("HS", "SS12") for a in (0.1, 0.3)]
                          + [(p, 0.3, "dmc_pp") for p in ("HS", "SS12")])
    assert all(t.kwargs.get("pair_propagator") for t in log.tasks if t.key[-1] == "dmc_pp")


# ---- the figure wrappers ---------------------------------------------------------

WRAPPERS = [pytest.param(n, marks=[pytest.mark.slow] if slow else [])
            for n, (_, slow) in A.WRAPPER_CALLS.items()]


@pytest.mark.parametrize("name", WRAPPERS)
def test_wrapper_task_list(name, tmp_path):
    """What each figure wrapper would run on an empty cache: well-formed tasks
    that a worker process can receive, one per (point, method), seeded by the
    point; and, once reference/tasks.json exists, exactly the recorded list."""
    path = str(tmp_path / "cache.json")
    with A.SweepTaskLog() as log:
        A.WRAPPER_CALLS[name][0](path)
    tasks = log.tasks
    assert tasks and not os.path.exists(path)
    keys = [t.key for t in tasks]
    assert len(set(map(repr, keys))) == len(keys)
    for t in tasks:
        pickle.dumps((t.fn, t.kwargs))
        json.dumps(A._plain(t.kwargs))
    summaries = log.summaries()
    if not os.path.exists(TASKS_REF):
        pytest.skip("no reference/tasks.json yet (python tests/make_reference.py tasks)")
    ref = json.load(open(TASKS_REF))["wrappers"]
    assert name in ref, f"{name} has no recorded task list"
    assert summaries == ref[name]


# ---- plot functions --------------------------------------------------------------

@pytest.fixture(scope="module")
def frames():
    r = {n: A.golden_record(n) for n, (_, _, slow) in A.GOLDEN_CASES.items() if not slow}
    return dict(
        polarized=core.records_to_dataframe([r["polarized_vmc_SS12"], r["polarized_vmc_HS"]]),
        slab=slab.records_to_dataframe_q2d([r["slab_vmc_HS"]]),
        balanced=bal.records_to_dataframe_balanced([r["balanced_vmc_intra"]]),
        bcs=bal.records_to_dataframe_bcs([r["bcs_vmc_neutron"]]),
        bcs_records=[r["bcs_vmc_neutron"]])


def _plots(f):
    return {
        "plot_figure1": lambda **k: core.plot_figure1(f["polarized"], potentials=("HS", "SS12"),
                                                      methods=("vmc",), **k),
        "plot_figure4": lambda **k: core.plot_figure4(**k),
        "plot_figure3": lambda **k: bal.plot_figure3([f["balanced"]], methods=("vmc",), **k),
        "plot_bcs": lambda **k: bal.plot_bcs(f["bcs"], models=("neutron",), methods=("vmc",), **k),
        "plot_eos_bcs": lambda **k: bal.plot_eos_bcs(f["bcs"], model="neutron", methods=("vmc",),
                                                     **k),
        "plot_pairing_function": lambda **k: bal.plot_pairing_function(f["bcs_records"], **k),
        "plot_gamma_q2d": lambda **k: slab.plot_gamma_q2d(f["slab"], 0.1, potentials=("HS",),
                                                          methods=("vmc",), **k),
        "plot_alpha_q2d": lambda **k: slab.plot_alpha_q2d(f["slab"], 1.0, potentials=("HS",),
                                                          methods=("vmc",), **k),
    }


PLOTS = list(_plots({}).keys())


@pytest.mark.parametrize("name", PLOTS)
def test_plot_functions(name, frames, tmp_path):
    """Each plot draws headless and writes nothing; given save_path, it writes
    that file and nothing else."""
    plot = _plots(frames)[name]
    plot(show=False)
    assert plt.get_fignums()
    assert os.listdir(tmp_path) == []
    plt.close("all")
    target = tmp_path / f"{name}.png"
    plot(show=False, save_path=str(target))
    assert os.listdir(tmp_path) == [target.name] and target.stat().st_size > 0

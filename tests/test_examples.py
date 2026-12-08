"""Every public driver and option of the four gases, called as a user would
at tiny settings (N = 7 per species, short runs), each checking what the call
should give; and each use-case example of qmc/examples.py, run as a smoke
test. About three quarters of an hour in all; run with --runexamples.
Figures and caches go to each test's temporary directory.

The production form of each call is the same call with the QUICK_* settings
dropped (the run_* defaults are the production settings) and N = None.
"""
import json
import os

import numpy as np
import pytest

import adapter as A
import qmc.examples as showcase
import qmc_balanced_fermi_gas as b
import qmc_polarized_fermi_gas as q
import qmc_polarized_quasi2d_fermi_gas as m

pytestmark = pytest.mark.examples

QUICK_VMC, QUICK_DMC, QUICK_PP = A.QUICK_VMC, A.QUICK_DMC, A.QUICK_PP
QUICK_VMC_BAL, QUICK_DMC_BAL = A.QUICK_VMC_BAL, A.QUICK_DMC_BAL
QUICK_VMC_BCS, QUICK_DMC_BCS = A.QUICK_VMC_BCS, A.QUICK_DMC_BCS


def finite(*xs):
    return all(x is not None and np.isfinite(x) for x in xs)


@pytest.mark.parametrize("name", list(showcase.EXAMPLES))
def test_showcase_example_runs(name, tmp_path):
    """Each example in qmc/examples.py runs to the end and returns its result."""
    assert showcase.EXAMPLES[name](showcase.Run(str(tmp_path))) is not None


def written(path):
    return os.path.exists(path) and os.path.getsize(path) > 0


# ################################################################################
# Polarized p-wave gas
# ################################################################################

def test_potentials(tmp_path):
    """Interaction models, their scattering parameters, closed shells and the
    automatic N; Fig. 4 of the paper."""
    for name, n in (("HS", 3), ("SS12", 12), ("SS24", 24)):
        K0, v, R = q.resolve_potential(name)
        assert v == pytest.approx(1 / n) and R > 0
    for pot in ({"K0": 2.0}, 2.0):
        assert q.resolve_potential(pot)[1] == pytest.approx(q.v_exact(2.0))
    assert q.p_wave_scattering_volume(lambda r: 4.0 * (r < 1.0), 4.0, 1.0) == pytest.approx(
        q.v_exact(2.0), rel=1e-6)
    v, R = q.p_wave_effective_range(lambda r: -1.0 * (r < 1.0), 4.0, 1.0)
    assert v < 0 and R < 0
    P = q.PoschlTellerPotential(0.5, 1.0)
    assert q.pwave_parameters(P)[0] < 0 and finite(q.delta_bmf(-0.05, P))
    shells = q.magic_numbers(200)
    assert {7, 19, 33} <= set(shells) and list(shells) == sorted(shells) and max(shells) <= 200
    for alpha in (0.1, 1.0, 3.0):
        N = q.choose_N(alpha, "SS24", n_min_floor=q.DMC_N_MIN_FLOOR)
        assert N in shells or N > 200
        assert N >= q.DMC_N_MIN_FLOOR
    path = str(tmp_path / "figure4.png")
    q.plot_figure4(save_path=path, show=False)
    assert written(path)


def test_polarized_vmc():
    r = q.run_vmc("SS12", 0.3, N=7, seed=1, **QUICK_VMC)
    assert r["method"] == "vmc" and r["N"] == 7
    assert finite(r["delta"]) and r["err"] > 0
    assert r["Rs"] < r["Rbar_opt"] <= r["L"] / 2


def test_polarized_dmc():
    """The default tau schedule, and four rungs with a quadratic fit."""
    r = q.run_dmc("SS12", 0.3, N=7, seed=2, **QUICK_DMC)
    assert r["method"] == "dmc" and len(r["tau_list"]) == 3 and r["tau_fit_degree"] == 1
    assert finite(r["delta_vmc"], r["delta_dmc"]) and r["err_dmc"] > 0
    r2 = q.run_dmc("SS12", 0.3, N=7, seed=2, n_taus=4, tau_safety=0.05, fit_degree=2, **QUICK_DMC)
    assert len(r2["tau_list"]) == 4 and r2["tau_fit_degree"] == 2
    assert max(r2["tau_list"]) < max(r["tau_list"])


@pytest.mark.parametrize("pot, node", [("HS", "kill"), ("SS12", "kill"), ("HS", "image"),
                                       ("SS12", "image")])
def test_polarized_pair_product(pot, node):
    """pair_propagator=True: tau_max = pp_tau_EF / E_F, the odd-wave pair
    propagators of the spheres, the p-wave Jastrow, and the node treatment the
    record carries."""
    r = q.run_dmc(pot, 0.1, N=7, seed=3, pair_propagator=True, pp_tau_EF=0.01, pp_node=node,
                  **dict(QUICK_DMC, **QUICK_PP))
    assert q.record_method(r) == "dmc_pp" and r["pair_propagator"]
    assert r["pp_node"] == node and r["jastrow"] == "p"
    # the error bar's floor is the node treatment's own calibration
    assert (r["dmc_block_trust"] == q.DMC_PP_BLOCK_TRUST[node]
            or r["block_trust_measured"] is not None)
    assert r["tau_max"] <= 0.01 / r["EF"] * (1 + 1e-9)
    assert finite(r["delta_dmc"]) and r["err_dmc"] > 0


def test_polarized_checks():
    """Population-control and finite-size checks."""
    r = q.run_dmc_population_check("SS12", 0.3, N=7, n_walkers_list=(20, 60), dmc_equil_gen=20,
                                   dmc_prod_gen=100, sr_kwargs=QUICK_DMC["sr_kwargs"], seed=4)
    assert [p["n_walkers"] for p in r["per_population"]] == [20, 60]
    assert {"population_shift", "population_shift_sigma", "population_bias_significant"} <= set(r)
    r = q.run_dmc_finite_size_check("SS12", 0.3, N=7, N2=19, seed=5, **QUICK_DMC)
    assert r["N"] == 7 and r["N2"] == 19
    assert finite(r["delta_dmc"], r["delta_dmc_N2"], r["finite_size_residual"])


def test_polarized_sweep(tmp_path):
    """sweep_and_compare with all three methods, the cache, plot_figure1 and
    the general driver."""
    path = str(tmp_path / "polarized_sweep.json")
    kw = dict(potentials=("HS", "SS12"), methods=("vmc", "dmc", "dmc_pp"), N_vmc=7, N_dmc=7,
              save_path=path, vmc_kwargs=QUICK_VMC, dmc_kwargs=QUICK_DMC, dmc_pp_kwargs=QUICK_PP,
              parallel=False, verbose=False)
    with A.SweepTaskLog(run=True) as log:
        df = q.sweep_and_compare([0.1, 0.3], **kw)
        q.sweep_and_compare([0.1, 0.3], **kw)
    assert log.batches == [12, 0] and len(df) == 12
    assert sorted(set(q.sweep_and_compare([], **dict(kw, return_only=[0.3]))["alpha"])) == [0.3]
    df_all = q.load_results(path)
    assert len(df_all) == 12 and int(df_all["method"].isin(q.DMC_METHODS).sum()) == 8
    for name, methods, paper in (("all", ("vmc", "dmc", "dmc_pp"), None),
                                 ("dmc", ("dmc", "dmc_pp"), ("dmc",))):
        out = str(tmp_path / f"figure1_{name}.png")
        q.plot_figure1(df, potentials=("HS", "SS12"), methods=methods, paper_methods=paper,
                       alpha_max=0.5, save_path=out, show=False)
        assert written(out)
    out = str(tmp_path / "polarized_general.png")
    with A.SweepTaskLog(run=True) as log:
        q.sweep_and_plot_polarized([0.1, 0.3], xlim=(0, 0.5), plot_path=out, show=False, **kw)
    assert log.batches == [0] and written(out)
    assert isinstance(q.print_attention_summary(json.load(open(path))), list)


def test_bertaina_figure1(tmp_path):
    out = str(tmp_path / "figure1_repro.png")
    df = q.reproduce_bertaina_figure1(methods=("vmc", "dmc", "dmc_pp"), alphas=[0.05, 0.1],
                                      potentials=("HS",), save_path=str(tmp_path / "f1.json"),
                                      vmc_kwargs=QUICK_VMC, dmc_kwargs=QUICK_DMC,
                                      dmc_pp_kwargs=QUICK_PP, parallel=False, plot_path=out,
                                      alpha_max=0.5, show=False, N_vmc=7, N_dmc=7, verbose=False)
    assert len(df) == 6 and set(df["method"]) == {"vmc", "dmc", "dmc_pp"}
    assert written(out)


# ################################################################################
# Balanced hard-sphere gas
# ################################################################################

def test_balanced_runs():
    for same in (False, True):
        r = b.run_vmc_balanced(0.5, N_up=7, include_same_species=same, seed=6, **QUICK_VMC_BAL)
        assert finite(r["eps"]) and r["err"] > 0 and r["include_same_species"] == same
        assert (r.get("Rbar_ss_opt") is not None) == same
    r = b.run_dmc_balanced(0.5, N_up=7, include_same_species=True, seed=7, **QUICK_DMC_BAL)
    assert r["method"] == "dmc" and finite(r["eps_vmc"], r["eps_dmc"])
    r = b.run_dmc_balanced(0.5, N_up=7, include_same_species=True, seed=7, pair_propagator=True,
                           **dict(QUICK_DMC_BAL, **QUICK_PP))
    assert q.record_method(r) == "dmc_pp" and finite(r["eps_dmc"])


def test_balanced_sweep(tmp_path):
    path = str(tmp_path / "balanced_sweep.json")
    kw = dict(N_vmc=7, N_dmc=7, save_path=path, vmc_kwargs=QUICK_VMC_BAL, dmc_kwargs=QUICK_DMC_BAL,
              dmc_pp_kwargs=QUICK_PP, parallel=False, verbose=False)
    with A.SweepTaskLog(run=True) as log:
        df = b.sweep_balanced([0.25, 0.5], include_same_species_options=(True, False),
                              methods=("vmc", "dmc", "dmc_pp"), **kw)
    assert log.batches == [12] and len(df) == 12
    for x in (0.25, 0.5):
        full, inter = b.eps_wellenhofer(x), b.eps_dilute_ere(**b.hs_ere_parameters(x, False))
        assert 0.6 < inter < full
    out = str(tmp_path / "figure3.png")
    b.plot_figure3([df], methods=("vmc", "dmc", "dmc_pp"), kFas_max=0.6, save_path=out, show=False)
    assert written(out)
    out = str(tmp_path / "balanced_general.png")
    with A.SweepTaskLog(run=True) as log:
        b.sweep_and_plot_balanced({True: [0.5], False: [0.25, 0.5]}, methods=("dmc", "dmc_pp"),
                                  xlim=(0, 0.6), plot_path=out, show=False, **kw)
    assert log.batches == [0] and written(out)


def test_bertaina_figure3(tmp_path):
    out = str(tmp_path / "figure3_repro.png")
    df_inter, df_full = b.reproduce_bertaina_figure3(
        methods=("vmc", "dmc", "dmc_pp"), kFas_full=[0.375], kFas_inter=[0.25],
        save_path=str(tmp_path / "f3.json"), vmc_kwargs=QUICK_VMC_BAL, dmc_kwargs=QUICK_DMC_BAL,
        dmc_pp_kwargs=QUICK_PP, parallel=False, plot_path=out, show=False, N_vmc=7, N_dmc=7,
        verbose=False)
    assert df_inter["kFas"].tolist() == [0.25] * 3 and df_full["kFas"].tolist() == [0.375] * 3
    assert not df_inter["include_same_species"].any() and df_full["include_same_species"].all()
    assert written(out)


# ################################################################################
# Attractive gas, a < 0
# ################################################################################

def test_attractive_models():
    """The a < 0 models, their same-spin channels and the dilute estimates."""
    kFa = -2.5
    for model, has_ss, has_odd in (("neutron", True, False), ("cold-atom", True, False),
                                   ("av18-1s0", False, True), ("av4p-av18s", True, True)):
        V = b.bcs_potential(kFa, model=model)
        V_ss = b.bcs_same_spin_potential(kFa, model, V)
        assert (V_ss is not None) == has_ss
        assert (b.bcs_odd_wave_weight(model, V, V_ss) is not None) == has_odd
        assert isinstance(V.describe(), str)
    assert b.bcs_potential(kFa, kF_re=0.3).effective_range() == pytest.approx(0.3, rel=1e-6)
    for x in (-1.0, -5.0):
        assert b.pwave_energy_leading_order(x, model="av4p-av18s") is not None
    for model, same in (("neutron", False), ("neutron", True), ("cold-atom", False),
                        ("av18-1s0", False), ("av4p-av18s", True)):
        p = b.bcs_ere_parameters(-1.0, model, same)
        assert p["kF_a"] < 0 and finite(b.eps_dilute_ere(**p))
    assert b.GC_REFERENCE["neutron_av4"] and b.PAPER_FIGURE_DRIVERS


def test_bcs_runs():
    r = b.run_vmc_bcs(-5.0, N_up=7, model="neutron", seed=8, **QUICK_VMC_BCS)
    assert finite(r["E_over_EFG"]) and r["err_E_over_EFG"] > 0
    r = b.run_dmc_bcs(-5.0, N_up=7, model="neutron", seed=9, **QUICK_DMC_BCS)
    assert finite(r["E_over_EFG_vmc"], r["E_over_EFG_dmc"]) and len(r["tau_list"]) >= 2
    r = b.run_dmc_bcs(-2.5, N_up=7, model="av4p-av18s", include_same_species=True, seed=10,
                      pair_propagator=True, pp_tau_EF=0.01, **QUICK_DMC_BCS)
    assert q.record_method(r) == "dmc_pp"
    assert finite(r["E_over_EFG_dmc"], r["E_over_EFG_dmc_corrected"])
    assert r["err_E_over_EFG_dmc_corrected"] > 0


def test_bcs_sweep(tmp_path):
    path = str(tmp_path / "bcs_sweep.json")
    kw = dict(N_up=7, save_path=path, vmc_kwargs=QUICK_VMC_BCS, dmc_kwargs=QUICK_DMC_BCS,
              dmc_pp_kwargs=dict(pp_tau_EF=0.01), parallel=False, verbose=False)
    with A.SweepTaskLog(run=True) as log:
        df = b.sweep_bcs([-2.5, -5.0], model="neutron", methods=("vmc", "dmc", "dmc_pp"), **kw)
    assert log.batches == [6] and len(df) == 6
    out = str(tmp_path / "eos_neutron.png")
    b.plot_eos_bcs(df, model="neutron", save_path=out, show=False)
    assert written(out)
    out = str(tmp_path / "bcs_general.png")
    with A.SweepTaskLog(run=True) as log:
        b.sweep_and_plot_bcs([-2.5, -5.0], models=("neutron",),
                             methods={"vmc": [-2.5, -5.0], "dmc_pp": [-2.5]}, plot_path=out,
                             show=False, **kw)
    assert log.batches == [0] and written(out)


def test_gc10_figure3(tmp_path):
    out = str(tmp_path / "gc10_figure3.png")
    df = b.reproduce_gc10_figure3(kFa_list=(-2.5, -5.0), series=("av4p-av18s",), N_up=7,
                                  save_path=str(tmp_path / "gc10.json"), pair_propagator=True,
                                  dmc_kwargs=QUICK_DMC_BCS, dmc_pp_kwargs=dict(pp_tau_EF=0.01),
                                  parallel=False, plot_path=out, show=False)
    assert len(df) >= 2 and written(out)


# ################################################################################
# Periodic quasi-2D slab
# ################################################################################

def test_q2d_sweep(tmp_path):
    out = str(tmp_path / "q2d_gamma.png")
    with A.SweepTaskLog(run=True) as log:
        df = m.sweep_and_plot_q2d([0.1, 0.2], [0.6, 1.0], x="gamma", potentials=("HS",),
                                  methods={"vmc": [0.6, 1.0], "dmc": [0.6, 1.0], "dmc_pp": [1.0]},
                                  save_path=str(tmp_path / "q2d.json"), plot_path=out, show=False,
                                  vmc_kwargs=QUICK_VMC,
                                  dmc_kwargs=dict(QUICK_DMC, n_walkers=40, n_min_floor=7),
                                  dmc_pp_kwargs=QUICK_PP, parallel=False, verbose=False)
    assert log.batches == [10] and len(df) == 10 and written(out)
    for a, g in ((0.01, 0.22), (0.1, 1.0)):
        Lz, _ = m.resolve_Lz(a, "HS", None, g)
        assert m.pp_tau_cap_q2d(2 * Lz, Lz, 1.0) > 0


# ################################################################################
# The pair-product propagator and the sweep machinery
# ################################################################################

PP_CONSTANTS = ("PP_TAU_EF", "PP_NEAR_TAU_V", "PP_E_REF_WINDOW", "PP_MAX_MULT")


def test_pair_internals():
    tau = 0.01
    K0 = q.resolve_potential("SS12")[0]
    V = b.bcs_potential(-1.0, model="av18-1s0")
    props = {
        "hs_all": q.propagator_for(q.HardSphere(1.0), tau, "all"),
        "hs_odd": q.propagator_for(q.HardSphere(1.0), tau, "odd"),
        "ss_odd": q.propagator_for(q.SoftSphere(1.0, K0), tau, "odd"),
        "av18": q.propagator_for(V, tau, "all"),
    }
    for P in props.values():
        assert P.r_feat <= P.r_tab and P.r_strong <= P.r_tab and P.l_max > 0
    r = np.array([0.02, 0.05, 0.1, 0.2, 0.4])
    assert np.all(np.isfinite(props["av18"].log_ratio(r, r, np.ones_like(r))))
    lr = props["hs_all"].log_ratio(np.array([0.99, 1.05, 1.2]), np.array([0.99, 1.05, 1.2]),
                                   np.ones(3))
    assert np.isneginf(lr[0]) and np.all(np.isfinite(lr[1:])) and np.all(lr[1:] <= 0)
    for k in PP_CONSTANTS:
        assert hasattr(q, k), k


def test_sweep_infrastructure():
    assert q.resolve_n_workers(False) == 1 and q.resolve_n_workers(4) == 4
    assert q.resolve_n_workers(True) >= 1
    assert q.point_seed(0, "HS", 0.3) != q.point_seed(1, "HS", 0.3)
    assert set(q.EFFORT_TIERS) >= {0, 1, 2}
    assert q.resolve_effort(1, overrides={"n_taus": 5})["n_taus"] == 5
    assert q.DMC_BLOCK_TRUST > 0 and min(q.DMC_PP_BLOCK_TRUST.values()) > 0
    assert isinstance(q.PP_EFFORT, dict)
    assert q.SWEEP_PRIORITY in ("below_normal", "idle")

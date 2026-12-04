"""Records and caches: what a run returns, how it lands in a tidy frame, and
how a sweep caches, resumes, filters and skips."""
import json
import os

import numpy as np
import pytest

import adapter as A
import qmc_balanced_fermi_gas as bal
import qmc_polarized_fermi_gas as core
import qmc_polarized_quasi2d_fermi_gas as slab

CASES = [pytest.param(n, marks=[pytest.mark.slow] if slow else [])
         for n, (_, _, slow) in A.GOLDEN_CASES.items()]


# ---- one record per gas and method ------------------------------------------

@pytest.mark.parametrize("name", CASES)
def test_record_schema(name):
    """Each driver's record: the right method tag, finite estimates, the
    gas's identity columns filled, and a JSON round trip to the same frame."""
    r = A.golden_record(name)
    _, method, _ = A.GOLDEN_CASES[name]
    assert A.method_of(r) == method
    suffix = "_dmc" if method in A.DMC_METHODS else ""
    assert np.isfinite(r["delta" + suffix]) and r["err" + suffix] > 0
    if suffix:
        assert np.isfinite(r["delta_vmc"]) and len(r["tau_list"]) >= 2
    to_frame, identity = A.FRAMES[A.gas_of_case(name)]
    df = to_frame([r])
    assert len(df) == 1 and df["method"].iloc[0] == method
    assert df["delta"].iloc[0] == r["delta" + suffix]
    for col in identity:
        assert df[col].iloc[0] is not None, col
    again = to_frame([json.loads(json.dumps(r))])
    assert again.drop(columns=["t_total"]).equals(df.drop(columns=["t_total"]))


def test_empty_frames_keep_their_columns():
    for to_frame, identity in A.FRAMES.values():
        df = to_frame([])
        assert df.empty
        assert set(identity) | {"method", "delta", "err"} <= set(df.columns)


def test_legacy_method_tag():
    assert core.record_method({"method": "dmc", "pair_propagator": True}) == "dmc_pp"
    assert core.record_method({"method": "dmc"}) == "dmc"
    assert core.record_method({}) == "vmc"


def test_point_seed_is_deterministic():
    s = A.point_seed(0, "HS", 0.3)
    assert s == A.point_seed(0, "HS", 0.3)
    assert s != A.point_seed(1, "HS", 0.3) and s != A.point_seed(0, "HS", 0.31)


def test_attention_summary_flags_only_suspect_points(capsys):
    clean = dict(method="vmc", delta=0.1, err=0.01, potential="HS", alpha=0.3)
    bad = dict(clean, negative_reported=True, delta=-0.02)
    marginal = dict(clean, negative_sample=True, delta=0.01)
    confident = dict(clean, negative_sample=True, delta=0.1)
    flagged = core.print_attention_summary([clean, bad, marginal, confident])
    assert flagged == [bad, marginal]
    assert "ATTENTION" in capsys.readouterr().out
    assert core.print_attention_summary([clean, confident]) == []


# ---- the sweep cache ----------------------------------------------------------

def _tiny_sweep(path, alphas, **kw):
    kw = {"vmc_kwargs": A.QUICK_VMC, **kw}
    return core.sweep_and_compare(alphas, potentials=("HS",), methods=("vmc",), N_vmc=7,
                                  save_path=path, parallel=False, verbose=False, **kw)


def test_sweep_caches_resumes_and_filters(tmp_path):
    path = str(tmp_path / "cache.json")
    with A.SweepTaskLog(run=True) as log:
        df = _tiny_sweep(path, [0.3])
    assert log.batches == [1] and len(df) == 1
    assert len(json.load(open(path))) == 1
    with A.SweepTaskLog(run=True) as log:          # a rerun computes nothing
        df2 = _tiny_sweep(path, [0.3])
    assert log.batches == [0] and df2["delta"].tolist() == df["delta"].tolist()
    with A.SweepTaskLog(run=True) as log:          # only the new point runs
        df3 = _tiny_sweep(path, [0.3, 0.5])
    assert log.batches == [1] and len(df3) == 2
    assert _tiny_sweep(path, [], return_only=[0.5])["alpha"].tolist() == [0.5]
    assert core.load_results(path).drop(columns="t_total").equals(df3.drop(columns="t_total"))


def test_sweep_keeps_jastrow_forms_apart(tmp_path):
    """The Jastrow form is part of a record's identity: a cached record of
    another form is neither reused nor returned, and a record without the field
    (written before the p-wave form existed) reads as the s-wave form."""
    path = str(tmp_path / "cache.json")
    p_wave = dict(vmc_kwargs={**A.QUICK_VMC, "jastrow": "p"})
    with A.SweepTaskLog(run=True) as log:
        df_s = _tiny_sweep(path, [0.3])
        df_p = _tiny_sweep(path, [0.3], **p_wave)
    assert log.batches == [1, 1]
    assert df_s["jastrow"].tolist() == ["s"] and df_p["jastrow"].tolist() == ["p"]
    assert df_p["delta"].tolist() != df_s["delta"].tolist()
    records = json.load(open(path))
    assert sorted(r["jastrow"] for r in records) == ["p", "s"]
    for r in records:                               # an old cache: no field
        if r["jastrow"] == "s":
            del r["jastrow"]
    json.dump(records, open(path, "w"))
    with A.SweepTaskLog(run=True) as log:
        again_s = _tiny_sweep(path, [0.3])
        again_p = _tiny_sweep(path, [0.3], **p_wave)
    assert log.batches == [0, 0]
    assert again_s["delta"].tolist() == df_s["delta"].tolist()
    assert again_p["delta"].tolist() == df_p["delta"].tolist()


def test_sweep_seeds_follow_the_point(tmp_path):
    """A point's seed depends on the point and seed_base only."""
    with A.SweepTaskLog() as log:
        _tiny_sweep(str(tmp_path / "a.json"), [0.3, 0.5])
        _tiny_sweep(str(tmp_path / "b.json"), [0.5])
        _tiny_sweep(str(tmp_path / "c.json"), [0.5], seed_base=1)
    seeds = [t.kwargs["seed"] for t in log.tasks]
    assert seeds[1] == seeds[2] == A.point_seed(0, "HS", 0.5)
    assert seeds[3] == A.point_seed(1, "HS", 0.5) != seeds[2]


def test_skipped_point_is_reported_and_not_cached(tmp_path, capsys):
    """A point whose run raises ValueError (here a slab too thin for its core)
    is skipped and printed, and nothing is cached, so a rerun retries it."""
    path = str(tmp_path / "slab.json")
    df = slab.sweep_gamma_q2d([0.2], 0.1, potentials=("HS",), save_path=path, parallel=False,
                              vmc_kwargs=A.QUICK_VMC, verbose=False)
    assert df.empty and not os.path.exists(path)
    assert "SKIPPED" in capsys.readouterr().out
    with pytest.raises(ValueError):
        slab.sweep_gamma_q2d([0.2], 0.1, potentials=("HS",), save_path=path, parallel=False,
                             vmc_kwargs=A.QUICK_VMC, verbose=False, skip_on_error=False)


def test_sweep_rejects_bad_method_requests(tmp_path):
    path = str(tmp_path / "x.json")
    with pytest.raises(ValueError, match="unknown method"):
        core.sweep_and_compare([0.3], methods=("afqmc",), save_path=path, parallel=False)
    with pytest.raises(ValueError, match="dmc_pp"):
        core.sweep_and_compare([0.3], methods=("dmc",), dmc_kwargs=dict(pair_propagator=True),
                               save_path=path, parallel=False)


@pytest.mark.slow
def test_parallel_sweep_equals_serial(tmp_path):
    """Seeds are fixed in the parent: two worker processes give the serial
    results exactly."""
    serial = _tiny_sweep(str(tmp_path / "s.json"), [0.3, 0.5])
    par = core.sweep_and_compare([0.3, 0.5], potentials=("HS",), methods=("vmc",), N_vmc=7,
                                 vmc_kwargs=A.QUICK_VMC, save_path=str(tmp_path / "p.json"),
                                 parallel=2, verbose=False)
    key = ["alpha", "delta", "err"]
    assert (serial[key].sort_values("alpha").to_numpy().tolist()
            == par[key].sort_values("alpha").to_numpy().tolist())


# ---- published data ------------------------------------------------------------

def test_published_data_load_from_any_directory():
    """The papers' data files load by the module's own path, whatever the
    working directory (each test runs in an empty temporary one)."""
    fig1 = core.load_paper_figure1_data()
    assert {"alpha", "potential", "method", "delta"} <= set(fig1.columns)
    assert set(fig1["potential"]) == {"HS", "SS12", "SS24"} and len(fig1) > 20
    fig3 = bal.load_paper_figure3_data()
    assert len(fig3) > 10

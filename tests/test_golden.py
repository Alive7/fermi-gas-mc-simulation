"""Tiny fixed-seed driver runs against recorded references.

--golden=exact (default): the same numbers to roundoff, for refactors that
keep the engine's arithmetic and random streams (the package split). Skips
when numpy/scipy/python differ from the reference's own.

--golden=stat: within the spread of the same tiny run over many seeds, for
an engine that legitimately changes the random streams (batched walkers).
The test's seed is not among the reference seeds, so it is an honest draw.
Tiny settings carry their own biases (short SR, few walkers); comparing like
with like cancels them.

Regenerate with tests/make_reference.py (see tests/README.md).
"""
import json
import os
import platform

import numpy as np
import pytest
import scipy

import adapter as A

REF = os.path.join(os.path.dirname(__file__), "reference", "golden.json")
STAT_SIGMAS = 4.5        # with the observed range widened by STAT_RANGE_PAD, whichever is wider
STAT_RANGE_PAD = 1.25
EXACT_ENGINE = "qmc"     # the engine the exact references must come from (exact_made)

CASES = [pytest.param(n, marks=[pytest.mark.golden] + ([pytest.mark.slow] if slow else []))
         for n, (_, _, slow) in A.GOLDEN_CASES.items()]


def environment():
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)


def _reference():
    if not os.path.exists(REF):
        pytest.skip("no reference/golden.json (python tests/make_reference.py exact)")
    with open(REF) as f:
        return json.load(f)


def _close(a, b, rtol=1e-10, atol=1e-13):
    if isinstance(b, list):
        return isinstance(a, (list, tuple)) and len(a) == len(b) and all(
            _close(x, y, rtol, atol) for x, y in zip(a, b))
    if isinstance(b, (int, float)) and not isinstance(b, bool):
        return a is not None and abs(a - b) <= atol + rtol * abs(b)
    return a == b


@pytest.mark.parametrize("name", CASES)
def test_golden(name, golden_mode):
    ref = _reference()
    if golden_mode == "exact" and ref.get("exact_made", {}).get("engine") != EXACT_ENGINE:
        pytest.skip(f"the exact references are the old engine's (commit "
                    f"{ref.get('exact_made', {}).get('commit')}): use --golden=stat, or "
                    f"regenerate them from this engine once it is trusted")
    rec = A.golden_record(name)
    if golden_mode == "exact":
        case = ref.get("exact", {}).get(name)
        if case is None:
            pytest.skip(f"no exact reference for {name}")
        env = ref["exact_env"]
        if env != environment():
            pytest.skip(f"exact references were made with {env}, this is {environment()}: "
                        f"use --golden=stat or regenerate")
        bad = {k: (rec.get(k), v) for k, v in case["fields"].items() if not _close(rec.get(k), v)}
        assert not bad, f"{name}: (now, reference) {bad}"
        return
    case = ref.get("stat", {}).get(name)
    if case is None:
        pytest.skip(f"no stat reference for {name} (python tests/make_reference.py stat)")
    for k, v in case["structure"].items():
        assert _close(rec.get(k), v, rtol=1e-9), f"{name}: {k} = {rec.get(k)}, reference {v}"
    for k, s in case["fields"].items():
        half_width = max(STAT_SIGMAS * s["std"] * np.sqrt(1 + 1 / s["n"]),
                         STAT_RANGE_PAD * max(s["max"] - s["mean"], s["mean"] - s["min"]))
        assert abs(rec[k] - s["mean"]) <= half_width, (
            f"{name}: {k} = {rec[k]:.6g}, reference {s['mean']:.6g} +/- {s['std']:.3g} "
            f"over {s['n']} seeds (allowed +/- {half_width:.3g})")

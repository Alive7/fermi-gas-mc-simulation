# Tests

Run from the project directory. `-B` keeps `__pycache__` out of the tree.

```
python -B -m pytest tests                      # fast tier, about 2 minutes
python -B -m pytest tests --runslow            # + DMC, pair propagator, Argonne, all wrappers (~10 min)
python -B -m pytest tests --runexamples        # + the worked examples (~30 min)
python -B -m pytest tests --runslow --golden=stat   # golden runs against the many-seed spread
```

The suite is written so that it survives the engine rework. Test bodies use only public
API (drivers, scattering, theory, records, plots) and `adapter.py`, which is the one file
that touches internals (samplers, local-energy kernels, walkers, the sweep runner). After
the rework, re-point `adapter.py` and leave the tests unchanged.

## What is tested

| file | layer | what |
|---|---|---|
| `test_scattering.py` | physics | every potential's a, r_e, v, R against closed forms, published values and independent integration |
| `test_theory.py` | physics | the theory curves' coefficients and limits (Lee–Yang, Huang–Yang, Ding–Zhang, slab → bulk) |
| `test_wavefunctions.py` | physics | E_L and drift of every trial function against finite differences of ln Ψ_T; antisymmetry, translation, periodicity; incremental updates; pair-function boundary conditions |
| `test_exact.py` | physics | an isolated LOCV pair (E_L = λ); two particles with a Pöschl–Teller well in a box, where VMC is an upper bound and DMC (both steps) is exact |
| `test_propagator.py` | physics | the pair density matrix: free limit, Feynman–Kac bounds, symmetry, far field, semiclassical limit, image approximation |
| `test_records.py` | contract | record schema per gas and method, tidy frames, JSON round trip, cache resume and filtering, seeds, skipped points, parallel = serial |
| `test_drivers.py` | contract | the four general drivers end to end; their shared signature; no figure saved by default; every figure wrapper's task list; every plot headless |
| `test_golden.py` | characterization | tiny fixed-seed runs of every gas and method against `reference/golden.json` |
| `test_examples.py` | examples | the tour of every driver and option (formerly `qmc_examples.py`) |

The run also fails if it changed the project's own files (root, `data/`, `docs/`,
`plots/`, `tests/`). Every test runs in an empty temporary directory, and `plt.show` is
switched off.

## Golden modes

- `--golden=exact` (default) expects the reference numbers to roundoff. It holds while
  the engine's arithmetic and random streams are unchanged, e.g. through the package
  split. It skips when numpy, scipy or Python differ from the versions in the reference.
- `--golden=stat` compares a run at the test seed (1) with the spread of the same tiny run
  over reference seeds 1000, 1001, …. The tolerance is 4.5σ, or the reference's observed
  range widened by 25 %, whichever is wider. Use it once the engine legitimately changes
  the random streams (batched walkers).

`reference/tasks.json` lists the tasks each figure wrapper queues on an empty cache:
function, arguments, seed and key. A restructure that keeps these lists unchanged runs
the same points.

## Regenerating references

Only regenerate from an engine you trust, because the references define "unchanged".

```
python -B tests/make_reference.py exact     # ~3 min
python -B tests/make_reference.py tasks     # ~2 min
python -B tests/make_reference.py stat      # ~20 min on 4 workers, below-normal priority
```

Each section records the commit, the date and the numpy/scipy/Python versions.

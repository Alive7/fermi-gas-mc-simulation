# Orientation for AI agents

Read this first. It gives the map, the conventions and the rules, so you rarely need to
read the code or the long docs to start working. Go deeper only where a task needs it,
using the pointers below. The engine's protocols are in `qmc/README.md`. The physics,
numerics and results are in `docs/qmc_pwave_summary.tex`.

## What the code does

It computes variational (VMC) and fixed-node diffusion (DMC) Monte Carlo ground-state
energies of dilute Fermi gases in a periodic box. There are four gases, and all of them
use one engine:

| gas | coupling | root module | reproduces |
|---|---|---|---|
| polarized p-wave gas, hard/soft spheres | α = k_F³v | `qmc_polarized_fermi_gas.py` | Bertaina, Tarallo & Pilati, PRA 107, 053305 (2023), Fig. 1 |
| the same gas in a slab L×L×L_z (3D → quasi-2D) | α, γ = k_F L_z/2π | `qmc_polarized_quasi2d_fermi_gas.py` | own results vs mean field + second order |
| balanced two-component hard spheres | k_F a_s | `qmc_balanced_fermi_gas.py` | Bertaina Fig. 3 |
| attractive two-component gas (Jastrow–BCS), a < 0 | k_F a | `qmc_balanced_fermi_gas.py` | Gezerlis & Carlson [GC08, GC10], Chang [C04], [FGG12] |

There are three DMC method tags. Each one is its own record and its own plot style:
- `'vmc'`: VMC alone.
- `'dmc'`: the standard drift-diffusion step, extrapolated to τ→0.
- `'dmc_pp'`: the pair-product step, which uses exact two-body propagators. It is the
  method for weak coupling and for hard or deep cores.

## Map

| path | what |
|---|---|
| `qmc_*_fermi_gas.py` (root) | A docstring, explicit re-exports of the gas's public names, and `main()`, which runs the production sweep into the root JSON cache. Users import from these. |
| `qmc/` | The engine. Its layers and protocols are in `qmc/README.md`; lower layers never import higher ones. |
| `qmc/geometry, orbitals, potentials, scattering, pairfunctions, pairing` | Primitives: boxes, plane-wave shells, pair potentials and their scattering parameters, Jastrows (healing, p-wave, LOCV), BCS pairing functions. |
| `qmc/system.py`, `qmc/wavefunctions.py` | The Hamiltonian (`System`), the `Trial` (antisymmetric part × Jastrow), and `local_energy`. |
| `qmc/methods/` | `vmc`, `sr` (stochastic reconfiguration), `dmc` (population and standard step), `pair_product` + `propagator` (the pair step). |
| `qmc/points.py`, `qmc/effort.py`, `qmc/analysis.py` | One point under the effort policy: pilot → tier → VMC seeds → DMC τ ladder and fit → record fields. Also the error analysis. |
| `qmc/sweep.py`, `qmc/records.py`, `qmc/power.py` | The worker pool, cache resume, seeds, record schema and tidy frames, and the Windows priority policy. |
| `qmc/gases/<gas>.py` | Building and optimizing each gas's trial; the `run_*` drivers. |
| `qmc/examples.py` | Simple examples, one per use case (`python -m qmc.examples`). Start here to see what the code does. |
| `qmc/studies/<gas>.py` | Sweeps, frames, published data, figures and `reproduce_*` drivers. |
| `qmc/theory/<gas>.py` | Closed-form and perturbative reference curves. |
| `tests/` | The suite (see Testing). `tests/adapter.py` is the only test file that reaches into engine internals. |
| `docs/` | `qmc_pwave_summary.tex` is the main reference. `qmc_physics_background.tex` covers the physics and literature. `qmc_methods_paper.tex` is a paper draft. The paper PDFs are here too. `docs/old/` is the user's history. |
| `data/` | The papers' published points (`eosP1.dat` for Bertaina Fig. 1, `eosP0_hs_intra-inter.dat` for Fig. 3). |
| root `MC_*.json`, `gc10_figure3.json` | The user's production caches; `*_old.json` are older ones. They are data, not fixtures. |
| `plots/` | The user's figures. Never touch it. |

## Where to look for what

- **A potential, its a, r_e, v, R:** `qmc/potentials.py` and `qmc/scattering.py`. Presets
  are `'HS'`, `'SS12'`, `'SS24'`, any `'SS<n>'` (v = R_s³/n), or a bare K0. The Argonne
  channels are `av18_1s0_nn` and `av4p_triplet_t1`. "AV4" always means AV4′.
- **Trial-function forms, SR:** `qmc/gases/polarized.py` covers the sphere trial and
  Jastrow choice (`jastrow='s'|'p'`); its docstring explains the SR start.
  `qmc/gases/bcs.py` covers the pairing function, the Argonne models and the odd-wave
  correction.
- **Error bars, tiers, replicates, τ fit:** `qmc/effort.py` (the policy and constants),
  `qmc/points.py` (the machinery) and `qmc/analysis.py`. See the summary, "Error Bars and
  Effort".
- **Pair step:** `qmc/methods/pair_product.py`. Its docstring section NODE CROSSING
  covers `'kill' | 'planar' | 'image'`. `qmc/methods/propagator.py` covers the radial
  tables. See the summary, "The Pair-Product Propagator".
- **Caches, resume, which records count as "the same point":** `qmc/sweep.py`
  (`run_sweep_tasks`, `point_seed`) and `qmc/records.py` (`RECORD_ARGS`).
- **Figures and published overlays:** `qmc/studies/<gas>.py` and `qmc/plotting.py`. Shape
  and colour encode the physical case; marker fill encodes the method.
- **What is open:** the summary's "Open Questions and Next Steps" (`\label{sec:next}`),
  which lists open items, methods to build and literature runs.

## Drivers

`run_*` returns one record (a dict). `sweep_and_plot_*` sweeps, caches and plots.
`reproduce_*` are thin wrappers that pass a paper's grid and published points.

```python
run_vmc / run_dmc(potential, alpha, ...)            # polarized; every run_dmc*: pair_propagator=True -> 'dmc_pp'
run_vmc_q2d / run_dmc_q2d(alpha, potential, gamma)  # slab: note alpha comes first
run_vmc_balanced / run_dmc_balanced(kFas, N_up=..., include_same_species=...)
run_vmc_bcs / run_dmc_bcs(kFa, N_up=33, model='neutron'|'cold-atom'|'fixed-re'|'av18-1s0'|'av4p-av18s')
sweep_and_plot_polarized(alphas, potentials, methods, save_path, ...)
sweep_and_plot_q2d(alphas, gammas, x='gamma'|'alpha', ...)   # wrappers: crossover_q2d, coupling_q2d, clock_window_q2d
sweep_and_plot_balanced(kFas, include_same_species_options, methods, ...)
sweep_and_plot_bcs(kFa_list, models, methods, ...)
reproduce_bertaina_figure1 / _figure3, reproduce_gc10_figure1 / _figure3, reproduce_gc08_cold_atoms,
reproduce_chang2004_crossover, reproduce_fgg12_effective_range, plot_figure4, plot_pairing_function
```

- The `run_*` defaults are the production settings. Quick runs pass smaller settings; see
  the `QUICK_*` dicts in `qmc/examples.py` or `tests/adapter.py`.
- `N=None` lets the driver choose a closed shell large enough for the interaction range.
- `methods` is any subset of `('vmc', 'dmc', 'dmc_pp')`. `pp_node` defaults to `'image'`.
  For the polarized gas and the slab, the pair step defaults to the p-wave Jastrow.
- The four `sweep_and_plot_*` drivers share one signature across gases, and the figure
  drivers stay thin wrappers over them. Keep it that way when adding a gas or a figure.

## Conventions

- **Units:** ħ = m = 1. The length unit is R_s for spheres, and 1/k_F or fm for the
  attractive gas.
- **k_F:** per component, k_F = (6π²n_σ)^{1/3}, so E_F = k_F²/2 means the same in every
  gas.
- **Reported energies:**
  - polarized and slab: Δ = (E − T₀(N))/(N E_F), where T₀ is the free kinetic energy of
    the occupied shell;
  - balanced: ε = 3/5 + Δ;
  - attractive: E/E_FG, the raw ratio its literature quotes.
- **Configurations** are `R[w, i, a]` (walker, particle, axis), with species stacked in
  composition order. Pair channels are unordered species pairs.
- **Randomness** comes only from a `numpy.random.Generator` passed down explicitly.
  Sweep seeds are `point_seed(seed_base, *coords)`, fixed in the parent process, so the
  worker count never changes a result.
- **Records** are flat dicts with identity, value, error and every diagnostic. One
  record per (point, method, record args), cached as JSON as each arrives. Sweeps skip
  what is cached, so rerunning a driver resumes it. Plots read records only.
- **Theory curves:** each potential's curve uses its own effective-range parameters in
  every partial wave. The curves are sign-agnostic in a, r_e, v and R. Never borrow
  hard-sphere relations or another potential's values.

## Invariants: do not change without the user's explicit approval

- **The effort ladder and the VMC tier gate** (`EFFORT_TIERS`, `DIFFICULTY_*`, the
  block-trust constants of `'vmc'`/`'dmc'` in `qmc/effort.py`).
- **The pair step's calibration:** tune it only via `PP_EFFORT` and
  `DMC_PP_BLOCK_TRUST`. Changing `PP_TAU_EF` needs approval.
- **Bit-identical `'dmc'`:** a refactor must reproduce `'dmc'` (and everything else) to
  roundoff. `tests/test_golden.py` in exact mode checks this. Changing random streams on
  purpose needs `--golden=stat` and the user's go-ahead to regenerate
  `tests/reference/`.
- **The balanced gas follows Bertaina Sec. II exactly.** The opposite-spin hard sphere is
  always on. Equal spins get either nothing or the same sphere. "Only inter" keeps the
  M_S=0 p wave.
- **No figure is saved by default:** every `save_path`/`plot_path` for a figure defaults
  to `None` (show only). The JSON caches do save.
- **Long runs yield to the user:** sweep workers run at below-normal priority
  (`qmc/power.py`), and anything long you start should too.

## Testing

Run from the project root. `-B` keeps `__pycache__` out of the tree.

```
python -B -m pytest tests                          # fast tier, ~2.5 min
python -B -m pytest tests --runslow                # + DMC, pair step, Argonne, golden exact (~10 min)
python -B -m pytest tests --runexamples            # + the worked examples and qmc/examples.py (~40 min)
python -B -m pytest tests --runslow --golden=stat  # golden vs the many-seed spread
```

- To run long jobs at low priority from PowerShell:
  `$p = Start-Process python '-B -m pytest tests --runslow' -NoNewWindow -PassThru -WorkingDirectory $PWD; $p.PriorityClass = 'BelowNormal'; $p.WaitForExit()`
- A session guard (`tests/conftest.py`) fails the run if it changed the project's file
  listing. Every test runs in a temp dir with `plt.show` disabled. Do not edit files in
  the tree while a run is going.
- Every engine protocol has contract tests in `tests/test_engine.py`. A new
  implementation needs examples in its `EXAMPLES` table, or
  `test_every_implementation_has_examples` fails.
- Keep tests on their own terms: exact problems, theory, golden runs. Do not freeze one
  engine's numbers as a reference for another.
- `tests/README.md` lists what each file covers and how to regenerate references (only
  from an engine you trust).

## Docs

- `docs/qmc_pwave_summary.tex` must let someone rebuild the code: key formulas,
  conventions and defaults. Write concise ideas and the non-trivial physics and
  numerics; never logs, history or run diaries. The same goes for code comments.
- When behaviour changes, update the matching section in the same change.
- `docs/qmc_methods_paper.tex` describes the pair step with `'kill'` node treatment.
  Edit it only when asked.
- To check a build, compile in a temp directory, not in `docs/`. The user rebuilds the
  PDFs.

## Working with this user

- Never commit or push unless asked.
- Keep your own files (scratch scripts, logs, figures, test caches) out of the project
  tree; use a temp directory. Never delete or overwrite the user's caches, `plots/`,
  `docs/old/` or untracked scripts.
- Read the real call site (`main()` and the actual invocation) before diagnosing. A
  synthetic repro can share the symptom but not the cause.
- If a message looks cut off, ask whether there was more and do nothing else. If the user
  skips a question, it was the wrong question: ask what matters rather than proceeding on
  your defaults.
- Environment: Windows. Most files are CRLF (Git normalizes them). Python 3.13,
  numpy 2.4, scipy 1.16.

## State (2026-12-07)

- The engine is the batched `qmc/` package. Earlier engines are retired and need no
  comparisons.
- All production caches were regenerated with it, and `'dmc_pp'` uses `pp_node='image'`.
- Next work is listed in the summary's "Open Questions and Next Steps".

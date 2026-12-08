# qmc: a composable, batched QMC engine

Every physical and algorithmic ingredient is a small object with a fixed protocol. A
simulation is assembled from them, so a new geometry, potential, trial function, method
or spin composition is one new class. No existing code is edited for it.

## Layers

Lower layers never import higher ones.

| layer | modules | holds |
|---|---|---|
| primitives | `geometry`, `orbitals`, `pairing`, `potentials`, `pairfunctions`, `scattering` | boxes and boundary conditions; one-body orbital sets; pairing functions (two-body orbitals); pair potentials and their low-energy scattering; radial pair correlations (Jastrows) |
| model | `system`, `wavefunctions` | species and composition, the `System` (which is the Hamiltonian); antisymmetric parts times Jastrow channels form a `Trial`; the local energy |
| methods | `methods/` (`vmc`, `sr`, `dmc`, `pair_product`, `propagator`), `observables`, `analysis` | samplers, optimizers, projectors; local values beyond the energy; error analysis and tau fits |
| points | `points`, `effort` | one point on a prepared trial: run a method under the effort ladder, return record fields |
| sweeps | `sweep`, `records`, `power` | the worker pool, caches, tidy frames |
| gases | `gases/` (`polarized`, `slab`, `balanced`, `bcs`), `theory/` | couplings, families, record identity, building and optimizing the trial, the `run_*` drivers, theory curves |
| studies | `studies/` (one per gas), `plotting`, `paths` | sweeps over a gas, tidy frames, the papers' published data, figures and the drivers that reproduce them |
| examples | `examples` | simple examples, one per use case (`python -m qmc.examples`); nothing imports it |

The root modules (`qmc_polarized_fermi_gas.py` and the others) are each a `main()` and
explicit re-exports of their gas's public names, so existing scripts keep working.

## Conventions

- **Units.** ħ = 1. Each species has a mass, default 1, so the kinetic energy is
  −Σ_s (1/2m_s) Σ_{i∈s} ∇_i². A gas chooses its length unit: R_s, 1/k_F or fm.
- **Configurations** are arrays `R[w, i, a]`: walker (or chain) w, particle i, axis a.
  The species are stacked in composition order, and `composition.slices[s]` selects
  one. Each method takes its walker axis as wide as memory allows and works in
  chunks beyond that.
- **Randomness** comes only from a `numpy.random.Generator` that the method owns and
  passes down explicitly. Primitives draw nothing.
- **Pairs** are grouped into channels, one per unordered species pair `(s, t)`; `s == t`
  is equal-species pairs. The system maps each channel to a `PairPotential` or
  nothing. The trial maps each channel to a `PairFunction` or nothing.
- **Dimension** is a property of the geometry. Every kernel uses `d = geometry.dim`; for
  example, a radial Laplacian is u'' + (d−1)u'/r.

## Protocols

**Geometry**: `dim`, `lengths` (periods, `inf` along an open axis), `periodic` (one flag
per axis), `volume`, `min_image(dr)`, `wrap(R)`, `max_radius` (the largest distance a
pair function may extend to), and `lattice(n, rng)` (a starting configuration).
`external_potential(R)` defaults to zero; a trap or a confining wall overrides it.
`PeriodicBox(lengths)` is the cubic box, the slab, or any rectangular cell.

**OrbitalSet**: `n`, `values(r)`, and `values_derivs(r)` → φ, ∇φ, ∇²φ batched over any
leading axes; `kinetic(mass)` is the noninteracting kinetic energy of the filled set (T0).
`RealPlaneWaves` covers the cubic shells, the slab's bands and any dimension.

**PairPotential**: `__call__(r)` (vectorized), `hard_core` (Ψ vanishes for r ≤ it; 0 if
there is none), `range` (the length on which V varies) and `feature_length` (what a pair
propagator must resolve; `range` by default). The scattering parameters
(`scattering_length`, `effective_range`, `pwave_scattering_volume`,
`pwave_effective_range`) are integrated numerically unless a subclass has closed forms,
so a subclass needs only `__call__` and `range`.

**PairFunction** (a Jastrow factor f = e^u of one channel): `u_derivs(r)` → u, u′, u″
for arrays (u = −∞ inside a hard core), `u(r)`, `hard_core`, `cutoff` (u = 0 beyond it),
`params`, `with_params(p)`, `param_bounds(max_radius)`, and `dlog_dparams(r)` (central
differences unless overridden).

**Antisymmetric** (the part of Ψ that carries the nodes): `evaluate(system, R)` → a
`State` with sign, log|A|, ∇ ln|A| and ∇²A/A per particle; `propose(system, state, R, i,
r_new)` → (ratio, move) and `accept(state, move, mask)` for one-particle moves, batched
over chains; `supports(composition)`; and `params`, `with_params(p)` and
`log_derivatives(system, state, R)` for optimization, with `canonical`, `clip` and
`param_caps` hooks that SR honours. `start(system, rng)` may give a starting
configuration suited to the part (BCS starts paired); the default is the geometry's
lattice. `exchange_ratios(system, state, R, w, i, j)` gives A after exchanging two
particles' positions over A, per (walker, particle, particle) triple: −1 within a
species, by re-evaluation otherwise unless the part overrides it (`BCSDeterminant`
uses a rank-2 update). The implementations are `SlaterProduct`, one
determinant per species (any counts), and `BCSDeterminant`, one pairing determinant for
two equal species.

**Jastrow**: channel → `PairFunction`. One factor object given for several channels is one
parameter set shared by them (up-up and down-down, say). **Trial** = `Antisymmetric` ×
Jastrow. It evaluates the combined state (log Ψ, ∇ ln Ψ, and the kinetic pieces kept per
factor) and single-particle ratios with the hard-core veto. It also handles the joint
parameter vector: `params`, `with_params`, the log-derivatives O_k, `clip(p, system)`,
`canonical`, `param_caps`, and `param_groups()` (the indices of the antisymmetric part
and of each channel). `Trial.exchange_ratios` is Ψ(P_ij R)/Ψ(R), the Jastrow's part
from `Jastrow.exchange_delta`. `check(system)` refuses a trial that does not vanish inside the
Hamiltonian's hard cores or whose Jastrow reaches past `max_radius`.

**System** = geometry + composition + pair potentials per channel: the Hamiltonian, with
the masses from the composition and any external potential from the geometry. It holds
the per-channel pair indices and computes pair geometry. `local_energy(system, state,
R)` → E_L per walker. First-order corrections (such as Argonne's odd-wave term) are
observables, measured alongside E_L.

**Methods** take a system, a trial and a `numpy.random.Generator`.

- `VMC(system, trial, rng, n_chains, step)` advances W Metropolis chains together. It
  provides `sweep`, `equilibrate`, `sample(n, "E", "O", **observables)` → arrays
  (n, W, ...) and `set_trial`.
- `SR` holds the optimizer's settings, and `SR(...).run(vmc, blocks)` optimizes any
  parameter subset. A single algorithm covers both schemes in use:
  - `SR.newton()`: damped one-parameter steps with the activity gate, for healing
    lengths;
  - `SR.natural_gradient(EF)`: a shifted and cut S, a trust radius and backtracking,
    for pairing functions.
- `DMC(system, trial, step, tau, n_target, rng)` runs a branching population with E_T
  feedback, all walkers at once. `.run(R0, E_T, n_equil, n_prod, observables)` returns
  the mixed estimate, the per-generation sums, the population size and tau_eff.
  - A step implements `init(system, trial, R)` → population (a dict of per-walker
    arrays) and `step(...)` → (population, weight, scored energy, diagnostics).
  - `DriftDiffusion` is the standard step.
  - `PairProduct.for_system(system, tau, node=...)` is the pair-product step. It takes
    exact pair propagators (`propagator_for(potential, tau, channel)`) and multiple tries
    for near pairs, and its scored energy is an overridable method, `energy`. `node`
    picks how paths that cross a node within a step are treated (`'kill'`, `'planar'`,
    `'image'`, the default `PP_NODE`; the module docstring, NODE CROSSING); the drivers
    take it as `pp_node`.

`points` runs one point on a prepared system and trial: `vmc_point` and `dmc_point`
apply the effort ladder (`effort`) and return the record fields. The ladder is
calibrated on one chain's sweeps, so its sampler is a one-chain `Pilot`; the DMC walks
go through `dmc_hooks` (either step), the walkers independent VMC chains. The record
tags (`'vmc'`, `'dmc'`, `'dmc_pp'`) name the methods in sweeps, records and plots.

## Adding things

- **A geometry** (pure 2D, a harmonic slab, a tube): subclass `Geometry`. Open axes get
  `periodic = False` and an `external_potential`. Give it an `OrbitalSet` for its
  one-body states. 2D also needs 2D pair functions and scattering.
- **A potential:** subclass `PairPotential` with `__call__`, and `hard_core` and `range`
  if it has them. Its scattering parameters, LOCV Jastrow and pair propagator follow.
  Add closed forms only where they are faster or more accurate.
- **A trial function** (a Pfaffian, unpaired orbitals for an unbalanced BCS gas):
  implement `Antisymmetric`. The Jastrow, the local energy, every sampler and SR work
  unchanged.
- **A method** (AFQMC, released node, reptation): a class in `methods/` over the System
  and Trial protocols, with a record tag. The effort ladder (`points`) applies to anything
  that returns an energy series.
- **A spin composition:** pass counts to `Composition`. `SlaterProduct` takes any
  counts, and the channels follow from the species.
- **An observable** (contacts, g(r), the odd-wave correction): a function R → (W,) of
  local values (`observables`; `exchange_sum` covers any exchange operator).
  `vmc_estimate` averages it over |Ψ_T|², and as `dmc_point`'s `observable_fn` it gets
  its mixed estimate.
- **A gas** (a new coupling axis or family): a `gases/` module that builds the system
  and trial of a point, optimizes it and calls `vmc_point` / `dmc_point`, with its
  identity columns and theory curves; a `studies/` module sweeps it (`sweep._sweep_points`)
  and plots it.

Each protocol has contract tests in `tests/test_engine.py`, run over the examples of
every implementation in its `EXAMPLES` table. A subclass without examples there fails
`test_every_implementation_has_examples`, so a new component cannot go untested.

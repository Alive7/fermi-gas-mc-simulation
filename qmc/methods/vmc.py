"""Variational Monte Carlo: single-particle Metropolis moves over independent
chains, all advanced together.

A VMC holds the configurations R (W, N, d) of W chains and the trial's state at
them. A sweep proposes a uniform displacement of every particle in turn, each
chain on its own, and then re-evaluates the state from scratch, so the
inverses that accepted moves update incrementally never drift.

Measurements: sample(n, *names, **callables) sweeps n times and measures after
each sweep. The names are those in ESTIMATORS: "E" (local energy, (W,)) and
"O" (d ln Psi_T / d p_k for the trial's parameters, (W, P)); a keyword
callable vmc -> (W, ...) adds any other observable.
"""

import numpy as np

from qmc.wavefunctions import local_energy

ESTIMATORS = {
    "E": lambda vmc: local_energy(vmc.system, vmc.state, vmc.R),
    "O": lambda vmc: vmc.trial.log_derivatives(vmc.system, vmc.state, vmc.R),
}


def default_step(system):
    """The largest displacement along each axis: 0.15 of the interparticle
    spacing (V/N)^(1/d)."""
    geo = system.geometry
    return np.full(geo.dim, 0.15 * (geo.volume / system.N) ** (1.0 / geo.dim))


class VMC:
    """W Metropolis chains sampling |Psi_T|^2.

    step: the largest displacement per axis (a scalar or one per axis; default
    default_step). R: starting configurations (W, N, d); by default each chain
    starts at trial.start, redrawn where Psi_T vanishes."""

    def __init__(self, system, trial, rng, n_chains=1, step=None, R=None):
        trial.check(system)
        self.system, self.trial, self.rng = system, trial, rng
        dim = system.geometry.dim
        step = default_step(system) if step is None else step
        self.step = np.broadcast_to(np.asarray(step, dtype=float), (dim,)).copy()
        self.R = self._start(n_chains) if R is None else np.array(R, dtype=float)
        self.refresh()
        if not np.all(self.state.valid):
            raise ValueError("VMC: Psi_T vanishes at a starting configuration")
        self.n_moves = 0
        self.n_accepted = np.zeros(self.n_chains)

    def _start(self, n_chains, max_tries=50):
        def draw():
            return self.trial.start(self.system, self.rng)

        R = np.stack([draw() for _ in range(n_chains)])
        for _ in range(max_tries):
            bad = np.flatnonzero(~self.trial.evaluate(self.system, R).valid)
            if not len(bad):
                return R
            R[bad] = np.stack([draw() for _ in bad])
        raise RuntimeError(f"VMC: no starting configuration with Psi_T != 0 in {max_tries} "
                           f"tries; the hard cores may not fit the lattice spacing")

    @property
    def n_chains(self):
        return self.R.shape[0]

    @property
    def acceptance(self):
        """Accepted fraction of single-particle moves, per chain."""
        return self.n_accepted / max(self.n_moves, 1)

    def refresh(self):
        self.state = self.trial.evaluate(self.system, self.R)

    def set_trial(self, trial):
        """Continue the chains under another trial (new parameters, say)."""
        trial.check(self.system)
        self.trial = trial
        self.refresh()

    def sweep(self):
        system, trial, geo = self.system, self.trial, self.system.geometry
        W, N, d = self.R.shape
        for i in range(N):
            r_new = geo.wrap(self.R[:, i] + self.rng.uniform(-1.0, 1.0, (W, d)) * self.step)
            ratio, move = trial.propose(system, self.state, self.R, i, r_new)
            acc = self.rng.uniform(size=W) < ratio * ratio
            trial.accept(self.state, move, acc)
            self.R[acc, i] = r_new[acc]
            self.n_accepted += acc
        self.n_moves += N
        self.refresh()

    def equilibrate(self, n_sweeps):
        for _ in range(n_sweeps):
            self.sweep()

    def sample(self, n_sweeps, *names, **callables):
        """name -> array (n_sweeps, W, ...) of measurements after each sweep."""
        fns = {k: ESTIMATORS[k] for k in names}
        fns.update(callables)
        out = {k: [] for k in fns}
        for _ in range(n_sweeps):
            self.sweep()
            for k, fn in fns.items():
                out[k].append(fn(self))
        return {k: np.array(v) for k, v in out.items()}

    def local_energy(self):
        return ESTIMATORS["E"](self)

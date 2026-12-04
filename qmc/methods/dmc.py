"""Fixed-node diffusion Monte Carlo, all walkers at once.

A population is a dict of arrays whose leading axis is the walker: the
configurations R (W, N, d) and whatever the step keeps per walker (local energy,
drift, sign, ln|Psi_T|, ...). Branching replicates walkers by indexing every
array with one index vector, so a step can keep anything it needs.

A step implements init(system, trial, R) -> population and
step(system, trial, pop, tau, E_T, rng) -> (population, weight, E_mixed, info).
weight is the branching weight of each walker and E_mixed the energy that
enters the mixed estimator sum(w E_mixed)/sum(w); info carries per-walker
diagnostics (accepted, node_crossed, tau_eff). DMC runs any step: the
generation loop, branching and the E_T feedback live here once.

THE STANDARD STEP. Each particle drifts by tau v, v = 2 D grad ln Psi_T with
D = 1/(2m), UNR-capped (Umrigar, Nightingale, Runge, JCP 99, 2865 (1993)) so it
stays O(sqrt(tau)) where v diverges at a node or a core, and diffuses by a
Gaussian of variance 2 D tau per axis. A proposal that crosses a node of
Psi_T or enters a hard core is rejected; otherwise the Metropolis test with
the drift-diffusion Green's function corrects the finite-tau bias. The
branching weight exp(-tau_eff ((E_L + E_L')/2 - E_T)) acts over the effective
step tau_eff = p tau, p the acceptance probability, since a rejected move
diffuses nowhere (Reynolds et al., JCP 77, 5593 (1982)).

Displacements are taken as minimum images: the proposal is wrapped into the
cell, so a raw coordinate difference is off by a period for any particle that
crossed a face. A step longer than half a period would pick the wrong image;
it is refused with an error.
"""

from dataclasses import dataclass, field

import numpy as np

from qmc.wavefunctions import local_energy


def take(pop, idx):
    """The population of walkers idx (an index array; repeats replicate)."""
    return {k: v[idx] for k, v in pop.items()}


def unr_drift(v, tau, a):
    """Per-particle UNR drift: v (sqrt(1 + 2 a tau v^2) - 1)/(a tau v^2), v at
    small tau v^2 and bounded by sqrt(2/(a tau)); v (..., N, d)."""
    x = a * tau * np.sum(v * v, axis=-1, keepdims=True)
    safe = np.where(x > 1e-12, x, 1.0)
    return v * np.where(x > 1e-12, (np.sqrt(1.0 + 2.0 * safe) - 1.0) / safe, 1.0)


def _check_step(geometry, step):
    half = 0.5 * np.asarray(geometry.lengths, dtype=float)
    if np.any(np.abs(step) >= half):
        raise RuntimeError("DMC: a particle stepped further than half a period, so its "
                           "minimum-image displacement is not the step taken; reduce tau "
                           "or enlarge the box")


class DriftDiffusion:
    """The standard fixed-node step (module docstring)."""

    def __init__(self, drift_cap_a=1.0, max_drift_step=1.0):
        self.drift_cap_a, self.max_drift_step = drift_cap_a, max_drift_step

    def evaluate(self, system, trial, R):
        st = trial.evaluate(system, R)
        E = np.where(st.valid, local_energy(system, st, R), np.nan)
        return dict(R=R, E=E, grad=st.grad, sign=st.sign, logpsi=st.logpsi, valid=st.valid)

    def init(self, system, trial, R):
        pop = self.evaluate(system, trial, np.array(R, dtype=float))
        if not np.all(pop["valid"]):
            raise ValueError("DMC: Psi_T vanishes at a starting walker")
        del pop["valid"]
        return pop

    def _drift(self, system, grad, tau):
        D = system.kinetic_prefactor()[:, None]           # 1/(2 m_i)
        disp = tau * unr_drift(2 * D * grad, tau, self.drift_cap_a)
        return np.clip(disp, -self.max_drift_step, self.max_drift_step)

    def step(self, system, trial, pop, tau, E_T, rng):
        geo = system.geometry
        R, W = pop["R"], pop["R"].shape[0]
        D = system.kinetic_prefactor()[:, None]
        dd = self._drift(system, pop["grad"], tau)
        chi = rng.normal(size=R.shape) * np.sqrt(2 * D * tau)
        _check_step(geo, dd + chi)
        new = self.evaluate(system, trial, geo.wrap(R + dd + chi))
        live = new["valid"] & (new["sign"] == pop["sign"])
        node_crossed = new["valid"] & ~live
        log_A = np.full(W, -np.inf)
        if np.any(live):
            dd_rev = self._drift(system, new["grad"], tau)
            fwd = geo.min_image(new["R"] - R) - dd
            bwd = geo.min_image(R - new["R"]) - dd_rev
            log_T = np.sum((np.sum(fwd * fwd, -1) - np.sum(bwd * bwd, -1)) / (4 * D[:, 0] * tau),
                           axis=-1)
            log_A = np.where(live, 2 * (new["logpsi"] - pop["logpsi"]) + log_T, -np.inf)
        p_acc = np.exp(np.minimum(log_A, 0.0))
        accepted = np.log(rng.uniform(size=W)) < log_A
        out = {k: np.where(accepted.reshape((W,) + (1,) * (v.ndim - 1)), new[k], v)
               for k, v in pop.items()}
        tau_eff = p_acc * tau
        E_mixed = 0.5 * (pop["E"] + out["E"])
        weight = np.exp(-tau_eff * (E_mixed - E_T))
        return out, weight, E_mixed, dict(accepted=accepted, node_crossed=node_crossed,
                                          tau_eff=tau_eff)


@dataclass
class DMCResult:
    E: float                    # sum(w E_mixed) / sum(w) over production
    gen_wE: np.ndarray          # per production generation: sum of w E_mixed
    gen_w: np.ndarray           # ... and of w
    population: np.ndarray      # walkers after each production generation
    tau_eff_mean: float
    n_branch_capped: int
    n_steps: int
    walkers: dict               # the final population
    observables: dict = field(default_factory=dict)   # name -> series of population means


class DMC:
    """A branching random walk with E_T feedback: E_T = E_ref - (kappa/tau)
    ln(W / n_target), E_ref the latest generation energy or the median of the
    last e_ref_window of them. A walker of weight w leaves floor(w + u) copies,
    at most max_mult (counted when it binds; at a safe tau it never does)."""

    def __init__(self, system, trial, step, tau, n_target, rng, kappa=0.5, max_mult=3,
                 e_ref_window=None):
        trial.check(system)
        self.system, self.trial, self.step = system, trial, step
        self.tau, self.n_target, self.rng = tau, n_target, rng
        self.kappa, self.max_mult, self.e_ref_window = kappa, max_mult, e_ref_window

    def run(self, R0, E_T, n_equil, n_prod, observables=None, observable_every=5):
        """observables: name -> fn(population) -> (W,) local values, averaged over
        the population every observable_every production generations: after
        branching the walkers sample Psi_T Phi, so this is a mixed estimate."""
        system, trial, tau, rng = self.system, self.trial, self.tau, self.rng
        pop = self.step.init(system, trial, R0)
        recent = []

        def reference(E_gen):
            if self.e_ref_window is None:
                return E_gen
            if np.isfinite(E_gen):
                recent.append(E_gen)
                del recent[:-self.e_ref_window]
            return float(np.median(recent)) if recent else E_T

        gen_wE, gen_w, sizes, obs = [], [], [], {k: [] for k in (observables or {})}
        sum_tau_eff, n_steps, n_capped = 0.0, 0, 0
        for gen in range(n_equil + n_prod):
            new, w, E_mix, info = self.step.step(system, trial, pop, tau, E_T, rng)
            raw = np.floor(w + rng.uniform(size=len(w))).astype(int)
            mult = np.minimum(raw, self.max_mult)
            pop = take(new, np.repeat(np.arange(len(w)), mult))
            swE, sw = float(np.sum(w * E_mix)), float(np.sum(w))
            E_gen = swE / sw if sw > 0 else E_T
            W = pop["R"].shape[0]
            E_T = reference(E_gen) - (self.kappa / tau) * np.log(W / self.n_target)
            if gen < n_equil:
                continue
            gen_wE.append(swE)
            gen_w.append(sw)
            sizes.append(W)
            sum_tau_eff += float(np.sum(info["tau_eff"]))
            n_steps += len(w)
            n_capped += int(np.sum(raw > self.max_mult))
            if observables and (gen - n_equil) % observable_every == 0:
                for k, fn in observables.items():
                    obs[k].append(float(np.mean(fn(pop))))
        gen_wE, gen_w = np.array(gen_wE), np.array(gen_w)
        return DMCResult(E=float(gen_wE.sum() / gen_w.sum()), gen_wE=gen_wE, gen_w=gen_w,
                         population=np.array(sizes),
                         tau_eff_mean=sum_tau_eff / n_steps if n_steps else tau,
                         n_branch_capped=n_capped, n_steps=n_steps, walkers=pop,
                         observables={k: np.array(v) for k, v in obs.items()})

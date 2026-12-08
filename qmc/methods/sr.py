"""Stochastic reconfiguration (Sorella, PRB 64, 024512 (2001)): optimize a
trial's parameters with VMC.

Each pass samples O_k = d ln Psi_T / d p_k and E_L over the chains and steps

    dp = -rate S^-1 g,   S_kl = cov(O_k, O_l),   g_k = 2 cov(O_k, E_L) = dE/dp_k.

For one parameter this is a damped Newton step on the energy (rate 1/2 halves
it); for many it is the natural gradient. S is solved in diagonal-normalized
coordinates with a relative shift and an eigenvalue cutoff, so a gauge
direction (the scale of a determinant's linear coefficients is an exact null
vector of S) is dropped rather than inverted. The step is then held to a trust
radius in the metric S, sqrt(dp.S.dp) <= trust (the change of the normalized
wavefunction), and each parameter's step to a fraction of its value
(max_step_frac for all, the trial's param_caps for its nonlinear ones). The
new point is clipped into the trial's bounds and put in its canonical gauge.

A parameter without variance in a pass (no pair inside a Jastrow's range)
does not move. min_active freezes, for the whole run, a parameter whose first
pass has fewer than that many samples with O_k != 0: when the informative
samples are few they are heavy-tailed, and a gradient from them walks on noise.

blocks: groups of parameter indices stepped in turn, each from a pass of its
own (block-coordinate descent; channels acting on disjoint pairs couple
weakly). Parameters in no block stay fixed.

Backtracking: when an iteration's first pass reads an energy more than
backtrack_sigma combined errors above the previous accepted one, the steps
since then are undone (they never reach the average), the trust radius is
halved and the chains are re-equilibrated.

The result is the mean of the trajectory's last tail_frac (Polyak-Ruppert
averaging of the noisy last steps); the sampler is left holding that trial.
"""

from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from qmc.analysis import block_average

# The first-pass activity gate of the Newton schemes (see min_active above).
SR_MIN_ACTIVE = 30


def sr_step(O, E, rate, shift=0.0, eig_cut=0.0, trust=None, s_floor=1e-12):
    """The SR step dp (P,) from samples O (n, P) and E (n,), with g, S and the
    norm of the step in the S metric before the trust radius. Parameters with
    var(O_k) <= max(s_floor, 1e-14 max var) get dp_k = 0."""
    O, E = np.asarray(O, float), np.asarray(E, float)
    n, P = O.shape
    dO, dE = O - O.mean(axis=0), E - E.mean()
    g = 2.0 * dO.T @ dE / n
    S = dO.T @ dO / n
    diag = np.diag(S).copy()
    dp = np.zeros(P)
    norm = 0.0
    act = diag > max(s_floor, 1e-14 * (diag.max() if P else 0.0))
    if np.any(act):
        Sa = S[np.ix_(act, act)]
        sc = np.sqrt(diag[act])
        w, U = np.linalg.eigh(Sa / np.outer(sc, sc) + shift * np.eye(int(act.sum())))
        keep = w > eig_cut * w.max()
        x = U[:, keep] @ ((U[:, keep].T @ (g[act] / sc)) / w[keep])
        dpa = -rate * x / sc
        norm = float(np.sqrt(max(dpa @ Sa @ dpa, 0.0)))
        if trust is not None and norm > trust:
            dpa *= trust / norm
        dp[act] = dpa
    return dp, g, S, norm


def _hold_to_caps(dp, p, caps):
    """Each step held to cap * |p|. An uncapped parameter (cap inf) is not held,
    at p = 0 too: a linear coefficient may start there (the short-range pairing
    amplitude at weak coupling), and inf * 0 would make its step NaN."""
    lim = np.full(len(dp), np.inf)
    capped = np.isfinite(caps)
    lim[capped] = caps[capped] * np.abs(p[capped])
    return np.clip(dp, -lim, lim)


@dataclass
class SRResult:
    params: np.ndarray          # the tail average, canonical
    trial: object               # the trial at params
    trajectory: np.ndarray      # (n_steps + 1, P): parameters after each iteration
    E: np.ndarray               # mean E_L of each accepted pass
    E_err: np.ndarray           # its blocked error
    n_active: np.ndarray        # (P,) samples with O_k != 0 in the first pass; -1 if none
    frozen: np.ndarray          # (P,) frozen by the activity gate


@dataclass
class SR:
    """SR settings; run(vmc) optimizes. The presets newton() and
    natural_gradient() are the two schemes in use."""

    n_iters: int = 15
    n_equil: int = 40               # sweeps before each pass
    n_samples: int = 300            # measurements per pass, over all chains
    rate: float = 0.5
    anneal_after: Optional[int] = 10    # then the rate falls linearly ...
    final_rate_frac: float = 0.3        # ... to this fraction at the last iteration
    shift: float = 0.0
    eig_cut: float = 0.0
    trust: Optional[float] = None
    max_step_frac: Optional[float] = 0.35
    min_active: int = 0
    backtrack_sigma: Optional[float] = None
    tail_frac: float = 0.5
    n_err_blocks: int = 20
    verbose: bool = False

    @classmethod
    def newton(cls, **kw):
        """Damped Newton steps on one parameter at a time (Jastrow healing
        lengths): half steps capped at 35% of the value, annealed after ten
        iterations, with the activity gate."""
        return cls(min_active=SR_MIN_ACTIVE, **kw)

    @classmethod
    def natural_gradient(cls, EF, dt_EF=0.2, **kw):
        """The natural gradient on many parameters at once (pairing functions):
        imaginary-time step dt = dt_EF/EF, i.e. rate dt/2, a trust radius in
        the S metric, and backtracking."""
        base = dict(n_iters=20, n_equil=5, n_samples=1500, rate=0.5 * dt_EF / EF,
                    anneal_after=None, shift=1e-2, eig_cut=1e-6, trust=0.1,
                    max_step_frac=None, backtrack_sigma=3.0)
        base.update(kw)
        return cls(**base)

    def with_(self, **kw):
        return replace(self, **kw)

    def rate_at(self, it):
        if self.anneal_after is None or it < self.anneal_after:
            return self.rate
        f, a = self.final_rate_frac, self.anneal_after
        return self.rate * (f + (1 - f) * max(0.0, 1 - (it - a) / max(1, self.n_iters - a)))

    def _caps(self, trial, P):
        caps = np.full(P, np.inf)
        for k, c in trial.param_caps().items():
            caps[k] = c
        if self.max_step_frac is not None:
            caps = np.minimum(caps, self.max_step_frac)
        return caps

    def run(self, vmc, blocks=None):
        system = vmc.system
        p = np.array(vmc.trial.params, dtype=float)
        P = len(p)
        blocks = ([np.arange(P)] if blocks is None
                  else [np.atleast_1d(np.asarray(b, dtype=int)) for b in blocks])
        caps = self._caps(vmc.trial, P)
        n_sweeps = max(2, -(-self.n_samples // vmc.n_chains))
        trust = self.trust
        traj = [p.copy()]
        E_acc, err_acc = [], []
        n_active = np.full(P, -1)
        frozen = np.zeros(P, dtype=bool)
        E_ref = None                # (E, err) of the last accepted first pass
        stepped = False             # a step since E_ref was measured
        for it in range(self.n_iters):
            rate = self.rate_at(it)
            undone = False
            for b, idx in enumerate(blocks):
                live = idx[~frozen[idx]]
                if not len(live):
                    continue
                vmc.equilibrate(self.n_equil)
                data = vmc.sample(n_sweeps, "E", "O")
                E = data["E"].reshape(-1)
                O = data["O"][..., live].reshape(len(E), len(live))
                E_mean = float(E.mean())
                E_err = float(block_average(data["E"].mean(axis=1), n_blocks=self.n_err_blocks)[1])
                if b == 0 and self.backtrack_sigma is not None and E_ref is not None:
                    if E_mean > E_ref[0] + self.backtrack_sigma * np.hypot(E_err, E_ref[1]):
                        if stepped:
                            traj.pop()
                            p = traj[-1].copy()
                            vmc.set_trial(vmc.trial.with_params(p))
                            stepped = False
                        if trust is not None:
                            trust *= 0.5
                        # the chains hold configurations of the undone parameters
                        vmc.equilibrate(max(50, 10 * self.n_equil))
                        if self.verbose:
                            print(f"  SR {it:2d}: <E_L> = {E_mean:.5f}, up from {E_ref[0]:.5f}: "
                                  f"steps undone, trust -> {trust}")
                        undone = True
                        break
                if b == 0:
                    E_ref, stepped = (E_mean, E_err), False
                E_acc.append(E_mean)
                err_acc.append(E_err)
                counts = np.count_nonzero(O, axis=0)
                first = n_active[live] < 0
                n_active[live[first]] = counts[first]
                if self.min_active:
                    gate = first & (counts < self.min_active)
                    frozen[live[gate]] = True
                    O, live = O[:, ~gate], live[~gate]
                if not len(live):
                    continue
                dp, g, S, norm = sr_step(O, E, rate, self.shift, self.eig_cut, trust)
                dp = _hold_to_caps(dp, p[live], caps[live])
                new = p.copy()
                new[live] += dp
                new = vmc.trial.canonical(vmc.trial.clip(new, system))
                if self.verbose:
                    print(f"  SR {it:2d} block {b}: <E_L> = {E_mean:.5f} +/- {E_err:.5f}  "
                          f"|dp|_S = {norm:.3g}  p = {np.array2string(new, precision=4)}")
                p = new
                vmc.set_trial(vmc.trial.with_params(p))
                stepped = True
            if undone:
                continue
            traj.append(p.copy())
            if all(np.all(frozen[idx]) for idx in blocks):
                break
        traj = np.array(traj)
        start = int(np.floor(len(traj) * (1.0 - self.tail_frac) + 1e-9))
        p_opt = vmc.trial.canonical(traj[start:].mean(axis=0))
        vmc.set_trial(vmc.trial.with_params(p_opt))
        return SRResult(params=p_opt, trial=vmc.trial, trajectory=traj, E=np.array(E_acc),
                        E_err=np.array(err_acc), n_active=n_active, frozen=frozen)

"""The pair-product DMC step [GC10 Eq. 22; Pudliner et al., PRC 56, 1720
(1997); Ceperley, RMP 67, 279 (1995)], all walkers at once.

The standard step treats V to first order in tau, so sqrt(tau) must resolve
the interaction range, and at low density one projection time 1/E_F costs
(k_F R)^-2 steps. The pair-product Green's function

    G(R', R; tau) = G_0(R', R; tau) prod_{i<j} rho(r_ij, r'_ij; tau) / rho_0(r_ij, r'_ij; tau)

treats every pair's scattering exactly (qmc.methods.propagator), so tau is set
by the spacing. It drops only three particles inside the range at once, rare
at low density.

THE STEP. Pure importance sampling with the exact weight

    W = Psi_T(R') G_0(R', R) prod_{i<j} rho/rho_0 / [Psi_T(R) T(R'|R)]  x e^{tau E_T},

and no Metropolis test; a sign change of Psi_T kills the walker, and a pair in
a hard core has ratio 0. The proposal T must follow the exact kernel:
  * UNR-capped drift-diffusion, except that a NEAR pair (closer than
    r_feat + near_sqrt_tau sqrt(tau), r_feat where tau |V| last exceeds the
    propagator's threshold) contributes no Jastrow drift: once sqrt(tau)
    exceeds the core, that drift misleads (single-step weights of e^2.7);
  * multiple tries: each isolated near pair draws multi_try relative moves and
    takes one with probability proportional to its pair weight, the walker
    carrying the candidates' mean weight (unbiased). This cut the log-weight
    spread ~3x for neutrons at kF a = -1.
Pair separations are minimum images at both ends of the step, as in E_L (the
unwrapped path would put V at different images in the ratio and in E_L, a
weight error of order tau V). Run it under DMC with e_ref_window =
PP_E_REF_WINDOW (the median of recent generation energies sets E_T) and
max_mult = PP_MAX_MULT: the weights are exact ratios and can exceed 3 near a
core, where truncation would bias. Each pair table must fit within half the
shortest period, so a pair meets one image of its partner per step.

Same-species channels use the odd-l kernel (identical fermions; the free node
is left to the fixed-node walk), the others every l. The step assumes unit
masses, as the propagator does.

NODE CROSSING (node=). Killing only on an end-of-step sign change misses the
paths that cross the node and come back. At this step's tau a walker is
typically within sqrt(tau) of the node (median distance ~0.3/k_F at N = 33,
against sqrt(tau) k_F = 0.07-0.14), and the missed recrossings bias the energy
high, by an amount that depends on the trial function. With the p-wave Jastrow
at the SR healing length it is +1-5% of the interaction energy per rung, mostly
removed by the extrapolation; with a short one (1/k_F), +10-13%, flat in tau,
which survives it. A close same-species pair is the extreme case: it sits on
its own nodal plane (D is odd in r = r_i - r_j, so D ~ r.n near coincidence),
inside its core's reach.
  'kill'    the sign test alone.
  'planar'  [textbook] each surviving walker also carries 1 - exp(-2 d d'/tau),
            d = 1/|grad ln|D|| at either end: the chance that the Brownian bridge
            misses a locally planar node. For a close pair it treats the core
            and the node as independent: at sqrt(tau) = a its pair factor misses
            the propagator's composition law by up to half.
  'image'   each near same-species pair (the multiple tries' radius) takes the
            exact propagator of its relative motion in the half-space of its
            nodal plane, n || grad_i ln|D| - grad_j ln|D| at R:
                [rho(r, r') - rho(r, s_n r')] / rho_0(r, r'),
            rho the all-l kernel and s_n the reflection through the plane.
            V is central and the plane passes through r = 0, so the image term
            solves the same Bloch equation and cancels on the plane: core and
            node together, with no further approximation. A pair that ends
            across its plane has weight 0. The planar factor covers the walkers
            without such a pair. With the free-kernel identity
                rho_0(r, s_n r')/rho_0(r, r') = exp(-(r.n)(r'.n)/tau)
            the factor is exp(L(c)) - exp(L(c_s) - (r.n)(r'.n)/tau), L the
            tabulated ln(rho/rho_0) and c_s = c - 2(r.n)(r'.n)/(r r').
            Far from the core it is the planar factor of the pair's own node.
"""

import numpy as np

from qmc.methods.dmc import unr_drift
from qmc.methods.propagator import propagator_for
from qmc.wavefunctions import local_energy

# The step lets tau grow to a fraction of 1/E_F. PP_TAU_EF is the default
# tau_max * E_F; the standard rungs tau_max/2, tau_max/4 follow.
PP_TAU_EF = 0.01         # default tau_max * E_F of the pair-product step (pp_tau_EF= per call)
PP_E_REF_WINDOW = 20     # E_T feedback: median of the last this-many generation energies
PP_MAX_MULT = 10         # branching cap: the weights are exact ratios and can exceed 3
PP_NODE = "image"        # default node treatment (NODE CROSSING; pp_node= per call)
PP_NODES = ("kill", "planar", "image")


def _planar_log_survival(gA0, gA1, tau):
    """ln(1 - exp(-2 d d'/tau)), d = 1/|grad ln|D|| at each end (W, N, d): the
    log chance that the Brownian bridge misses a locally planar node."""
    with np.errstate(divide="ignore"):
        dd = 1.0 / np.sqrt(np.sum(gA0 * gA0, axis=(1, 2)) * np.sum(gA1 * gA1, axis=(1, 2)))
        return np.log(-np.expm1(-2.0 * dd / tau))


class PairProduct:
    """The pair-product step for a system at one tau (module docstring).

    propagators: channel -> PairPropagator at tau; for_system builds them from
    the system's potentials. node: the node treatment (NODE CROSSING);
    'image' takes image_propagators, same-species channel -> all-l
    PairPropagator at tau."""

    def __init__(self, propagators, tau, near_sqrt_tau=1.0, multi_try=32, drift_cap_a=1.0,
                 node=PP_NODE, image_propagators=None):
        if node not in PP_NODES:
            raise ValueError(f"PairProduct: node must be one of {PP_NODES}, got {node!r}")
        self.propagators, self.tau = dict(propagators), float(tau)
        self.near_sqrt_tau, self.multi_try, self.drift_cap_a = near_sqrt_tau, multi_try, drift_cap_a
        self.node = node
        self.image_propagators = dict(image_propagators or {}) if node == "image" else {}
        bad = [ch for ch in self.image_propagators
               if not (isinstance(ch, tuple) and ch[0] == ch[1]) or ch not in self.propagators]
        if bad:
            raise ValueError(f"PairProduct: image propagators for channels {bad}, which are "
                             f"not same-species channels with a propagator")

    @classmethod
    def for_system(cls, system, tau, node=PP_NODE, **kw):
        if np.any(system.composition.masses != 1.0):
            raise NotImplementedError("PairProduct: the pair propagators assume unit masses")
        # cross-species channels first: the order in which near pairs claim
        # particles for the multiple tries
        order = sorted(system.potentials, key=lambda ch: (ch[0] == ch[1], ch))
        props = {ch: propagator_for(system.potentials[ch], tau, "odd" if ch[0] == ch[1] else "all")
                 for ch in order}
        image = ({ch: propagator_for(system.potentials[ch], tau, "all")
                  for ch in order if ch[0] == ch[1]} if node == "image" else {})
        reach = system.geometry.max_radius
        for ch, prop in [*props.items(), *image.items()]:
            if prop.r_tab > reach:
                raise ValueError(f"PairProduct: the pair table of channel {ch} at tau={tau:.4g} "
                                 f"reaches r={prop.r_tab:.4g}, past half the shortest period "
                                 f"{reach:.4g}, so a pair would meet two images of its partner "
                                 f"in one step: lower tau")
        return cls(props, tau, node=node, image_propagators=image, **kw)

    def evaluate(self, system, trial, R):
        st = trial.evaluate(system, R)
        E = np.where(st.valid, local_energy(system, st, R), np.nan)
        out = dict(R=R, E=E, grad=st.grad, sign=st.sign, logpsi=st.logpsi, valid=st.valid)
        if self.node != "kill":
            out["gA"] = st.gA          # grad ln|D|: the node's distance and normal
        return out

    def init(self, system, trial, R):
        pop = self.evaluate(system, trial, np.array(R, dtype=float))
        if not np.all(pop["valid"]):
            raise ValueError("DMC: Psi_T vanishes at a starting walker")
        del pop["valid"]
        return pop

    def _near(self, system, trial, R):
        """channel -> (dr, r, near mask) at R for channels with a propagator and a
        Jastrow factor, and the Jastrow drift of the near pairs (W, N, d)."""
        comp, W = system.composition, R.shape[0]
        out, g_near = {}, np.zeros(R.shape)
        for ch, prop in self.propagators.items():
            f = trial.jastrow.factors.get(ch)
            if f is None:
                continue
            dr, r = system.pair_geometry(R, ch)
            r_near = prop.r_feat + self.near_sqrt_tau * np.sqrt(self.tau)
            m = r < r_near
            out[ch] = (dr, r, m, f)
            if np.any(m):
                up = f.u_derivs(np.where(m, r, r_near))[1]
                g = (np.where(m, up / np.where(r > 0, r, 1.0), 0.0))[..., None] * dr
                i, j = comp.pair_indices[ch]
                np.add.at(g_near, (slice(None), i), g)
                np.add.at(g_near, (slice(None), j), -g)
        return out, g_near

    def _planes(self, system, pop, near):
        """channel -> (mask, n) for the image channels: the near same-species
        pairs at R (W, P) and the unit normals of their nodal planes (W, P, d),
        n || grad_i ln|D| - grad_j ln|D| (zero off the mask)."""
        comp, gA, out = system.composition, pop["gA"], {}
        for ch in self.image_propagators:
            if ch in near:
                dr, m = near[ch][0], near[ch][2]
            else:
                dr, r = system.pair_geometry(pop["R"], ch)
                m = r < self.propagators[ch].r_feat + self.near_sqrt_tau * np.sqrt(self.tau)
            n = np.zeros(dr.shape)
            w, k = np.nonzero(m)
            if len(w):
                i, j = comp.pair_indices[ch]
                g = gA[w, i[k]] - gA[w, j[k]]
                norm = np.sqrt(np.sum(g * g, axis=-1))
                ok = norm > 0
                n[w[ok], k[ok]] = g[ok] / norm[ok, None]
                m = m.copy()
                m[w[~ok], k[~ok]] = False
            out[ch] = (m, n)
        return out

    def _image_log(self, ch, r0, r1, c, s0, s1):
        """ln of the image pair factor [rho(r,r') - rho(r, s_n r')]/rho_0(r,r')
        (NODE CROSSING) from r0, r1, c = cos(r, r') and the plane coordinates
        s0 = r.n, s1 = r'.n; -inf where the pair crossed its plane."""
        prop = self.image_propagators[ch]
        r0, r1, c, s0, s1 = np.broadcast_arrays(r0, r1, c, s0, s1)
        ss = s0 * s1
        L1 = prop.log_ratio(r0, r1, c)
        L2 = prop.log_ratio(r0, r1, np.clip(c - 2 * ss / (r0 * r1), -1.0, 1.0)) - ss / self.tau
        with np.errstate(invalid="ignore"):
            q = L2 - L1
            ok = (ss > 0) & np.isfinite(L1) & (q < 0)
        out = np.full(r0.shape, -np.inf)
        out[ok] = L1[ok] + np.log1p(-np.exp(q[ok]))
        return out

    def _multi_try(self, system, near, u, chi, rng, planes=None):
        """Multiple-try relative moves for the near pairs that share no particle
        with an earlier near pair; chi is rewritten for the chosen candidates.
        Each candidate is weighted by its pair factor (the image factor in an
        image channel) and its Jastrow ratio. Returns, per walker,
        sum ln(mean w / w_chosen): added to the chosen candidate's own pair
        factors, which the step evaluates anyway, it gives the mean candidate
        weight."""
        geo, comp, tau, M = system.geometry, system.composition, self.tau, self.multi_try
        W, N, d = chi.shape
        used = np.zeros((W, N), dtype=bool)
        lw = np.zeros(W)
        for ch, (dr, r, m, f) in near.items():
            prop = self.propagators[ch]
            I, J = comp.pair_indices[ch]
            for k in np.flatnonzero(np.any(m, axis=0)):
                i, j = I[k], J[k]
                ws = np.flatnonzero(m[:, k] & ~used[:, i] & ~used[:, j])
                if not len(ws):
                    continue
                used[ws, i] = used[ws, j] = True
                cm = 0.5 * (chi[ws, i] + chi[ws, j])
                rel = np.concatenate([(chi[ws, i] - chi[ws, j])[:, None],
                                      rng.normal(0.0, np.sqrt(2 * tau), (len(ws), M - 1, d))],
                                     axis=1)
                d0 = dr[ws, k]
                d1 = geo.min_image(d0[:, None] + tau * (u[ws, i] - u[ws, j])[:, None] + rel)
                r0 = r[ws, k]
                r1 = np.sqrt(np.einsum("wma,wma->wm", d1, d1))
                c = np.einsum("wma,wa->wm", d1, d0) / (r1 * r0[:, None])
                with np.errstate(divide="ignore"):
                    lp = prop.log_ratio(np.broadcast_to(r0[:, None], r1.shape), r1, c)
                    use = planes[ch][0][ws, k] if planes is not None and ch in planes else None
                    if use is not None and np.any(use):
                        nk = planes[ch][1][ws[use], k]
                        lp[use] = self._image_log(ch, r0[use, None], r1[use], c[use],
                                                  np.einsum("wa,wa->w", d0[use], nk)[:, None],
                                                  np.einsum("wma,wa->wm", d1[use], nk))
                    lwk = lp + f.u(r1) - f.u(r0)[:, None]
                fin = np.isfinite(lwk)
                ok = np.any(fin, axis=1)          # every candidate dead: keep the original
                if not np.any(ok):
                    continue
                ws, rel, lwk, fin, cm = ws[ok], rel[ok], lwk[ok], fin[ok], cm[ok]
                top = np.max(np.where(fin, lwk, -np.inf), axis=1)
                p = np.where(fin, np.exp(lwk - top[:, None]), 0.0)
                cum = np.cumsum(p, axis=1)
                pick = np.argmax(cum > rng.uniform(size=len(ws))[:, None] * cum[:, -1:], axis=1)
                rows = np.arange(len(ws))
                lw[ws] += top + np.log(p.mean(axis=1)) - lwk[rows, pick]
                chi[ws, i] = cm + 0.5 * rel[rows, pick]
                chi[ws, j] = cm - 0.5 * rel[rows, pick]
        return lw

    def energy(self, system, trial, pop, new, disp):
        """The energy each walker scores for this step: the local energy of
        Psi_T at the new configuration (the mixed estimator). A step with
        another estimator overrides this."""
        return new["E"]

    def log_ratio(self, system, R, disp, near=None, planes=None):
        """sum over pairs of ln(rho/rho_0) for the step R -> R + disp, per walker;
        near (from _near) supplies the pair geometry at R where it has it, and
        planes (from _planes) the pairs that take the image factor."""
        geo, comp = system.geometry, system.composition
        total = np.zeros(R.shape[0])
        for ch, prop in self.propagators.items():
            i, j = comp.pair_indices[ch]
            if near is not None and ch in near:
                dr0, r0 = near[ch][:2]
            else:
                dr0, r0 = system.pair_geometry(R, ch)
            dr1 = geo.min_image(dr0 + disp[:, i] - disp[:, j])
            r1 = np.sqrt(np.einsum("wpa,wpa->wp", dr1, dr1))
            c = np.einsum("wpa,wpa->wp", dr0, dr1) / (r0 * r1)
            lr = prop.log_ratio(r0, r1, c)
            if planes is not None and ch in planes:
                m, n = planes[ch]
                w, k = np.nonzero(m)
                if len(w):
                    nk = n[w, k]
                    lr[w, k] = self._image_log(ch, r0[w, k], r1[w, k], c[w, k],
                                               np.sum(dr0[w, k] * nk, axis=-1),
                                               np.sum(dr1[w, k] * nk, axis=-1))
            total = total + np.sum(lr, axis=-1)
        return total

    def step(self, system, trial, pop, tau, E_T, rng):
        if not np.isclose(tau, self.tau):
            raise ValueError(f"PairProduct built for tau={self.tau:g}, stepped with {tau:g}")
        geo = system.geometry
        R, W = pop["R"], pop["R"].shape[0]
        near, g_near = self._near(system, trial, R)
        planes = self._planes(system, pop, near) if self.node == "image" else None
        u = unr_drift(pop["grad"] - g_near, tau, self.drift_cap_a)
        chi = rng.normal(0.0, np.sqrt(tau), size=R.shape)
        lw = np.zeros(W)
        if self.multi_try > 1:
            lw += self._multi_try(system, near, u, chi, rng, planes)
        disp = tau * u + chi
        lw += self.log_ratio(system, R, disp, near, planes)
        new = self.evaluate(system, trial, geo.wrap(R + disp))
        alive = np.isfinite(lw) & new["valid"]
        crossed = alive & (new["sign"] != pop["sign"])
        alive &= ~crossed
        lw = lw + (new["logpsi"] - pop["logpsi"] + tau * E_T
                   + (np.sum(chi * chi, axis=(1, 2)) - np.sum(disp * disp, axis=(1, 2))) / (2 * tau))
        if self.node != "kill":
            planar = alive.copy()
            for m, _ in (planes or {}).values():
                planar &= ~np.any(m, axis=1)
            lw[planar] += _planar_log_survival(pop["gA"][planar], new["gA"][planar], tau)
            alive &= np.isfinite(lw)
        with np.errstate(over="ignore", invalid="ignore"):
            weight = np.where(alive, np.exp(np.where(alive, lw, 0.0)), 0.0)
        out = {k: np.where(alive.reshape((W,) + (1,) * (v.ndim - 1)), new[k], v)
               for k, v in pop.items()}
        E_mixed = np.where(alive, self.energy(system, trial, pop, new, disp), pop["E"])
        return out, weight, E_mixed, dict(accepted=alive, node_crossed=crossed,
                                          tau_eff=np.full(W, tau))

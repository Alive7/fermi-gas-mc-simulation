"""Mean-field BCS theory of the attractive two-component gas: the BCS-Leggett
chemical potential and gap of a contact interaction, and the continuum gap
equation of a finite-range potential [GC10 Eqs. 8-10].
"""

import numpy as np
from scipy.integrate import quad
from scipy.optimize import fsolve, root


def bcs_leggett_contact(inv_kFa):
    """Continuum BCS-Leggett mean field for a contact interaction, the
    reference [GC10] Sec. II B and the starting point for the pairing
    parameters. kF = 1, EF = 1/2, total density kF^3/(3 pi^2):
        int_0^inf [k^2/(2E) - 1] dk = -pi/(2 a),   int_0^inf k^2 (1 - xi/E) dk = 2/3,
    E = sqrt(xi^2 + Delta^2), xi = k^2/2 - mu. Integrands are written without
    the cancellations of the textbook forms. Returns (mu/EF, Delta/EF);
    unitarity gives (0.5906, 0.6864), the known values."""
    def integrals(mu, D):
        def E(k):
            return np.sqrt((0.5 * k * k - mu) ** 2 + D * D)

        def gap(k):
            e = E(k)
            return (4 * mu * k * k - 4 * mu * mu - 4 * D * D) / (2 * e * (k * k + 2 * e))

        def num(k):
            xi, e = 0.5 * k * k - mu, E(k)
            return k * k * (D * D / (e * (e + xi)) if xi > 0 else 1 - xi / e)
        kc = np.sqrt(2 * mu) if mu > 0 else 0.0
        pts = [kc] if kc > 0 else None
        hi = max(6.0, 4 * kc)
        g = (quad(gap, 0, hi, points=pts, limit=500, epsabs=1e-13)[0]
             + quad(gap, hi, np.inf, limit=500, epsabs=1e-13)[0])
        n = (quad(num, 0, hi, points=pts, limit=500, epsabs=1e-13)[0]
             + quad(num, hi, np.inf, limit=500, epsabs=1e-13)[0])
        return g, n

    def eqs(x):
        g, n = integrals(x[0], np.exp(x[1]))
        return [g + 0.5 * np.pi * inv_kFa, n - 2.0 / 3.0]
    D0 = 8 / np.e**2 * 0.5 * np.exp(0.5 * np.pi * inv_kFa) if inv_kFa < 0 else 0.4
    sol, _, ier, msg = fsolve(eqs, [0.5 if inv_kFa < 0.5 else -0.5, np.log(D0)],
                              xtol=1e-13, full_output=True)
    if ier != 1:
        raise RuntimeError(f"bcs_leggett_contact(1/kFa={inv_kFa}): {msg}")
    return sol[0] / 0.5, np.exp(sol[1]) / 0.5


def bcs_gap_finite_range(potential, kF, n_k=(48, 96, 96), k_max=None, n_r=800, r_max=None,
                         x0=None):
    """Mean-field BCS for a finite-range potential in the continuum, [GC10]
    Eqs. (8)-(10), hbar = m = 1 in the potential's own units:

        Delta(k) = -(1/pi) int dk' k'^2 v(k,k') Delta(k') / E(k'),
        rho = kF^3/(3 pi^2) = (1/(2 pi^2)) int dk k^2 (1 - xi(k)/E(k)),
        v(k,k') = int dr r^2 j0(k r) V(r) j0(k' r),   E = sqrt(xi^2 + Delta^2),  xi = k^2/2 - mu,

    solved for the whole gap function Delta(k) and mu together on a
    Gauss-Legendre k grid dense around kF. A finite-range well needs no
    renormalization.

    Returns dict(Delta_F, mu, EF, k, Delta_k), Delta_F = Delta(kF). A
    zero-range unitary well gives the BCS-Leggett 0.686, 0.591. For Delta/EF
    below ~0.02 raise n_k[1] (the integrand's width at kF is ~Delta/kF).
    x0, a previous result, seeds the solve (continuation along a scan); if
    hybr stalls, Levenberg-Marquardt is tried."""
    V = potential
    mu_r = 1.0 / getattr(V, "range", 1.0 / kF)
    EF = 0.5 * kF**2
    k_hi = k_max if k_max is not None else max(4.0 * kF, kF + 12.0 * mu_r)
    w = 0.5 * kF
    edges = [(0.0, kF - w), (kF - w, kF + w), (kF + w, k_hi)]
    ks, wks = [], []
    for (lo, hi), n in zip(edges, n_k):
        x, wt = np.polynomial.legendre.leggauss(n)
        ks.append(0.5 * (hi - lo) * x + 0.5 * (hi + lo))
        wks.append(0.5 * (hi - lo) * wt)
    k, wk = np.concatenate(ks), np.concatenate(wks)
    r_hi = r_max if r_max is not None else 40.0 / mu_r
    xr, wr = np.polynomial.legendre.leggauss(n_r)
    r = 0.5 * r_hi * (xr + 1.0)
    wr = 0.5 * r_hi * wr

    def j0(x):
        return np.sinc(x / np.pi)
    weight_r = wr * r**2 * np.asarray(V(r), dtype=float)
    Jk = j0(np.outer(k, r))
    vmat = (Jk * weight_r) @ Jk.T
    kern = vmat * (wk * k**2)[None, :] / np.pi
    v_row_F = (j0(kF * r) * weight_r) @ Jk.T
    n_target = kF**3 / (3 * np.pi**2)
    nk = len(k)

    def unpack(x):
        D, m = x[:nk] * EF, x[nk] * EF
        xi = 0.5 * k * k - m
        return D, m, xi, np.sqrt(xi * xi + D * D)

    def resid(x):
        D, m, xi, E = unpack(x)
        dens = np.sum(wk * k * k * (1.0 - xi / E)) / (2 * np.pi**2)
        return np.concatenate([(D + kern @ (D / E)) / EF, [dens / n_target - 1.0]])

    if x0 is None:
        a = V.scattering_length() if hasattr(V, "scattering_length") else -1.0 / kF
        inv = 0.0 if np.isinf(a) else 1.0 / (kF * a)
        try:
            mu0, D0 = bcs_leggett_contact(min(inv, 0.6))
        except RuntimeError:
            mu0, D0 = 1.0, 0.1
        shape = vmat[:, np.argmin(np.abs(k - kF))]
        shape = shape / shape[np.argmin(np.abs(k - kF))]
        x_init = np.concatenate([D0 * shape, [mu0]])
    else:
        # previous solution, rescaled to this kF: Delta/EF and mu/EF on k/kF
        kf0 = np.sqrt(2.0 * x0["EF"])
        x_init = np.concatenate([np.interp(k / kF, x0["k"] / kf0, x0["Delta_k"] / x0["EF"]),
                                 [x0["mu"] / x0["EF"]]])
    sol = root(resid, x_init, method="hybr", options=dict(xtol=1e-11))
    if not sol.success:
        sol = root(resid, x_init, method="lm", options=dict(xtol=1e-12, ftol=1e-12))
        if not sol.success or np.max(np.abs(resid(sol.x))) > 1e-8:
            raise RuntimeError(f"bcs_gap_finite_range(kF={kF}): {sol.message}")
    D, m, xi, E = unpack(sol.x)
    Delta_F = float(-np.sum(v_row_F * wk * k * k * D / E) / np.pi)
    return dict(Delta_F=abs(Delta_F), mu=float(m), EF=EF, k=k, Delta_k=np.abs(D))

"""Analysis F: finite-key penalty on representative links (journal round 1).

Two-decoy bounds of Lim et al. (2014), Eqs. (1)-(5), with the detector model of
link_model_r1. For each link, detector and block size n_X the rate is optimised
over q_X, p_mu1, p_mu2, mu1, mu2. The penalty is relative to the same protocol
with an infinite block, so it contains only the finite-size loss.
"""
import json

import numpy as np
from scipy.optimize import minimize

import config as C
import link_model_r1 as LM
from link_model import binary_entropy as h2, channel_transmittance

EPS_SEC, EPS_COR, MU3 = 1e-10, 1e-15, 2e-4
BLOCKS = (1e7, 1e8, 1e9, 1e10, np.inf)
KM = (10.0, 28.0, 45.0)
MID = dict(alpha=0.21, e_d=0.0225, f_EC=1.135, L0=2.5)
DEVICES = {   # centre of each range (geometric for p_dc and tau)
    "ingaas": dict(eta=0.40, p_dc=6.3e-5, p_ap=0.044, tau=1.73e-8),
    "snspd": dict(eta=0.725, p_dc=3.16e-8, p_ap=0.0, tau=5.92e-9),
}


def _key(x, eta, p_dc, p_ap, e_d, f_EC, n, kappa=None):
    qx, p1, p2, mu1, mu2 = x
    p3 = 1 - p1 - p2
    if not (0 < qx < 1 and min(p1, p2, p3) > 1e-6 and mu1 > mu2 + MU3 and mu2 > 2 * MU3 and mu1 < 1):
        return 0.0, 0.0, 0.0
    k, p = np.array([mu1, mu2, MU3]), np.array([p1, p2, p3])
    D = 1 - (1 - 2 * p_dc) * np.exp(-eta * k)
    R = D * (1 + p_ap)                                # clicks with afterpulses
    err = p_dc + e_d * (1 - np.exp(-eta * k)) + p_ap * D / 2
    big = 1e30 if np.isinf(n) else n
    N = big / (qx ** 2 * (p @ R))
    nx, nz = N * qx ** 2 * p * R, N * (1 - qx) ** 2 * p * R
    mz, mx = N * (1 - qx) ** 2 * p * err, N * qx ** 2 * p * err

    def eps(eps_sec):
        L = np.log(21 / eps_sec) / 2
        pm = lambda c, s: np.exp(k) / p * (c + s * np.sqrt(c.sum() * L))
        t0, t1 = p @ np.exp(-k), p @ (np.exp(-k) * k)

        def singles(c):
            lo, up = pm(c, -1), pm(c, 1)
            s0 = max(0.0, t0 * (mu2 * lo[2] - MU3 * up[1]) / (mu2 - MU3))
            s1 = t1 * mu1 * (lo[1] - up[2] - (mu2 ** 2 - MU3 ** 2) / mu1 ** 2 * (up[0] - s0 / t0)) \
                / (mu1 * (mu2 - MU3) - mu2 ** 2 + MU3 ** 2)
            return s0, max(0.0, s1)

        sx0, sx1 = singles(nx)
        _, sz1 = singles(nz)
        if sx1 <= 0 or sz1 <= 0:
            return 0.0
        v = max(0.0, t1 * (pm(mz, 1)[1] - pm(mz, -1)[2]) / (mu2 - MU3))
        b = v / sz1
        if not 0 < b < 0.5:
            return 0.0
        g = (sx1 + sz1) * (1 - b) * b / (sx1 * sz1 * np.log(2)) * np.log2(
            (sx1 + sz1) / (sx1 * sz1 * (1 - b) * b) * 441 / eps_sec ** 2)
        phi = min(0.5, b + np.sqrt(max(0.0, g)))
        ex = mx.sum() / nx.sum()
        return max(0.0, sx0 + sx1 * (1 - h2(phi)) - nx.sum() * f_EC * h2(ex)
                   - 6 * np.log2(21 / eps_sec) - np.log2(2 / EPS_COR))

    if kappa:                                         # secrecy per bit, as in the paper
        ell = big * 0.1
        for _ in range(8):
            ell = eps(kappa * max(ell, 1))
    else:
        ell = eps(EPS_SEC)
    return ell / N, N, p @ R


def optimise(n, eta, p_dc, p_ap, e_d, f_EC, kappa=None):
    best = (0.0, None)
    for x0 in ((.9, .7, .2, .5, .12), (.8, .5, .3, .45, .15), (.95, .85, .1, .55, .1), (.6, .4, .4, .4, .15)):
        r = minimize(lambda x: -1e3 * _key(x, eta, p_dc, p_ap, e_d, f_EC, n, kappa)[0], x0,
                     method="Nelder-Mead", options=dict(maxiter=6000, maxfev=6000, xatol=1e-7, fatol=1e-12))
        if -r.fun / 1e3 > best[0]:
            best = (-r.fun / 1e3, r.x)
    return best


if __name__ == "__main__":
    # Check: Lim et al. report about 1.75 for n_X = 1e9 against 1e7 at 100 km.
    lim = dict(eta=0.1 * 10 ** -2, p_dc=6e-7, p_ap=.04, e_d=5e-3, f_EC=1.16, kappa=1e-15)
    ratio = optimise(1e9, **lim)[0] / optimise(1e7, **lim)[0]
    print("Lim 2014, R(1e9)/R(1e7) at 100 km: %.2f (published 1.75)" % ratio)
    out = dict(check_ratio=ratio, eps_sec=EPS_SEC, eps_cor=EPS_COR, rows=[])
    for tech, d in DEVICES.items():
        for km in KM:
            eta = d["eta"] * float(channel_transmittance(km, MID["alpha"], MID["L0"]))
            inf = optimise(np.inf, eta, d["p_dc"], d["p_ap"], MID["e_d"], MID["f_EC"])[0]
            for n in BLOCKS[:-1]:
                r, x = optimise(n, eta, d["p_dc"], d["p_ap"], MID["e_d"], MID["f_EC"])
                rate, N, click = _key(x, eta, d["p_dc"], d["p_ap"], MID["e_d"], MID["f_EC"], n)
                live = 1 / (1 + C.F_REP * click * d["tau"] / 2)
                ideal = max(float(LM.secret_key_rate(km, eta_det=d["eta"], p_dc=d["p_dc"], tau_s=d["tau"],
                            p_ap=d["p_ap"], mu=m, **MID)) for m in np.linspace(.2, .8, 61))
                out["rows"].append(dict(tech=tech, km=km, n_X=n, ratio=r / inf, bps=r * C.F_REP * live,
                    block_seconds=N / C.F_REP / live, ideal_asymptotic_bps_q_half=ideal, x=[float(v) for v in x]))
                print(tech, km, "%.0e" % n, "ratio %.3f  %.2e bit/s  block %.2g s  model %.2e" %
                      (r / inf, r * C.F_REP * live, N / C.F_REP / live, ideal))
    json.dump(out, open(C.RESULTS / "r1" / "F_finite_key.json", "w"), indent=1)

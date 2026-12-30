"""Shapley estimator: known linear cases, and the exact conditional redraw."""
import numpy as np
import engine_r1 as E, shapley_r1 as S

rng = np.random.default_rng(3); n = 40000
# Independent linear model: Shapley effects equal variance shares.
a = np.array([1., 2., 3.]); U = rng.random((n, 3))
def rd(m):
    V = U.copy(); V[:, m] = rng.random((n, m.sum())); return V @ a
r = S.effects(U @ a, rd, 3, 50)
assert np.allclose(r["sh"], a**2 / (a**2).sum(), atol=.015), r["sh"]
# Correlated Gaussian pair, Y = X1 + X2 (Owen & Prieur 2017): 1/2 each by symmetry;
# Y = X1 only, rho: Sh2 = rho^2/2.
rho = .8; L = np.linalg.cholesky([[1, rho], [rho, 1]]); X = rng.standard_normal((n, 2)) @ L.T
def rg(m):
    V = X.copy()
    if m.all(): V = rng.standard_normal((n, 2)) @ L.T
    elif m[0]: V[:, 0] = rho * X[:, 1] + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    return V[:, 0]
r = S.effects(X[:, 0], rg, 2, 50)
assert np.allclose(r["sh"], [1 - rho**2 / 2, rho**2 / 2], atol=.015), r["sh"]
# Redrawing any subset must leave the joint law of the physical inputs unchanged.
x = E.parameters(rng.random((n, 10)))
def mom(p):
    q = np.stack([p["eta_det"], np.log10(p["p_dc"]), np.log10(p["tau_s"]), p["p_ap"], p["L0"]], 1)
    q = (q - ref_m) / ref_s
    return np.r_[q.mean(0), (q.T @ q / n)[np.triu_indices(5)], (q**3).mean(0)]
raw = np.stack([x["eta_det"], np.log10(x["p_dc"]), np.log10(x["tau_s"]), x["p_ap"], x["L0"]], 1)
ref_m, ref_s = raw.mean(0), raw.std(0); m0 = mom(x); worst = 0
for u in range(1, 16):
    mask = np.array([(u >> i) & 1 for i in range(4)] + [1, 0, 0, 0, 1], bool)
    z = S.redraw_physical(x, mask, rng)
    for i, k in enumerate(S.PHYS):
        if not mask[i]: assert np.array_equal(z[k], x[k])
    worst = max(worst, np.abs(mom(z) - m0).max())
assert worst < .06, worst
print("PASS shapley; largest moment change %.3f" % worst)

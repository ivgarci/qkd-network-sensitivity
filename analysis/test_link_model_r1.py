"""Tests for link_model_r1.py and the added topologies. No sensitivity output."""
import csv
import numpy as np
import config as C
import link_model as old
import link_model_r1 as new

rng = np.random.default_rng(1)
d = np.linspace(0.0, 260.0, 521)


def draw():
    p = {n: rng.uniform(*b) for n, b, *_ in C.PARAMETERS}
    p["p_dc"] = 10 ** p["p_dc"]
    return p


for _ in range(2000):
    p = draw()
    base = old.secret_key_rate(d, **p)
    assert np.allclose(new.secret_key_rate(d, **p), base, rtol=1e-12, atol=1e-6)
    tau, ap = 10 ** rng.uniform(-9.2, -7), rng.uniform(0, .09)
    r = new.secret_key_rate(d, **p, tau_s=tau, p_ap=ap)
    assert (np.diff(r) <= 1e-6).all(), "rate must fall with length"
    assert (r <= base + 1e-6).all(), "imperfections cannot raise the rate"
    # Registered counts cannot exceed 1/tau per detector.
    assert (r <= new.N_DETECTORS / tau).all()
    per_link = new.secret_key_rate(d, **{**p, "L0": np.full_like(d, p["L0"])}, tau_s=tau, p_ap=ap)
    assert np.allclose(per_link, r)
print("PASS link model: 2000 random configurations")

lo, hi = new.detector_from_quantiles(0, 0, 0, 0, 0), new.detector_from_quantiles(.9, 1, 1, 1, 1)
assert np.allclose(list(lo.values()), [.20, 1.3e-6, 1.5e-9, .014], atol=0)
assert np.allclose(list(hi.values()), [.85, 1e-7, 50e-9, 0.0], atol=0)
top = new.detector_from_quantiles(0, 1, 1, 1, 1)
assert np.allclose(list(top.values()), [.60, 4.7e-4, 200e-9, .148], atol=0)
# Reported GHz-gated 1550 nm devices must be inside the envelope (2 % rounding).
for eta, pdc, tau, pap in [(.30, 2.2e-5, 1.5, .015), (.55, 3.0e-4, 10, .102), (.21, 8.0e-5, 80, .014),
                           (.204, 2.17e-5, 160, .035), (.559, 4.7e-4, 200, .048), (.60, 2.72e-4, 88, .148),
                           (.21, 1.5e-6, 20, .014), (.30, 1.28e-6, 2, .023)]:
    u = (eta - .20) / .40
    a, b = new.detector_from_quantiles(0, u, 0, 0, 0), new.detector_from_quantiles(0, u, 1, 1, 1)
    for k, x in (("p_dc", pdc), ("tau_s", tau * 1e-9), ("p_ap", pap)):
        assert a[k] * .98 <= x <= b[k] * 1.02, (eta, k, x, a[k], b[k])
# Yuan et al. 2018: 4.4 % afterpulsing contributes 2.2 % to the measured QBER.
assert abs(0.5 * .044 / 1.044 - .022) < .002
print("PASS detector mapping")

for k, n, m in (("sanet", 46, 55), ("iris", 50, 64), ("germany50", 50, 88)):
    N, E = ([r for r in csv.reader(open(C.DATA / f"topobench_{k}_{x}.csv", encoding="utf8"))][1:] for x in ("nodes", "edges"))
    ids = {r[0] for r in N}
    assert (len(N), len(E)) == (n, m) and all(r[1] in ids and r[2] in ids for r in E)
print("PASS topologies")

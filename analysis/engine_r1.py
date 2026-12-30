"""Vectorised evaluation and Sobol estimation for the journal round 1 design.

With one parameter vector per network the usable graph is always "the k
shortest links", so every output is a function of k, or a rate at a length
fixed by k. Those functions are tabulated once per topology. Exact, except
global efficiency in mainland Spain, tabulated every 20 links and interpolated.
test_engine_r1.py checks this against network_metrics.evaluate and SALib.
"""
from __future__ import annotations

import csv
import functools

import numpy as np
from SALib.sample import sobol as sobol_sample
from scipy.sparse.csgraph import dijkstra

import config as C
import link_model_r1 as LM
import prefix_metrics
from network_metrics import _symmetric_csr
from topology import Topology, haversine_km, load_topology

TOPOLOGIES = ("cyl", "spain", "sanet", "iris", "germany50")
THRESHOLDS = tuple(m * 10.0 ** k for k in range(3, 7) for m in (1, 2, 5)) + (1e7, 2e7, 3e7)
TABLE_THRESHOLDS = (1e5, 1e6, 5e6, 2e7)
DET = ("u_eta", "u_dc", "u_tau", "u_ap")
CONT = ("alpha", "e_d", "mu", "f_EC", "L0")
NAMES = ("tech",) + DET + CONT
OUT = ("median_skr_log10", "reach_km", "usable_frac", "lcc_frac", "reachable_pairs",
       "global_eff", "bottleneck_log10", "isolated_frac")
BOUNDS = {p[0]: p[1] for p in C.PARAMETERS}


@functools.lru_cache(None)
def topology(key: str, factor: float = 1.0) -> Topology:
    if key in C.SCENARIOS:
        t = load_topology(key)
    else:
        rows = {x: list(csv.reader(open(C.DATA / f"topobench_{key}_{x}.csv", encoding="utf8")))[1:]
                for x in ("nodes", "edges")}
        idx = {r[0]: i for i, r in enumerate(rows["nodes"])}
        lat, lon = (np.array([float(r[c]) for r in rows["nodes"]]) for c in (1, 2))
        u, v = (np.array([idx[r[c]] for r in rows["edges"]]) for c in (1, 2))
        every = np.arange(len(lat))
        t = Topology(key, key, [r[3] for r in rows["nodes"]], lat, lon, u, v,
                     haversine_km(lat, lon)[u, v], every, every)
    t.edge_km = t.edge_km * factor
    return t


@functools.lru_cache(None)
def tables(key: str, factor: float = 1.0) -> dict:
    t = topology(key, factor)
    c = prefix_metrics.build(t)
    n, m = t.n_nodes, t.n_edges
    u, v = t.edge_u[c.order], t.edge_v[c.order]
    step = 20 if m > 10_000 else 1
    ks = np.unique(np.r_[np.arange(0, m, step), m])
    eff = np.zeros(len(ks))
    pairs = len(t.eff_sources) * (n - 1)
    for i, k in enumerate(ks[1:], 1):
        d = dijkstra(_symmetric_csr(n, u[:k], v[:k], c.km[:k]), directed=False, indices=t.eff_sources)
        eff[i] = (1.0 / d[np.isfinite(d) & (d > 0)]).sum() / pairs
    # Bottleneck: tree edges in order of increasing length, with pairs joined.
    parent, size = list(range(n)), [1] * n
    src = [0] * n
    for s in t.bott_sources:
        src[int(s)] = 1

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    cum = np.zeros(m + 1, dtype=np.int64)
    for k in range(1, m + 1):
        a, b = find(int(u[k - 1])), find(int(v[k - 1]))
        cum[k] = cum[k - 1]
        if a != b:
            cum[k] += src[a] * size[b] + src[b] * size[a]
            parent[b] = a
            size[a] += size[b]
            src[a] += src[b]
    lo, hi = np.maximum((cum + 1) // 2, 1), np.maximum(cum // 2 + 1, 1)
    pos = [np.minimum(np.searchsorted(cum, r, side="left") - 1, m - 1) for r in (lo, hi)]
    return dict(km=c.km, lcc_frac=c.lcc_frac, reachable_pairs=c.reachable_pairs,
                isolated_frac=c.isolated_frac, eff=np.interp(np.arange(m + 1), ks, eff),
                bott=pos, defined=cum > 0)


def _tri(u):
    """Quantile of the symmetric triangular law on [0, 1]."""
    return np.where(u < 0.5, np.sqrt(u / 2), 1 - np.sqrt((1 - u) / 2))


def parameters(U, tech=None, shape="uniform", L0=None, ideal=False) -> dict:
    """Unit-cube rows (NAMES order; without `tech` if fixed) -> model inputs."""
    names = NAMES if tech is None else NAMES[1:]
    u = {n: U[:, i] for i, n in enumerate(names)}
    snspd = (u["tech"] >= 0.5) if tech is None else np.full(len(U), tech == "snspd")
    if shape == "triangular":
        u = {n: (x if n == "tech" else _tri(x)) for n, x in u.items()}
    f = lambda b, x: b[0] + (b[1] - b[0]) * x
    pick = lambda d: np.where(snspd, d["snspd"], d["ingaas"])
    eta = pick({k: f(LM.ETA[k], u["u_eta"]) for k in LM.ETA})
    tau = 10 ** pick({k: f(np.log10(LM.TAU_S[k]), u["u_tau"]) for k in LM.TAU_S})
    w = np.clip((eta - LM.ETA_KNOTS[0]) / (LM.ETA_KNOTS[1] - LM.ETA_KNOTS[0]), 0, 1)
    dc = [f(np.log10(k), w) for k in zip(*LM.INGAAS_PDC)]
    ap = [f(k, w) for k in zip(*LM.INGAAS_PAP)]
    if shape == "pdc_uniform":
        p_in, p_sn = f([10 ** x for x in dc], u["u_dc"]), f(LM.SNSPD_PDC, u["u_dc"])
    else:
        p_in, p_sn = 10 ** f(dc, u["u_dc"]), 10 ** f(np.log10(LM.SNSPD_PDC), u["u_dc"])
    out = dict(eta_det=eta, p_dc=np.where(snspd, p_sn, p_in), tau_s=tau,
               p_ap=np.where(snspd, 0.0, f(ap, u["u_ap"])))
    b = dict(BOUNDS, **({"L0": L0} if L0 else {}))
    out.update({n: f(b[n], u[n]) for n in CONT})
    if ideal:
        out["tau_s"] = out["p_ap"] = np.zeros(len(U))
    return out


def surrogate(d_km, alpha, eta_det, p_dc, e_d, mu, f_EC, L0, tau_s, p_ap):
    """Interaction-free link model of the submitted version, same scale rule."""
    raw = lambda d, a, e, p, x, m, f, l: (e * LM.channel_transmittance(d, a, l) * m
                                          * (1 - 2 * x) / f * (1 - p))
    mid = {n: 0.5 * sum(b) for n, b in BOUNDS.items()}
    mid["p_dc"] = 10 ** mid["p_dc"]
    ref = 28.0
    k = LM.secret_key_rate(ref, **mid) / raw(ref, *(mid[n] for n in C.PARAM_NAMES))
    return k * raw(d_km, alpha, eta_det, p_dc, e_d, mu, f_EC, L0)


def evaluate(key, par, thresholds=THRESHOLDS, factor=1.0, rate=LM.secret_key_rate) -> dict:
    """Outputs {(name, r_min): array}; the median SKR has r_min = None."""
    T = tables(key, factor)
    km, m, n = T["km"], len(T["km"]), len(par["mu"])
    at = lambda i: rate(km[i], **par)
    res = {("median_skr_log10", None): np.log10(1 + 0.5 * (at((m - 1) // 2) + at(m // 2)))}
    for r in thresholds:
        lo, hi = np.zeros(n, int), np.full(n, m)      # usable count lies in [lo, hi]
        while (lo < hi).any():
            mid = (lo + hi + 1) // 2
            ok = at(np.maximum(mid - 1, 0)) >= r
            lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid - 1)
            hi = np.maximum(hi, lo)
        k = lo
        res["reach_km", r] = np.where(k > 0, km[np.maximum(k - 1, 0)], 0.0)
        res["usable_frac", r] = k / m
        for name in ("lcc_frac", "reachable_pairs", "isolated_frac"):
            res[name, r] = T[name][k]
        res["global_eff", r] = T["eff"][k]
        med = 0.5 * (at(T["bott"][0][k]) + at(T["bott"][1][k]))
        res["bottleneck_log10", r] = np.where(T["defined"][k], np.log10(1 + med), 0.0)
    return res


def design(dim: int, n_base: int, seed: int = C.SEED) -> np.ndarray:
    problem = dict(num_vars=dim, names=[str(i) for i in range(dim)], bounds=[[0, 1]] * dim)
    return sobol_sample.sample(problem, n_base, calc_second_order=False, seed=seed)


def sobol(Y: np.ndarray, dim: int, n_boot=1000, seed=C.SEED) -> dict:
    """S1 (Saltelli 2010), ST (Jansen) and share I for each column of Y.

    Same estimators and normalisation as SALib; half-widths are 1.96 bootstrap
    standard deviations. Constant columns give NaN.
    """
    n = len(Y) // (dim + 2)
    sd = Y.std(0)
    ok = sd > 1e-12
    Z = np.where(ok, (Y - Y.mean(0)) / np.where(ok, sd, 1), np.nan).reshape(n, dim + 2, -1)
    A, AB, B = Z[:, 0], Z[:, 1:-1], Z[:, -1]
    num1 = (B[:, None] * (AB - A[:, None])).reshape(n, -1)
    numT = (0.5 * (A[:, None] - AB) ** 2).reshape(n, -1)
    m1, m2 = 0.5 * (A + B), 0.5 * (A ** 2 + B ** 2)

    def est(W):
        var = W @ m2 - (W @ m1) ** 2
        return tuple((W @ x).reshape(len(W), dim, -1) / var[:, None] for x in (num1, numT))

    s1, st = est(np.full((1, n), 1 / n))
    rng = np.random.default_rng(seed)
    b1, bt = est(rng.multinomial(n, np.full(n, 1 / n), size=n_boot) / n)
    share = 1 - b1.sum(1)
    return dict(S1=s1[0], ST=st[0], S1_hw=1.96 * b1.std(0, ddof=1), ST_hw=1.96 * bt.std(0, ddof=1),
                I=1 - s1[0].sum(0), I_lo=np.quantile(share, .025, 0), I_hi=np.quantile(share, .975, 0),
                sd=sd, share=share)

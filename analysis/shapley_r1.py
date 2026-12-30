"""Shapley effects over all input subsets (journal round 1, analyses E and X).

c(u) = E[Var(Y | X_~u)] / Var(Y). Given an outer draw x, X_~u is kept and X_u is
redrawn from its conditional law; half the squared difference of the two outputs
is an unbiased estimate of c(u) Var(Y). Shapley effects follow from c exactly.
"""
from __future__ import annotations

from math import comb

import numpy as np

import config as C
import engine_r1 as E
import link_model_r1 as LM

PHYS = ("eta_det", "p_dc", "tau_s", "p_ap") + E.CONT


def effects(y0, redraw, d, n_boot=500, seed=C.SEED):
    """redraw(mask) -> outputs after redrawing the inputs in the boolean mask."""
    n = len(y0)
    W = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot) / n
    W = np.vstack([np.full(n, 1 / n), W])
    var = W @ y0 ** 2 - (W @ y0) ** 2
    c = np.zeros((2 ** d, n_boot + 1))
    for u in range(1, 2 ** d):
        mask = np.array([(u >> i) & 1 for i in range(d)], bool)
        c[u] = W @ (0.5 * (y0 - redraw(mask)) ** 2) / var
    sh = np.zeros((d, n_boot + 1))
    for u in range(2 ** d):
        k = bin(u).count("1")
        for i in range(d):
            if not (u >> i) & 1:
                sh[i] += (c[u | (1 << i)] - c[u]) / (d * comb(d - 1, k))
    total = np.array([c[1 << i] for i in range(d)])   # E[Var(Y | all others)]
    return dict(sh=sh[:, 0], lo=np.quantile(sh[:, 1:], .025, 1), hi=np.quantile(sh[:, 1:], .975, 1),
                total=total[:, 0], full=c[2 ** d - 1, 0])


# --- E: independent inputs conditioned on the existence of a usable link ------
def conditional_capacity(key, r, tech=None, n=4096, seed=C.SEED):
    rng = np.random.default_rng(seed)
    d = 10 if tech is None else 9

    def f(U):
        res = E.evaluate(key, E.parameters(U, tech), (r,))
        return res["bottleneck_log10", r]

    U, y, tried = np.empty((0, d)), np.empty(0), 0
    while len(U) < n:
        V = rng.random((n, d)); fv = f(V); ok = fv > 0
        tried += n
        U, y = np.vstack([U, V[ok]]), np.r_[y, fv[ok]]
        if tried > 20 * n:
            return None
    p_exist = len(U) / tried
    if p_exist < 0.05:                                # redraws too rare to be practical
        return None
    U, y = U[:n], y[:n]

    def redraw(mask):
        out, todo = np.empty(n), np.arange(n)
        for _ in range(100_000):
            V = U[todo].copy()
            V[:, mask] = rng.random((len(todo), mask.sum()))
            fv = f(V); ok = fv > 0
            out[todo[ok]] = fv[ok]
            todo = todo[~ok]
            if not len(todo):
                return out
            if len(todo) < 200:                       # keep the vectors long
                rep = np.repeat(todo, 50)
                V = U[rep].copy()
                V[:, mask] = rng.random((len(rep), mask.sum()))
                fv = f(V)
                for t in todo:
                    hit = np.flatnonzero((rep == t) & (fv > 0))
                    if len(hit):
                        out[t] = fv[hit[0]]
                        todo = todo[todo != t]
                if not len(todo):
                    return out
        raise RuntimeError("no accepted redraw")
    return dict(effects(y, redraw, d), p_exist=p_exist, names=E.NAMES if tech is None else E.NAMES[1:])


# --- X: physical inputs under their joint distribution ------------------------
def _dc_bounds(eta):
    w = np.clip((eta - LM.ETA_KNOTS[0]) / (LM.ETA_KNOTS[1] - LM.ETA_KNOTS[0]), 0, 1)
    dc = [np.log10(a) + (np.log10(b) - np.log10(a)) * w for a, b in zip(*LM.INGAAS_PDC)]
    ap = [a + (b - a) * w for a, b in zip(*LM.INGAAS_PAP)]
    return dc, ap


def redraw_physical(x, mask, rng):
    """Exact draw of the masked physical inputs given the kept ones."""
    n = len(x["mu"])
    m = dict(zip(PHYS, mask))
    z = {k: v.copy() for k, v in x.items()}
    lt = {k: np.log10(v) for k, v in LM.TAU_S.items()}
    if m["eta_det"]:
        sn = x["eta_det"] >= LM.ETA["snspd"][0]
        if m["p_dc"] and m["p_ap"]:                   # technology not fixed by them
            if m["tau_s"]:
                sn = rng.random(n) < 0.5
            else:
                t = np.log10(x["tau_s"])
                w = {k: ((t >= b[0]) & (t <= b[1])) / (b[1] - b[0]) for k, b in lt.items()}
                sn = rng.random(n) < w["snspd"] / (w["snspd"] + w["ingaas"])
        eta = np.where(sn, rng.uniform(*LM.ETA["snspd"], n), np.nan)
        todo = np.flatnonzero(~sn)
        while len(todo):                              # rejection for InGaAs/InP
            e = rng.uniform(*LM.ETA["ingaas"], len(todo))
            dc, ap = _dc_bounds(e)
            acc = np.ones(len(todo))
            if not m["p_dc"]:
                v = np.log10(x["p_dc"][todo]); wd = dc[1] - dc[0]
                acc *= ((v >= dc[0]) & (v <= dc[1])) * (np.log10(4.7 / 2.7) / wd)
            if not m["p_ap"]:
                v = x["p_ap"][todo]; wd = ap[1] - ap[0]
                acc *= ((v >= ap[0]) & (v <= ap[1])) * (0.030 / wd)
            ok = rng.random(len(todo)) < acc
            eta[todo[ok]] = e[ok]
            todo = todo[~ok]
        z["eta_det"] = eta
    sn = z["eta_det"] >= LM.ETA["snspd"][0]
    dc, ap = _dc_bounds(z["eta_det"])
    pick = lambda s, i: np.where(sn, s, i)
    if m["p_dc"]:
        b = np.log10(LM.SNSPD_PDC)
        z["p_dc"] = 10 ** rng.uniform(pick(b[0], dc[0]), pick(b[1], dc[1]))
    if m["tau_s"]:
        z["tau_s"] = 10 ** rng.uniform(*(pick(lt["snspd"][i], lt["ingaas"][i]) for i in (0, 1)))
    if m["p_ap"]:
        z["p_ap"] = rng.uniform(pick(0, ap[0]), pick(0, ap[1]))
    for k in E.CONT:
        if m[k]:
            z[k] = rng.uniform(*E.BOUNDS[k], n)
    return z


def physical(key, thresholds, outputs, n=4096, seed=C.SEED):
    rng = np.random.default_rng(seed)
    x = E.parameters(rng.random((n, 10)))
    cols = [("median_skr_log10", None)] + [(o, r) for r in thresholds for o in outputs]
    f = lambda p: np.stack([E.evaluate(key, p, thresholds)[c] for c in cols], 1)
    y0, d = f(x), len(PHYS)
    cache = {}
    def redraw(j):
        def g(mask):
            k = mask.tobytes()
            if k not in cache:
                cache[k] = f(redraw_physical(x, mask, rng))
            return cache[k][:, j]
        return g
    return {c: (effects(y0[:, j], redraw(j), d) if y0[:, j].std() > 1e-12 else None)
            for j, c in enumerate(cols)}

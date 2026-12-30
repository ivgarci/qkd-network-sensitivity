"""Run the homogeneous analyses of EXPERIMENT_DESIGN_R1.md for one topology.

Run:  .venv/bin/python analysis/run_r1.py <topology> [ids...]
Writes results/r1/<id>_<topology>.json (one record per output and threshold).
"""
import json
import sys
import time

import numpy as np

import config as C
import engine_r1 as E
import shapley_r1 as S

OUTDIR = C.RESULTS / "r1"
SETS = {   # id: (tech, options for parameters(), N, evaluate options, thresholds)
    "P": (None, {}, 4096, {}, E.THRESHOLDS),
    "Gi": ("ingaas", {}, 4096, {}, E.THRESHOLDS),
    "Gs": ("snspd", {}, 4096, {}, E.THRESHOLDS),
    "B": (None, {"ideal": True}, 4096, {}, E.THRESHOLDS),
    "Bi": ("ingaas", {"ideal": True}, 4096, {}, E.TABLE_THRESHOLDS),
    "Bs": ("snspd", {"ideal": True}, 4096, {}, E.TABLE_THRESHOLDS),
    "S": (None, {}, 4096, {"rate": E.surrogate}, E.THRESHOLDS),
    "Si": ("ingaas", {}, 4096, {"rate": E.surrogate}, E.THRESHOLDS),
    "Ss": ("snspd", {}, 4096, {"rate": E.surrogate}, E.THRESHOLDS),
}
for t, tag in ((None, ""), ("ingaas", "i"), ("snspd", "s")):
    SETS["L1" + tag] = (t, {"L0": (0.5, 2.0)}, 1024, {}, E.TABLE_THRESHOLDS)
    SETS["L2" + tag] = (t, {"L0": (2.0, 6.0)}, 1024, {}, E.TABLE_THRESHOLDS)
    SETS["D1" + tag] = (t, {"shape": "triangular"}, 1024, {}, E.TABLE_THRESHOLDS)
    SETS["D2" + tag] = (t, {"shape": "pdc_uniform"}, 1024, {}, E.TABLE_THRESHOLDS)
    SETS["R" + tag] = (t, {}, 1024, {"factor": 1.3}, E.TABLE_THRESHOLDS)
    SETS["R16" + tag] = (t, {}, 1024, {"factor": 1.6}, E.TABLE_THRESHOLDS)


def r4(x):
    return [None if not np.isfinite(v) else round(float(v), 5) for v in np.atleast_1d(x)]


def analyse(Y, cols, dim, names):
    s = E.sobol(Y, dim)
    rows = Y.reshape(len(Y) // (dim + 2), dim + 2, -1)[:, [0, -1]].reshape(-1, Y.shape[1])
    recs = []
    for j, (out, r) in enumerate(cols):
        y = rows[:, j]
        rec = dict(output=out, r_min=r, inputs=list(names), S1=r4(s["S1"][:, j]), S1_hw=r4(s["S1_hw"][:, j]),
                   ST=r4(s["ST"][:, j]), ST_hw=r4(s["ST_hw"][:, j]), I=r4(s["I"][j])[0],
                   I_lo=r4(s["I_lo"][j])[0], I_hi=r4(s["I_hi"][j])[0], sd=float(s["sd"][j]),
                   mean=float(y.mean()), q=[float(v) for v in np.quantile(y, (0, .05, .25, .5, .75, .95, 1))])
        if out == "lcc_frac":
            rec.update(full=float((y > 1 - 1e-12).mean()), above95=float((y > .95).mean()),
                       below05=float((y < .05).mean()))
        if out == "usable_frac":
            rec.update(no_link=float((y == 0).mean()), all_links=float((y > 1 - 1e-12).mean()))
        recs.append(rec)
    return recs, s["share"]


def run(key, ids):
    shares, cache = {}, {}
    for a in ids:
        t0 = time.time()
        if a in SETS:
            tech, opt, n, ev, thr = SETS[a]
            dim, names = (10, E.NAMES) if tech is None else (9, E.NAMES[1:])
            U = E.design(dim, n)
            par = E.parameters(U, tech, **opt)
            res = E.evaluate(key, par, thr, **ev)
            # existence of a usable link, and full connection
            for r in thr:
                res["exists", r] = (res["usable_frac", r] > 0).astype(float)
                res["connected", r] = (res["lcc_frac", r] > 1 - 1e-12).astype(float)
            cols = list(res)
            recs, sh = analyse(np.stack([res[c] for c in cols], 1), cols, dim, names)
            if a in ("P", "Gi", "Gs"):
                shares[a] = (cols, sh, [q["I"] for q in recs])
            if a in ("S", "Si", "Ss"):              # paired: same rows, same resamples
                base = {"S": "P", "Si": "Gi", "Ss": "Gs"}[a]
                if base in shares:
                    assert shares[base][0] == cols
                    d = shares[base][1] - sh
                    lo, hi = np.quantile(d, (.025, .975), axis=0)
                    for q, i0, l, h in zip(recs, shares[base][2], lo, hi):
                        if i0 is not None and q["I"] is not None:
                            q.update(dI=round(i0 - q["I"], 5), dI_lo=float(l), dI_hi=float(h))
        elif a in ("E", "Ei", "Es"):
            tech = {"E": None, "Ei": "ingaas", "Es": "snspd"}[a]
            recs = []
            for r in E.TABLE_THRESHOLDS:
                q = S.conditional_capacity(key, r, tech)
                recs.append(dict(r_min=r, output="capacity_given_exists", empty=q is None))
                if q:
                    recs[-1].update(inputs=list(q["names"]), p_exist=q["p_exist"], sh=r4(q["sh"]),
                                    lo=r4(q["lo"]), hi=r4(q["hi"]), full=q["full"])
        elif a == "X":
            recs = []
            for (o, r), q in S.physical(key, E.TABLE_THRESHOLDS, ("usable_frac", "lcc_frac")).items():
                recs.append(dict(output=o, r_min=r, inputs=list(S.PHYS), constant=q is None))
                if q:
                    recs[-1].update(sh=r4(q["sh"]), lo=r4(q["lo"]), hi=r4(q["hi"]), full=q["full"])
        json.dump(recs, open(OUTDIR / f"{a}_{key}.json", "w"), indent=0)
        print(key, a, "%.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    ids = sys.argv[2:] or list(SETS) + ["E", "Ei", "Es", "X"]
    run(sys.argv[1], ids)

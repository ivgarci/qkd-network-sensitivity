"""Analysis H: per-link deviations in alpha, e_d and L0.

Run:  .venv/bin/python analysis/heterogeneity_r1.py <topology> <sd fraction> <field> <workers> [tech]
Link value = network value + sd * range * z_link, reflected at the bounds; z is
drawn once per field and is the same in every row, so it adds no noise to the indices.
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import config as C
import engine_r1 as E
import link_model_r1 as LM
import network_metrics as NM
from run_r1 import OUTDIR, analyse

KEY, FRAC, FIELD, WORKERS = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
TECH = sys.argv[5] if len(sys.argv) > 5 else None
N = 1024
VARIED = ("alpha", "e_d", "L0")
TOPO = E.topology(KEY)
Z = np.random.default_rng([C.SEED, FIELD]).standard_normal((3, TOPO.n_edges))
DIM = 10 if TECH is None else 9
PAR = E.parameters(E.design(DIM, N), TECH)
# Mainland Spain: only the outputs that need no shortest paths (run time).
LIGHT = KEY == "spain"
OUTS = ("usable_frac", "lcc_frac", "isolated_frac") if LIGHT else E.OUT[1:]
COLS = [("median_skr_log10", None)] + [(o, r) for r in E.TABLE_THRESHOLDS for o in OUTS]


def light(skr, r):
    keep = skr >= r
    n = TOPO.n_nodes
    u, v = TOPO.edge_u[keep], TOPO.edge_v[keep]
    _, lab = connected_components(coo_matrix((np.ones(len(u)), (u, v)), (n, n)), directed=False)
    deg = np.bincount(np.r_[u, v], minlength=n)
    return dict(usable_frac=keep.mean(), lcc_frac=np.bincount(lab).max() / n, isolated_frac=(deg == 0).mean())


def reflect(x, lo, hi):
    w = hi - lo
    y = np.mod(x - lo, 2 * w)
    return lo + np.where(y > w, 2 * w - y, y)


def row(i):
    p = {k: v[i] for k, v in PAR.items()}
    for z, k in zip(Z, VARIED):
        lo, hi = E.BOUNDS[k]
        p[k] = reflect(p[k] + FRAC * (hi - lo) * z, lo, hi)
    skr = LM.secret_key_rate(TOPO.edge_km, **p)
    res = {("median_skr_log10", None): np.log10(1 + np.median(skr))}
    prev_mask, prev = None, None
    for r in E.TABLE_THRESHOLDS:
        mask = skr >= r
        if prev_mask is None or (mask != prev_mask).any():
            prev = light(skr, r) if LIGHT else NM.evaluate(TOPO, skr, r)
            prev_mask = mask
        res.update({(o, r): v for o, v in prev.items()})
    return [res[c] for c in COLS]


if __name__ == "__main__":
    t0 = time.time()
    tag = f"H{int(FRAC * 100)}{ {None: '', 'ingaas': 'i', 'snspd': 's'}[TECH] }_f{FIELD}_{KEY}"
    if (OUTDIR / f"{tag}.json").exists():
        sys.exit(f"{tag} exists, skipped")
    with Pool(WORKERS) as pool:
        Y = np.array(pool.map(row, range(len(PAR["mu"])), chunksize=16))
    recs, _ = analyse(Y, COLS, DIM, E.NAMES[-DIM:])
    json.dump(recs, open(OUTDIR / f"{tag}.json", "w"), indent=0)
    print(tag, "%.0f s" % (time.time() - t0), flush=True)

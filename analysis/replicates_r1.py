"""Convergence and seed replicates of the principal and within-technology indices.

S_LCC and median rate at the table thresholds: five scrambled designs at N = 4096 and
base sizes 1024-8192. Run:  .venv/bin/python analysis/replicates_r1.py <topology>
"""
import json
import sys

import numpy as np

import config as C
import engine_r1 as E

key = sys.argv[1]
COLS = [("median_skr_log10", None)] + [("lcc_frac", r) for r in E.TABLE_THRESHOLDS]
out = []
for tag, tech in (("P", None), ("Gi", "ingaas"), ("Gs", "snspd")):
    dim = 10 if tech is None else 9
    for n, seed in [(4096, C.SEED + i) for i in range(5)] + [(m, C.SEED) for m in (1024, 2048, 8192)]:
        res = E.evaluate(key, E.parameters(E.design(dim, n, seed), tech), E.TABLE_THRESHOLDS)
        s = E.sobol(np.stack([res[c] for c in COLS], 1), dim, n_boot=200)
        for j, (o, r) in enumerate(COLS):
            out.append(dict(set=tag, N=n, seed=seed, output=o, r_min=r, inputs=list(E.NAMES[-dim:]),
                            ST=np.nan_to_num(s["ST"][:, j]).tolist(), ST_hw=np.nan_to_num(s["ST_hw"][:, j]).tolist()))
json.dump(out, open(C.RESULTS / "r1" / f"C_{key}.json", "w"))

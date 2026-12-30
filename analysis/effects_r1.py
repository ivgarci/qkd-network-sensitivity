"""Mean S_LCC as detector effects and finite-key loss are added one at a time.

Finite key: every rate is multiplied by the ratio found on the 28 km link for
n_X = 1e9 (finite_key_r1.py), the same for all links and devices of a technology.
Run:  .venv/bin/python analysis/effects_r1.py <topology>
"""
import json
import sys

import numpy as np

import config as C
import engine_r1 as E
import link_model_r1 as LM

key = sys.argv[1]
F = {(q["tech"], q["km"], q["n_X"]): q["ratio"] for q in json.load(open(C.RESULTS / "r1" / "F_finite_key.json"))["rows"]}
out = []
for tech in ("ingaas", "snspd"):
    p = E.parameters(E.design(9, 4096), tech)
    z = np.zeros(len(p["mu"]))
    for lab, ch, fac in (("none", dict(tau_s=z, p_ap=z), 1), ("afterpulsing", dict(tau_s=z), 1), ("dead_time", dict(p_ap=z), 1),
                         ("both", {}, 1), ("both_finite_1e9", {}, F[tech, 28.0, 1e9]), ("both_finite_1e7", {}, F[tech, 28.0, 1e7])):
        rate = lambda d, **k: fac * LM.secret_key_rate(d, **k)
        y = E.evaluate(key, dict(p, **ch), (1e3, 1e5, 1e6, 5e6), rate=rate)
        for r in (1e3, 1e5, 1e6, 5e6):
            s = y["lcc_frac", r]
            out.append(dict(tech=tech, model=lab, r_min=r, mean=float(s.mean()), full=float((s > 1 - 1e-12).mean()),
                            no_link=float((y["usable_frac", r] == 0).mean())))
json.dump(out, open(C.RESULTS / "r1" / f"A_{key}.json", "w"), indent=0)

"""Map M and direction of the detector effects (journal round 1).

Map: S_LCC at R_min over eta_det and tau, other inputs at the centre of their range,
for an SNSPD-like and an InGaAs/InP-like noise level. Direction: conditional means
over the quantiles of the principal design.
Run:  .venv/bin/python analysis/map_r1.py
"""
import json

import numpy as np

import config as C
import engine_r1 as E
import link_model_r1 as LM

MID = {n: 0.5 * sum(E.BOUNDS[n]) for n in E.CONT}
KEYS = [k for k in E.TOPOLOGIES if k != "spain"]


def ingaas_centre(eta):
    w = np.clip((eta - LM.ETA_KNOTS[0]) / (LM.ETA_KNOTS[1] - LM.ETA_KNOTS[0]), 0, 1)
    dc = sum(np.log10(k[0]) * (1 - w) + np.log10(k[1]) * w for k in zip(*LM.INGAAS_PDC)) / 2
    ap = sum(k[0] * (1 - w) + k[1] * w for k in zip(*LM.INGAAS_PAP)) / 2
    return 10 ** dc, ap


if __name__ == "__main__":
    out = {"map": {}, "trend": {}, "ingaas_centre": []}
    eta, tau = np.linspace(.20, .85, 66), np.logspace(np.log10(.7), np.log10(200), 60)
    g, t = (x.ravel() for x in np.meshgrid(eta, tau * 1e-9, indexing="ij"))
    one = np.ones(len(g))
    par = {n: MID[n] * one for n in E.CONT}
    for noise, dc, ap in (("low", 3.16e-8 * one, 0 * one), ("ingaas", *ingaas_centre(g))):
        for key in ("cyl", "sanet"):
            y = E.evaluate(key, dict(par, eta_det=g, tau_s=t, p_dc=dc, p_ap=ap), (1e6, 5e6))
            for r in (1e6, 5e6):
                out["map"][f"{key}_{noise}_{r:.0e}"] = y["lcc_frac", r].reshape(66, 60).round(4).tolist()
    out["eta"], out["tau_ns"] = eta.tolist(), tau.tolist()
    # Direction: conditional means in ten quantile bins.
    for tech in ("ingaas", "snspd"):
        U = E.design(9, 4096)
        p = E.parameters(U, tech)
        for key in KEYS:
            y = E.evaluate(key, p, E.TABLE_THRESHOLDS)
            for i, n in enumerate(E.NAMES[1:]):
                b = np.minimum((U[:, i] * 10).astype(int), 9)
                for r in E.TABLE_THRESHOLDS:
                    out["trend"][f"{tech}_{key}_{n}_{r:.0e}"] = [float(y["lcc_frac", r][b == j].mean()) for j in range(10)]
        km = np.array([10., 28., 45.])
        for d in km:
            k = E.LM.secret_key_rate(d, **p)
            print(tech, d, "zero-key share %.3f" % (k == 0).mean(), "median %.2e" % np.median(k), "q5-95 %.2e %.2e" % tuple(np.quantile(k, (.05, .95))))
    for e in np.arange(.20, .601, .05):                # one device at the centre of its envelope
        dc, ap = ingaas_centre(e)
        r = [float(LM.secret_key_rate(d, eta_det=e, p_dc=dc, tau_s=np.sqrt(1.5 * 200) * 1e-9, p_ap=ap, **MID)) for d in (10, 28, 45)]
        r0 = [float(LM.secret_key_rate(d, eta_det=e, p_dc=dc, tau_s=0, p_ap=0, **MID)) for d in (10, 28, 45)]
        out["ingaas_centre"].append([float(e), float(dc), float(ap)] + r + r0)
        print("eta %.2f pdc %.1e pap %.3f" % (e, dc, ap), "bit/s 10/28/45 km: %.2e %.2e %.2e | no tau, p_ap: %.2e %.2e %.2e" % (*r, *r0))
    for key in ("cyl", "sanet"):
        for tech in ("ingaas", "snspd"):
            for n in ("u_eta", "u_ap", "u_tau", "e_d"):
                for r in ("1e+06", "5e+06"):
                    print(key, tech, n, r, np.round(out["trend"][f"{tech}_{key}_{n}_{r}"], 2))
    json.dump(out, open(C.RESULTS / "r1" / "M_map.json", "w"))

"""Write the result tables of the revised manuscript from results/r1/.

Run:  .venv/bin/python analysis/tables_r1.py [tex files]
Replaces the text between "% BEGIN name" and "% END name" in each file and prints
the counts of the robustness table.
"""
import json
import re
import sys

import numpy as np

import config as C
from make_figures_r1 import SYM, TOPO, load, resolved

KEYS = list(TOPO)
TAB = (1e5, 1e6, 5e6, 2e7)
EXP = {1e5: "$10^5$", 1e6: "$10^6$", 5e6: r"$5\times10^6$", 2e7: r"$2\times10^7$"}
GROUPS = (("P", ""), ("Gi", "i"), ("Gs", "s"))
CONTROLS = (("L1", "L01"), ("L2", "L02"), ("D1", "tri"), ("D2", "pdc"), ("R", "r13"), ("R16", "r16"),
            ("H10", "h10"), ("H25", "h25"))


def get(a, k, out, r):
    q = [x for x in load(a, k) if x["output"] == out and x["r_min"] == r]
    return q[0] if q else None


def tied(q, a, b):
    """a is ahead of b or their 95 % intervals overlap."""
    return q["ST"][a] + q["ST_hw"][a] >= q["ST"][b] - q["ST_hw"][b]


def ranking(q, n=3):
    if q is None:
        return "--"
    if q["ST"][0] is None or q["sd"] < 1e-12:
        return "constant"
    if not resolved(q):
        return "unresolved"
    o = np.argsort([-x for x in q["ST"]])[:n]
    s = ""
    for j, i in enumerate(o):
        sep = "" if j == 0 else (r"\,=\," if tied(q, i, o[j - 1]) else r"\,>\,")
        s += sep + SYM[q["inputs"][i]].strip("$") + r"\,%.2f" % q["ST"][i]
    return f"${s}$"


def conn():
    out = []
    for k in KEYS:
        for j, r in enumerate(TAB):
            row = [TOPO[k] if j == 0 else "", EXP[r]]
            for a in ("Gi", "Gs"):
                q, u = get(a, k, "lcc_frac", r), get(a, k, "usable_frac", r)
                row += ["%.3f" % q["mean"], "%.1f" % (100 * q["full"]), "%.1f" % (100 * u["no_link"])]
            out.append(" & ".join(row) + r"\\")
        out.append(r"\addlinespace")
    return "\n".join(out[:-1])


def rank():
    out = []
    for a, lab in (("P", "@mixed"), ("Gi", "@ingaas"), ("Gs", "@snspd")):
        out.append(r"\multicolumn{4}{l}{\textit{%s}}\\" % lab)
        for k in KEYS:
            out.append(" & ".join([TOPO[k], ranking(get(a, k, "median_skr_log10", None))]
                                  + [ranking(get(a, k, "lcc_frac", r)) for r in (1e6, 5e6)]) + r"\\")
        out.append(r"\midrule")
    return "\n".join(out[:-1])


def kept(base, q):
    """(resolved, first kept or tied, first two kept or tied)."""
    if not resolved(q):
        return False, False, False
    i, j = np.argsort([-x for x in base["ST"]])[:2]
    m = range(len(q["ST"]))
    first = all(tied(q, i, x) for x in m)
    return True, first, first and all(tied(q, j, x) for x in m if x != i)


def robust():
    out, tot = [], np.zeros(3, int)
    for c, lab in CONTROLS:
        row = ["@" + lab]
        for a, t in GROUPS:
            n = f1 = f2 = u = 0
            for k in KEYS:
                for o, r in [("median_skr_log10", None)] + [("lcc_frac", r) for r in TAB]:
                    b = get(a, k, o, r)
                    if not resolved(b):
                        continue
                    for name in ([c + t] if c[0] != "H" else [f"{c}{t}_f{f}" for f in range(5)]):
                        q = get(name, k, o, r)
                        if q is None:
                            continue
                        z = kept(b, q)
                        u += not z[0]
                        if z[0]:
                            n, f1, f2 = n + 1, f1 + z[1], f2 + z[2]
            tot += (n, f1, f2)
            row.append("--" if n == 0 else f"{f1}/{f2}/{n}" + (f" ({u})" if u else ""))
        out.append(" & ".join(row) + r"\\")
    print("robustness totals: resolved %d, first kept %d, first two kept %d" % tuple(tot))
    return "\n".join(out)


def finite():
    d = json.load(open(C.RESULTS / "r1" / "F_finite_key.json"))["rows"]
    out = []
    for t, lab in (("ingaas", "InGaAs/InP"), ("snspd", "SNSPD")):
        for km in (10.0, 28.0, 45.0):
            q = [x for x in d if x["tech"] == t and x["km"] == km]
            ideal = q[0]["ideal_asymptotic_bps_q_half"] / 1e6
            row = [lab if km == 10 else "", "%.0f" % km, "%.2f" % ideal]
            row += ["%.2f" % x["ratio"] for x in q] + ["%.2f" % (x["bps"] / 1e6) for x in q if x["n_X"] in (1e7, 1e9)]
            row.append("%.0f" % [x["block_seconds"] for x in q if x["n_X"] == 1e9][0])
            out.append(" & ".join(row) + r"\\")
        out.append(r"\addlinespace")
    return "\n".join(out[:-1])


def shap():
    out = []
    for k in KEYS:
        row = [TOPO[k]]
        for o, r in (("median_skr_log10", None), ("lcc_frac", 1e6), ("lcc_frac", 5e6)):
            q = get("X", k, o, r)
            if q is None or not q.get("sh"):
                row.append("--")
                continue
            i = np.argsort([-x for x in q["sh"]])[:4]
            row.append(", ".join("%s %.2f" % (SYM[q["inputs"][j]], q["sh"][j]) for j in i))
        out.append(" & ".join(row) + r"\\")
    return "\n".join(out)


def effect():
    out = []
    for k in KEYS:
        d = {(q["tech"], q["model"], q["r_min"]): q["mean"] for q in json.load(open(C.RESULTS / "r1" / f"A_{k}.json"))}
        for j, r in enumerate((1e6, 5e6)):
            row = [TOPO[k] if j == 0 else "", EXP[r]]
            row += ["%.2f" % d["ingaas", m, r] for m in ("none", "afterpulsing", "both", "both_finite_1e9")]
            row += ["%.2f" % d["snspd", m, r] for m in ("none", "both", "both_finite_1e9")]
            out.append(" & ".join(row) + r"\\")
    return "\n".join(out)


WORDS = {
    "en": {"@mixed": "Both technologies (10 inputs)", "@ingaas": "InGaAs/InP (9 inputs)", "@snspd": "SNSPD (9 inputs)",
           "@L01": "$L_0$ 0.5--2 dB", "@L02": "$L_0$ 2--6 dB", "@tri": "Triangular priors", "@pdc": r"$p_{\mathrm{dc}}$ uniform",
           "@r13": r"Route factor 1.3", "@r16": "Route factor 1.6", "@h10": r"Links differ, 10\%", "@h25": r"Links differ, 25\%"},
    "es": {"@mixed": "Ambas tecnologías (10 entradas)", "@ingaas": "InGaAs/InP (9 entradas)", "@snspd": "SNSPD (9 entradas)",
           "@L01": "$L_0$ 0.5--2 dB", "@L02": "$L_0$ 2--6 dB", "@tri": "Distribuciones triangulares", "@pdc": r"$p_{\mathrm{dc}}$ uniforme",
           "@r13": "Factor de ruta 1.3", "@r16": "Factor de ruta 1.6", "@h10": r"Enlaces distintos, 10\%", "@h25": r"Enlaces distintos, 25\%",
           "Mainland Spain": "España peninsular", "constant": "constante", "unresolved": "sin resolver"},
}

if __name__ == "__main__":
    body = {f.__name__: f() for f in (conn, rank, robust, finite, shap, effect)}
    for path in sys.argv[1:]:
        s = open(path, encoding="utf8").read()
        words = WORDS["es" if path.endswith("_es.tex") else "en"]
        for name, b in body.items():
            for w, v in words.items():
                b = b.replace(w, v)
            s, n = re.subn(rf"(% BEGIN {name}\n).*?(% END {name}\n)", lambda m: m[1] + b + "\n" + m[2], s, flags=re.S)
            print(path, name, n)
        open(path, "w", encoding="utf8").write(s)
    if not sys.argv[1:]:
        for n, b in body.items():
            print("==", n); print(b)

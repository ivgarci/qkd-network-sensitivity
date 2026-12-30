"""engine_r1 against network_metrics.evaluate and SALib. Prints no index."""
import sys
from multiprocessing import get_context
import numpy as np
from SALib.analyze import sobol as sa
import engine_r1 as E
import link_model_r1 as LM
from network_metrics import evaluate


def direct(task):
    key, par, i, r = task
    topo = E.topology(key)
    return i, r, evaluate(topo, LM.secret_key_rate(topo.edge_km, **{k: v[i] for k, v in par.items()}), r)


pool = get_context("fork").Pool(6)   # direct evaluation of mainland Spain is slow
for key in sys.argv[1:] or E.TOPOLOGIES:
    rng = np.random.default_rng(7)   # per topology: the sample does not depend on the arguments
    n = 6 if key == "spain" else 60
    U = rng.random((n, 10))
    par = E.parameters(U)
    for i in range(n):   # vectorised mapping equals the scalar one
        d = LM.detector_from_quantiles(*U[i, :5])
        assert all(np.isclose(par[k][i], v, rtol=1e-12, atol=0) for k, v in d.items())
    fast, topo = E.evaluate(key, par, E.TABLE_THRESHOLDS), E.topology(key)
    worst = {}
    for i in range(n):
        skr = LM.secret_key_rate(topo.edge_km, **{k: v[i] for k, v in par.items()})
        assert np.isclose(fast["median_skr_log10", None][i], np.log10(1 + np.median(skr)))
    tasks = [(key, par, i, r) for i in range(n) for r in E.TABLE_THRESHOLDS]
    for i, r, res in pool.imap_unordered(direct, tasks, chunksize=1 if key == "spain" else 20):
        for name, x in res.items():
            if key == "spain" and name == "global_eff":
                continue             # interpolated; tested below over the whole range of k
            worst[name] = max(worst.get(name, 0), abs(x - fast[name, r][i]) / max(abs(x), 1e-12))
    assert all(v < 1e-9 for v in worst.values()), worst
    print("PASS", key, "max relative difference %.1e" % max(worst.values()))
    if key == "spain":               # farthest points from the tabulated ones (every 20 links)
        eff, order, err = E.tables(key)["eff"], np.argsort(topo.edge_km, kind="stable"), []
        ks = np.unique(np.geomspace(30, 91_000, 56).astype(int) // 20 * 20 + 10)
        for k in ks:
            s = np.zeros(topo.n_edges)
            s[order[:k]] = 1e6
            err.append(abs(evaluate(topo, s, 1.0)["global_eff"] - eff[k]))
        assert max(err) / eff.max() < 2.5e-3, max(err) / eff.max()
        print("PASS spain global efficiency, %d cases, max error / maximum %.4f" % (len(ks), max(err) / eff.max()))

pool.close()
pool.join()
X = E.design(10, 512)
y = E.evaluate("sanet", E.parameters(X), (5e6,))["lcc_frac", 5e6]
mine = E.sobol(y[:, None], 10, 200)
ref = sa.analyze(dict(num_vars=10, names=list(E.NAMES), bounds=[[0, 1]] * 10), y, calc_second_order=False, seed=1)
assert np.allclose(mine["S1"][:, 0], ref["S1"], atol=1e-6) and np.allclose(mine["ST"][:, 0], ref["ST"], atol=1e-6), "SALib"
assert np.allclose(mine["ST_hw"][:, 0], ref["ST_conf"], rtol=.35, atol=.01)
print("PASS estimators equal SALib")

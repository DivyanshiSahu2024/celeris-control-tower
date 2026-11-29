"""Day 5: P10/P50/P90 from empirical backtest errors.

SKU-region level: quantiles of actual / forecast by (demand class group, forecast-size bucket) from the rolling-origin
backtest (for tiny forecasts quantiles of actual units themselves, because ratios explode near zero).
Aggregates (total, family, region, family x region): empirical error ratio of the *summed* forecast, because summing SKU
quantiles would hugely overstate the spread (errors are largely independent across SKUs).
"""
import numpy as np
import pandas as pd
from .config import OUT

QS = (0.1, 0.5, 0.9)
EDGES = [0, 5, 15, 40, 100, 250, 1e9]
SMALL = 5.0


def _grp(cls, f):
    g = np.where(pd.Series(cls).astype(str).values == "smooth", "smooth", "other")
    b = np.clip(np.digitize(f, EDGES) - 1, 0, len(EDGES) - 2)
    return g, b


class IntervalModel:
    def fit(self, rows, fcol="blend"):
        f = rows[fcol].values.astype(float)
        a = rows.actual.values.astype(float)
        g, b = _grp(rows.demand_class.values, f)
        self.tab = {}
        for gg in ("smooth", "other"):
            for bb in range(len(EDGES) - 1):
                m = (g == gg) & (b == bb)
                if m.sum() < 40:
                    m = (b == bb)  # fall back to pooled class group
                if EDGES[bb + 1] <= SMALL:
                    q = np.quantile(a[m], QS)  # units
                    self.tab[(gg, bb)] = ("units", q)
                else:
                    r = a[m] / np.maximum(f[m], 1e-6)
                    self.tab[(gg, bb)] = ("ratio", np.quantile(r, QS))
        return self

    def predict(self, f, cls):
        f = np.asarray(f, float)
        g, b = _grp(cls, f)
        out = np.zeros((len(f), 3))
        for gg in ("smooth", "other"):
            for bb in range(len(EDGES) - 1):
                m = (g == gg) & (b == bb)
                if not m.any():
                    continue
                kind, q = self.tab[(gg, bb)]
                out[m] = q[None, :] if kind == "units" else f[m, None] * q[None, :]
        out = np.maximum.accumulate(out, axis=1)  # P10 <= P50 <= P90
        return out


def loo_calibration(rows):
    """Leave-one-origin-out: fit on two origins, evaluate on the third."""
    res = []
    for o in sorted(rows.origin.unique()):
        tr, te = rows[rows.origin != o], rows[rows.origin == o]
        im = IntervalModel().fit(tr)
        q = im.predict(te.blend.values, te.demand_class.values)
        a, f = te.actual.values, te.blend.values
        res.append(dict(origin=o, wape_mean=np.abs(a - f).sum() / a.sum(), bias_mean=(f.sum() - a.sum()) / a.sum(),
                        wape_p50=np.abs(a - q[:, 1]).sum() / a.sum(), bias_p50=(q[:, 1].sum() - a.sum()) / a.sum(),
                        cov_p10_p90=np.mean((a >= q[:, 0]) & (a <= q[:, 2])), below_p10=np.mean(a < q[:, 0]), above_p90=np.mean(a > q[:, 2]),
                        n=len(a)))
    R = pd.DataFrame(res)
    return R


def aggregate_error_quantiles(rows):
    """Empirical quantiles of actual/forecast for summed forecasts at each hierarchy level (pooled over origins & horizons)."""
    out = []
    levels = {"total": [], "family": ["family"], "region": ["region"], "family_region": ["family", "region"]}
    for lv, keys in levels.items():
        g = rows.groupby(["origin", "h"] + keys, as_index=False).agg(actual=("actual", "sum"), fc=("blend", "sum"))
        g["ratio"] = g.actual / g.fc
        q = g.ratio.quantile(QS).values
        out.append(dict(level=lv, q10=q[0], q50=q[1], q90=q[2], n=len(g), width_80=q[2] - q[0]))
    return pd.DataFrame(out)


def run_uncertainty():
    rows = pd.read_parquet(OUT / "backtest_rows.parquet")
    loo = loo_calibration(rows)
    loo.to_csv(OUT / "interval_calibration_loo.csv", index=False)
    agg = aggregate_error_quantiles(rows)
    agg.to_csv(OUT / "aggregate_error_quantiles.csv", index=False)
    print(loo.round(3).to_string()); print(agg.round(3).to_string())
    return loo, agg

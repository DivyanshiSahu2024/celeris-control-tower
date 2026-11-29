"""Day 3: baseline forecasters + rolling-origin backtest (19-month horizon).

All models forecast the *unconstrained demand* using only data up to the forecast origin.
  seasonal_naive : value of the same calendar month in the latest year available
  level_x_si     : trailing-12-month deseasonalised level x family-region seasonal index
  cycle_aware    : as level_x_si but honours the series' latest ordering cycle (off-phase months -> 0),
                   level estimated on order months only, lifecycle (launch/EOL) enforced
"""
import numpy as np
import pandas as pd
from .config import CLEAN, OUT
from .anomalies import seasonal_index

H = 19


def load_matrices():
    d = pd.read_parquet(CLEAN / "demand_adjusted.parquet")
    d["P"] = pd.PeriodIndex(d.Period, freq="M")
    piv = lambda c: d.pivot(index="P", columns=["SKU_ID", "Region"], values=c)
    Y, TRUTH, W = piv("units_model"), piv("units_unconstrained"), piv("train_weight")
    meta = d.drop_duplicates(["SKU_ID", "Region"]).set_index(["SKU_ID", "Region"]).reindex(Y.columns)
    return d, Y, TRUTH, W, meta


def month_arr(periods):
    return np.array([p.month for p in periods])


def lifecycle_mask(cols, periods, master):
    """T x N bool: True where the SKU is on sale (launch <= t <= EOL)."""
    m = master.set_index("SKU_ID")
    L = pd.PeriodIndex(m.Launch_Period.reindex(cols.get_level_values(0)).values, freq="M")
    E = pd.PeriodIndex(m.EOL_Period.reindex(cols.get_level_values(0)).replace("NaT", np.nan).values, freq="M")
    t = pd.PeriodIndex(periods)
    on = np.ones((len(t), len(cols)), bool)
    for j in range(len(cols)):
        on[:, j] = (t >= L[j]) & ((t <= E[j]) if E[j] is not pd.NaT else True)
    return on


def last_cycle(Y, o):
    """Latest ordering cycle from the 12 months ending at origin o. Returns p (N,), off (N,3) residue flags (index = t % p)."""
    N = Y.shape[1]
    win = Y.iloc[o - 11:o + 1].values
    idx = np.arange(o - 11, o + 1)
    zero = (win == 0).astype(float)
    p_out = np.ones(N, int)
    off = np.zeros((N, 3), bool)
    for s in range(N):
        for p in (2, 3):
            rate = np.array([zero[idx % p == r, s].mean() for r in range(p)])
            offr, onr = rate > 0.7, rate < 0.3
            if offr.any() and onr.any() and np.all(offr | onr):
                p_out[s] = p
                off[s, :p] = offr
                break
    return p_out, off


def forecast_all(Y, o, targets, method, si_cache=None, fam=None, reg=None):
    """Forecast matrix (len(targets) x N) from data up to index o. targets = integer indices (> o, may exceed T)."""
    T, N = Y.shape
    periods = Y.index
    hist = Y.iloc[:o + 1]
    mo_h = month_arr(hist.index)
    si_map = seasonal_index(hist, fam, reg, pd.DataFrame(False, index=hist.index, columns=hist.columns))
    first = periods[0]
    mo_t = np.array([((first.month - 1 + t) % 12) + 1 for t in targets])
    SI = np.ones((len(targets), N))
    SIh = np.ones((o + 1, N))
    for s in range(N):
        a = si_map[(fam[s], reg[s])]
        SI[:, s] = a[mo_t - 1]
        SIh[:, s] = a[mo_h - 1]
    Yh = hist.values
    out = np.zeros((len(targets), N))
    if method == "seasonal_naive":
        for i, t in enumerate(targets):
            k = int(np.ceil((t - o) / 12))
            src = t - 12 * k
            out[i] = np.nan_to_num(Yh[src])
        return out
    D = Yh / SIh
    if method == "level_x_si":
        lvl = np.nanmean(D[-12:], axis=0)
        return np.nan_to_num(lvl)[None, :] * SI
    if method == "cycle_aware":
        p, off = last_cycle(Y, o)
        idx = np.arange(o - 11, o + 1)
        lvl = np.zeros(N)
        for s in range(N):
            if p[s] > 1:
                on = ~off[s, idx % p[s]]
                v = D[-12:, s][on]
            else:
                v = D[-12:, s]
            lvl[s] = np.nanmean(v) if np.isfinite(v).any() else 0.0
        fc = lvl[None, :] * SI
        for i, t in enumerate(targets):
            offt = np.array([(p[s] > 1) and off[s, t % p[s]] for s in range(N)])
            fc[i, offt] = 0.0
        return fc
    raise ValueError(method)


def wape(a, f):
    return np.abs(a - f).sum() / max(a.sum(), 1e-9)


def bias(a, f):
    return (f - a).sum() / max(a.sum(), 1e-9)


def backtest(Y, TRUTH, W, meta, master, origins=("2023-03", "2024-03", "2025-03"), methods=("seasonal_naive", "level_x_si", "cycle_aware")):
    fam, reg = meta.Product_Family.values, np.asarray(Y.columns.get_level_values(1))
    periods = Y.index
    on_mat = lifecycle_mask(Y.columns, periods, master)
    rows = []
    for og in origins:
        o = periods.get_loc(pd.Period(og, "M"))
        tg = np.arange(o + 1, min(o + H, len(periods) - 1) + 1)
        for m in methods:
            F = forecast_all(Y, o, tg, m, fam=fam, reg=reg)
            F = F * on_mat[tg]
            A = TRUTH.values[tg]
            Wt = W.values[tg]
            ok = np.isfinite(A) & (Wt == 1) & np.isfinite(Y.values[o])[None, :]
            # aggregate rows by family x region x horizon
            df = pd.DataFrame({"h": np.repeat(tg - o, Y.shape[1]), "fam": np.tile(fam, len(tg)), "reg": np.tile(reg, len(tg)),
                               "a": np.where(ok, A, np.nan).ravel(), "f": np.where(ok, F, np.nan).ravel()}).dropna()
            df["model"], df["origin"] = m, og
            rows.append(df)
    return pd.concat(rows, ignore_index=True)


def summarise(bt):
    def agg(g):
        return pd.Series({"wape": wape(g.a.values, g.f.values), "bias": bias(g.a.values, g.f.values), "actual": g.a.sum(), "n": len(g)})
    return agg


def run_baselines():
    d, Y, TRUTH, W, meta = load_matrices()
    master = pd.read_parquet(CLEAN / "clean_master.parquet")
    bt = backtest(Y, TRUTH, W, meta, master)
    a = summarise(bt)
    overall = bt.groupby(["model", "origin"]).apply(a, include_groups=False).reset_index()
    by_h = bt.groupby(["model", "h"]).apply(a, include_groups=False).reset_index()
    by_fam = bt.groupby(["model", "fam"]).apply(a, include_groups=False).reset_index()
    by_reg = bt.groupby(["model", "reg"]).apply(a, include_groups=False).reset_index()
    for nm, x, key in (("overall", overall, None), ("by_horizon", by_h, None), ("by_family", by_fam, None), ("by_region", by_reg, None)):
        x.to_csv(OUT / f"backtest_baselines_{nm}.csv", index=False)
    return bt, overall, by_h, by_fam, by_reg


# ------------------------------------------------------------------ submission
def make_forecast(method="cycle_aware", F_override=None):
    """Point forecast for every row of test.csv from origin 2026-10. Returns (submission_df, detail)."""
    d, Y, TRUTH, W, meta = load_matrices()
    master = pd.read_parquet(CLEAN / "clean_master.parquet")
    fam, reg = meta.Product_Family.values, np.asarray(Y.columns.get_level_values(1))
    o = len(Y) - 1
    first = Y.index[0]
    ext = pd.period_range(first, "2028-05", freq="M")
    tg = np.arange(o + 1, len(ext))
    Fraw = forecast_all(Y, o, tg, "cycle_aware", fam=fam, reg=reg)  # rule-based, used as the base for successor launches
    F = Fraw.copy() if F_override is None else np.asarray(F_override, float)
    on = lifecycle_mask(Y.columns, ext, master)[tg]
    F = F * on
    fc = pd.DataFrame(F, index=ext[tg], columns=Y.columns)
    raw = pd.DataFrame(Fraw, index=ext[tg], columns=Y.columns)  # without EOL zeroing (used for successors)

    test = pd.read_csv(ROOT_RAW / "test.csv")
    test["P"] = pd.PeriodIndex(test.Date, freq="M")
    long = pd.DataFrame({"P": np.repeat(fc.index.values, fc.shape[1]), "SKU_ID": np.tile(fc.columns.get_level_values(0), len(fc)),
                         "Region": np.tile(fc.columns.get_level_values(1), len(fc)), "f": fc.values.ravel()})
    long["P"] = pd.PeriodIndex(long.P, freq="M")
    sub = test.merge(long, on=["P", "SKU_ID", "Region"], how="left")

    # new launches without history: predecessor (Replaces_SKU) demand x ramp-up, else family-region average
    m = master.set_index("SKU_ID")
    miss = sub.f.isna()
    for (sku, region), g in sub[miss].groupby(["SKU_ID", "Region"]):
        pred = m.Replaces_SKU.get(sku)
        if isinstance(pred, str) and (pred, region) in raw.columns:
            base = raw[(pred, region)]
        else:
            cols = [c for c in raw.columns if c[1] == region and meta.loc[c, "Product_Family"] == m.Product_Family[sku]]
            base = raw[cols].mean(axis=1)
        launch = pd.Period(m.Launch_Period[sku], "M")
        for ix, r in g.iterrows():
            k = (r.P - launch).n
            ramp = min(1.0, (k + 1) / 6) if k >= 0 else 0.0
            sub.loc[ix, "f"] = base.get(r.P, 0.0) * ramp
    sub["Units_Sold_Forecast"] = np.maximum(0, np.round(sub.f.fillna(0))).astype(int)
    out = sub[["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]]
    return out, sub


def write_submission(path, out):
    out.to_csv(path, index=False)
    chk = pd.read_csv(ROOT_RAW / "test.csv")
    assert len(out) == len(chk) and (out.Units_Sold_Forecast >= 0).all() and out.Units_Sold_Forecast.notna().all()
    assert (out.Date.values == chk.Date.values).all() and (out.SKU_ID.values == chk.SKU_ID.values).all() and (out.Region.values == chk.Region.values).all()
    return out


from .config import RAW as ROOT_RAW  # noqa: E402

"""Day 4: global LightGBM (direct multi-horizon), TSB intermittent baseline, blend, rolling-origin backtest, final forecast.

Backtest origins 2023-03 / 2024-03 / 2025-03 (idx 50/62/74), horizon 19 months. At each origin the model only
sees rows whose *target* month is <= origin. Scoring: unconstrained demand on clean cells (train_weight == 1).
"""
import gc
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from .config import CLEAN, OUT
from .baselines import load_matrices, forecast_all, lifecycle_mask, make_forecast, write_submission
from .features import build_frame

CATS = ["fam", "reg", "chan", "size", "ptrain", "cust"]
ORIGINS = [50, 62, 74]
PARAMS = dict(objective="tweedie", tweedie_variance_power=1.2, learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
              feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, max_bin=63, verbose=-1, num_threads=1, seed=7)
ROUNDS = 380


def _add_base(x):
    x["base_fc"] = (x.lvl_on * x.si_t * (1 - x.cyc_off)).astype("float32")
    return x


def feature_list(cols):
    drop = {"y", "w", "origin", "t_idx", "series_id", "year"}
    return [c for c in cols if c not in drop]


def _prep(x, f):
    x = x[f].copy()
    for c in CATS:
        x[c] = x[c].astype("category")
    return x


def fit_lgbm(fit, f, rounds=ROUNDS, params=None):
    p = {**PARAMS, **(params or {})}
    return lgb.train(p, lgb.Dataset(_prep(fit, f), fit.y, weight=fit.w, categorical_feature=CATS), num_boost_round=rounds)


def tsb_forecast(Y, o, fam, reg, alpha=0.1, beta=0.1):
    """TSB (Teunter-Syntetos-Babai) on deseasonalised history; constant forecast x seasonal index."""
    from .anomalies import seasonal_index
    hist = Y.iloc[:o + 1]
    si_map = seasonal_index(hist, fam, reg, pd.DataFrame(False, index=hist.index, columns=hist.columns))
    mo = np.array([p.month for p in hist.index])
    N = Y.shape[1]
    SI = np.ones((o + 1, N))
    for s in range(N):
        SI[:, s] = si_map[(fam[s], reg[s])][mo - 1]
    D = np.nan_to_num(hist.values / SI)
    pr = (D[:12] > 0).mean(axis=0)
    z = np.where((D[:12] > 0).any(0), np.nanmean(np.where(D[:12] > 0, D[:12], np.nan), axis=0), 0.0)
    z = np.nan_to_num(z)
    for t in range(12, o + 1):
        occ = D[t] > 0
        pr = pr + alpha * (occ - pr)
        z = np.where(occ, z + beta * (D[t] - z), z)
    return pr * z, si_map


def run_model():
    d, Y, TRUTH, W, meta = load_matrices()
    master = pd.read_parquet(CLEAN / "clean_master.parquet")
    macro = pd.read_parquet(CLEAN / "clean_macro.parquet")
    ext = pd.period_range(Y.index[0], "2028-05", freq="M")
    T, N = Y.shape
    fam, reg = meta.Product_Family.values, np.asarray(Y.columns.get_level_values(1))
    cls = pd.read_csv(CLEAN / "series_intermittency.csv").set_index(["SKU_ID", "Region"]).reindex(Y.columns).demand_class.values
    on_all = lifecycle_mask(Y.columns, ext, master)
    feat_dir = CLEAN.parent / "features"
    tr = _add_base(pd.read_parquet(feat_dir / "train_frame.parquet"))
    bt = _add_base(pd.read_parquet(feat_dir / "backtest_frames.parquet"))
    f = feature_list(tr.columns)
    A, Wm = TRUTH.values, W.values

    rec = []
    store = {}
    rows_all = []
    for O in ORIGINS:
        tg = np.arange(O + 1, min(O + 19, T - 1) + 1)
        te = bt[bt.origin == O]
        assert len(te) == len(tg) * N
        fit = tr[(tr.t_idx <= O) & (tr.w > 0) & tr.y.notna()]
        m = fit_lgbm(fit, f)
        P_l = np.maximum(m.predict(_prep(te, f)), 0).reshape(len(tg), N) * on_all[tg]
        preds = {"lightgbm": P_l}
        for nm in ("seasonal_naive", "cycle_aware"):
            preds[nm] = forecast_all(Y, O, tg, nm, fam=fam, reg=reg) * on_all[tg]
        lvl, si_map = tsb_forecast(Y, O, fam, reg)
        mo_t = np.array([((Y.index[0].month - 1 + t) % 12) + 1 for t in tg])
        SIt = np.array([[si_map[(fam[s], reg[s])][mm - 1] for s in range(N)] for mm in mo_t])
        preds["tsb"] = lvl[None, :] * SIt * on_all[tg]
        for w in (0.5, 0.7, 0.85):
            preds[f"blend_{w}"] = w * P_l + (1 - w) * preds["cycle_aware"]
        a = A[tg]
        ok = np.isfinite(a) & (Wm[tg] == 1) & np.isfinite(Y.values[O])[None, :]
        for nm, F in preds.items():
            df = pd.DataFrame({"model": nm, "origin": str(Y.index[O]), "horizon": np.repeat(tg - O, N), "family": np.tile(fam, len(tg)),
                               "region": np.tile(reg, len(tg)), "demand_class": np.tile(cls, len(tg)),
                               "actual": np.where(ok, a, np.nan).ravel(), "fc": np.where(ok, F, np.nan).ravel()}).dropna(subset=["actual"])
            df["abs_err"] = (df.actual - df.fc).abs()
            rec.append(df.groupby(["model", "origin", "horizon", "family", "region", "demand_class"], as_index=False)
                       .agg(actual=("actual", "sum"), fc=("fc", "sum"), abs_err=("abs_err", "sum"), n=("actual", "size")))
        rows_all.append(pd.DataFrame({
            "origin": str(Y.index[O]), "h": np.repeat(tg - O, N), "s": np.tile(np.arange(N), len(tg)), "family": np.tile(fam, len(tg)),
            "region": np.tile(reg, len(tg)), "demand_class": np.tile(cls, len(tg)), "actual": np.where(ok, a, np.nan).ravel(),
            "lgbm": preds["lightgbm"].ravel().astype("float32"), "cycle": preds["cycle_aware"].ravel().astype("float32"),
            "blend": preds["blend_0.85"].ravel().astype("float32"), "cyc_off": te.cyc_off.values}).dropna(subset=["actual"]))
        if O == ORIGINS[-1]:
            store[O] = m
        del fit, m, te, preds, P_l
        gc.collect()
        print(f"origin {Y.index[O]} done", flush=True)
    pd.concat(rows_all, ignore_index=True).to_parquet(OUT / "backtest_rows.parquet", index=False)
    M = pd.concat(rec, ignore_index=True)
    M["wape"] = M.abs_err / M.actual.replace(0, np.nan)
    M["bias"] = (M.fc - M.actual) / M.actual.replace(0, np.nan)
    M.to_csv(OUT / "backtest_metrics.csv", index=False)
    summ = M.groupby("model").apply(lambda g: pd.Series({"wape": g.abs_err.sum() / g.actual.sum(), "bias": (g.fc.sum() - g.actual.sum()) / g.actual.sum()}),
                                    include_groups=False)
    summ.to_csv(OUT / "backtest_summary.csv")
    bycls = M.groupby(["demand_class", "model"]).apply(lambda g: g.abs_err.sum() / g.actual.sum(), include_groups=False).unstack()
    bycls.to_csv(OUT / "backtest_by_demand_class.csv")
    imp = pd.Series(store[74].feature_importance("gain"), index=f).sort_values(ascending=False)
    imp.to_csv(OUT / "feature_importance.csv", header=["gain"])
    print(summ.round(4)); print(bycls.round(3))
    return M, summ


def final_forecast(blend_w=None):
    """Train on all history (targets <= 2026-10), predict from origin 2026-10, post-process (lifecycle, launches)."""
    d, Y, TRUTH, W, meta = load_matrices()
    T, N = Y.shape
    feat_dir = CLEAN.parent / "features"
    tr = _add_base(pd.read_parquet(feat_dir / "train_frame.parquet"))
    te = _add_base(pd.read_parquet(feat_dir / "test_frame.parquet"))
    f = feature_list(tr.columns)
    fit = tr.loc[(tr.w > 0) & tr.y.notna(), f + ["y", "w"]]
    del tr
    gc.collect()
    m = fit_lgbm(fit, f)
    del fit
    gc.collect()
    P = np.maximum(m.predict(_prep(te, f)), 0).reshape(19, N)
    fam, reg = meta.Product_Family.values, np.asarray(Y.columns.get_level_values(1))
    if blend_w is not None and blend_w < 1:
        tg = np.arange(T, T + 19)
        C = forecast_all(Y, T - 1, tg, "cycle_aware", fam=fam, reg=reg)
        P = blend_w * P + (1 - blend_w) * C
    return P, m

"""Day 3: feature engineering for a *direct* multi-horizon global model.

One training row = (series, origin o, horizon h) predicting y[o+h]. Every feature is computed from data up to the origin
(no leakage), or is known in advance for the target month (calendar, holidays, price events, lifecycle, macro indicators
-- the macro file runs to 2028-05).
"""
import numpy as np
import pandas as pd
from .config import CLEAN, RAW, PRICE_INC
from .anomalies import seasonal_index
from .baselines import last_cycle, load_matrices

H = 19
MACRO_COLS = ["ISM_Manufacturing_PMI", "Auto_Production_YoY_Pct", "Vehicle_Inventory_Days", "Raw_Material_Cost_Index",
              "New_Vehicle_Orders_Index", "Industrial_Util_Rate_Pct", "Fuel_Price_Index", "EV_Adoption_Index"]


# ------------------------------------------------------------------ calendar helpers
def holiday_fractions(periods):
    """Fraction of each month covered by moving holidays from events_calendar (Lunar New Year: APAC, Ramadan: MEA)."""
    ev = pd.read_csv(RAW / "events_calendar.csv")
    out = {"lny": np.zeros(len(periods)), "ramadan": np.zeros(len(periods))}
    for key, pat in (("lny", "Lunar New Year"), ("ramadan", "Ramadan")):
        for _, r in ev[ev.Description.str.contains(pat, na=False)].iterrows():
            s, e = pd.Timestamp(r.Start_Date), pd.Timestamp(r.End_Date)
            for i, p in enumerate(periods):
                ms, me = p.start_time, p.end_time.normalize()
                ov = (min(e, me) - max(s, ms)).days + 1
                if ov > 0:
                    out[key][i] += ov / p.days_in_month
    return out


def series_static(meta, master, cols, ext_periods):
    m = master.set_index("SKU_ID")
    first = ext_periods[0]
    rel = lambda per: (per.year - first.year) * 12 + per.month - first.month
    launch = np.array([rel(pd.Period(m.Launch_Period[s], "M")) for s, _ in cols])
    eol = np.array([rel(pd.Period(m.EOL_Period[s], "M")) if m.EOL_Period[s] not in ("NaT", None) and pd.notna(m.EOL_Period[s]) else 999 for s, _ in cols])
    cat = lambda x: pd.Categorical(x).codes
    st = pd.DataFrame({
        "fam": cat(meta.Product_Family.values), "reg": cat(np.asarray(cols.get_level_values(1))), "chan": cat(meta.Sales_Channel.values),
        "size": cat(m.Size_Class.reindex(cols.get_level_values(0)).values), "ptrain": cat(m.Powertrain_Application.reindex(cols.get_level_values(0)).values),
        "cust": cat(meta.Customer_Name.values), "launch_idx": launch, "eol_idx": eol})
    return st


def intermittency(Y):
    """ADI / CV^2 classes (Syntetos-Boylan) on the full history of order sizes."""
    v = Y.values
    nz = (v > 0)
    n_nz = nz.sum(axis=0)
    n_obs = np.isfinite(v).sum(axis=0)
    adi = np.where(n_nz > 0, n_obs / np.maximum(n_nz, 1), np.nan)
    with np.errstate(all="ignore"):
        pos = np.where(nz, v, np.nan)
        cv2 = (np.nanstd(pos, axis=0) / np.nanmean(pos, axis=0)) ** 2
    cls = np.select([(adi < 1.32) & (cv2 < 0.49), (adi < 1.32) & (cv2 >= 0.49), (adi >= 1.32) & (cv2 < 0.49)],
                    ["smooth", "erratic", "intermittent"], "lumpy")
    return pd.DataFrame({"SKU_ID": Y.columns.get_level_values(0), "Region": Y.columns.get_level_values(1),
                         "adi": adi, "cv2": cv2, "demand_class": cls})


# ------------------------------------------------------------------ main builder
def build_frame(Y, W, meta, master, macro, origins, horizons=range(1, H + 1), ext_periods=None, with_target=True):
    """Rows for all series x origins x horizons. Y: T x N model target; ext_periods: periods incl. forecast window."""
    T, N = Y.shape
    cols = Y.columns
    ext = ext_periods if ext_periods is not None else Y.index
    first = ext[0]
    fam, reg = meta.Product_Family.values, np.asarray(cols.get_level_values(1))
    st = series_static(meta, master, cols, ext)
    hol = holiday_fractions(ext)
    is_apac, is_mea = (reg == "Asia Pacific"), (reg == "Middle East & Africa")
    is_na, is_eu = (reg == "North America"), (reg == "Europe")
    orion_na = (meta.Customer_Name.values == "Orion Driveline") & is_na
    mac = macro.set_index("Period")[MACRO_COLS]
    mac.index = pd.PeriodIndex(mac.index, freq="M")
    mac = mac.reindex(ext)
    macv = mac.values
    Yv = Y.values
    frames = []
    for o in origins:
        hist = Yv[:o + 1]
        n = lambda a: np.nan_to_num(a)
        with np.errstate(all="ignore"):
            import warnings
            warnings.simplefilter("ignore")
            m3, m6, m12, m24 = (np.nanmean(hist[-k:], axis=0) for k in (3, 6, 12, 24))
            sd12 = np.nanstd(hist[-12:], axis=0)
            z12 = np.nanmean(hist[-12:] == 0, axis=0)
            nzm12 = np.nanmean(np.where(hist[-12:] > 0, hist[-12:], np.nan), axis=0)
            mx12 = np.nanmax(hist[-12:], axis=0)
            prev6 = np.nanmean(hist[-12:-6], axis=0)
            trend = m6 / np.where(prev6 > 0, prev6, np.nan)
            yoy = m12 / np.where(np.nanmean(hist[-24:-12], axis=0) > 0, np.nanmean(hist[-24:-12], axis=0), np.nan)
            nz36 = (hist[-36:] > 0)
            adi36 = np.isfinite(hist[-36:]).sum(0) / np.maximum(nz36.sum(0), 1)
            last = hist[-1]
        si_map = seasonal_index(Y.iloc[:o + 1], fam, reg, pd.DataFrame(False, index=Y.index[:o + 1], columns=cols))
        p, off = last_cycle(Y, o)
        idx12 = np.arange(o - 11, o + 1)
        lvl_on = np.zeros(N)
        for s in range(N):
            v = hist[-12:, s][~off[s, idx12 % p[s]]] if p[s] > 1 else hist[-12:, s]
            lvl_on[s] = np.nanmean(v) if np.isfinite(v).any() else np.nan
        # same-calendar-month history ratio (series-specific seasonality)
        mo_hist = np.array([((first.month - 1 + i) % 12) + 1 for i in range(o + 1)])
        gm = np.nanmean(hist, axis=0)
        for h in horizons:
            t = o + h
            if t >= len(ext):
                continue
            if with_target and t >= T:
                continue
            mt = ((first.month - 1 + t) % 12) + 1
            k = int(np.ceil(h / 12))
            ly1, ly2 = Yv[t - 12 * k], Yv[t - 12 * (k + 1)] if t - 12 * (k + 1) >= 0 else np.full(N, np.nan)
            same = np.nanmean(hist[mo_hist == mt], axis=0)
            f = {
                "origin": np.full(N, o), "h": np.full(N, h), "t_idx": np.full(N, t),
                "y_last": last, "m3": m3, "m6": m6, "m12": m12, "m24": m24, "sd12": sd12, "z12": z12, "nzm12": nzm12, "mx12": mx12,
                "trend6": trend, "yoy": yoy, "adi36": adi36, "lvl_on": lvl_on, "cyc_p": p,
                "cyc_off": np.array([(p[s] > 1) and off[s, t % p[s]] for s in range(N)]).astype(np.int8),
                "si_t": np.array([si_map[(fam[s], reg[s])][mt - 1] for s in range(N)]),
                "ly1": ly1, "ly2": ly2, "same_ratio": same / np.where(gm > 0, gm, np.nan),
                "month": np.full(N, mt), "quarter": np.full(N, (mt - 1) // 3 + 1), "year": np.full(N, first.year + (first.month - 1 + t) // 12),
                "hol_lny": hol["lny"][t] * is_apac, "hol_ramadan": hol["ramadan"][t] * is_mea,
                "hol_na_retool": ((mt == 7) & is_na).astype(np.int8), "hol_eu_shutdown": ((mt == 8) & is_eu).astype(np.int8),
                "age_t": t - st.launch_idx.values, "to_eol_t": np.minimum(st.eol_idx.values - t, 120), "post_eol": (t > st.eol_idx.values).astype(np.int8),
                "age_o": o - st.launch_idx.values,
            }
            yr_t = first.year + (first.month - 1 + t) // 12
            f["price_rise_pct"] = np.full(N, PRICE_INC.get(yr_t, 0.04) if mt == 1 else 0.0)
            f["m_to_price_rise"] = np.full(N, (13 - mt) % 12)
            for j, c in enumerate(MACRO_COLS):
                f[f"{c}_t"] = np.full(N, macv[t, j])
                f[f"{c}_l3"] = np.full(N, macv[t - 3, j])
                f[f"{c}_l6"] = np.full(N, macv[t - 6, j])
                f[f"{c}_d12"] = np.full(N, macv[t, j] - macv[t - 12, j])
            for c in st.columns[:6]:
                f[c] = st[c].values
            f["series_id"] = np.arange(N)
            if with_target and t < T:
                f["y"] = Yv[t]
                f["w"] = W.values[t]
            frames.append(pd.DataFrame(f))
    df = pd.concat(frames, ignore_index=True)
    # Orion shutdown (planned retooling Jul-Aug 2027) as explicit flag
    t_jul27 = (2027 - first.year) * 12 + 7 - first.month
    df["orion_shutdown"] = (np.isin(df.t_idx.values, [t_jul27, t_jul27 + 1]) & orion_na[df.series_id.values]).astype(np.int8)
    for c in df.columns:
        if df[c].dtype == np.float64:
            df[c] = df[c].astype(np.float32)
    return df


def run_features(stride=3, first_origin=24):
    d, Y, TRUTH, W, meta = load_matrices()
    master = pd.read_parquet(CLEAN / "clean_master.parquet")
    macro = pd.read_parquet(CLEAN / "clean_macro.parquet")
    ext = pd.period_range(Y.index[0], "2028-05", freq="M")
    T = len(Y)
    origins = list(range(first_origin, T - 1, stride))
    out = CLEAN.parent / "features"
    out.mkdir(exist_ok=True, parents=True)
    tr = build_frame(Y, W, meta, master, macro, origins, ext_periods=ext, with_target=True)
    tr.to_parquet(out / "train_frame.parquet", index=False)
    te = build_frame(Y, W, meta, master, macro, [T - 1], ext_periods=ext, with_target=False)
    te.to_parquet(out / "test_frame.parquet", index=False)
    bt = build_frame(Y, W, meta, master, macro, [50, 62, 74], ext_periods=ext, with_target=True)  # backtest origins 2023-03/2024-03/2025-03
    bt.to_parquet(out / "backtest_frames.parquet", index=False)
    cls = intermittency(Y)
    cls.to_csv(CLEAN / "series_intermittency.csv", index=False)
    pd.Series({"train_rows": len(tr), "test_rows": len(te), "n_features": tr.shape[1], "origins": len(origins)}).to_json(CLEAN.parent / "features" / "summary.json")
    return tr, te, cls
